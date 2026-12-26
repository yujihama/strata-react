"""Paired full W5. Run each graph in a fresh fixture, never use model/tool replay."""
import threading,asyncio,contextvars,hashlib,json,sys,time,tempfile,os,re
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import httpx
from benchmarks.run_v04_production_suite import (_make_model,_physics_profile_for,LiveTraceRecorder,
    _build_live_workload,SHARED_W5_INCIDENT_RUNBOOK,FilesystemBackend,create_strata_agent,_extract_final_text)
from benchmarks.live_models import _ACTIVE_LIVE_CONFIG,OPENAI_DIRECT_PRICING_PER_M
from benchmarks.workloads import build_workload
from langchain_core.messages import AIMessage
T='gpt-6.1-terra'
L='gpt-6-luna'
P='openai_direct'
D=Path('whole/data')
W='W5_live_parallel_incident_4subagents'
M='W5_multi_agent_marathon_35step'
def h(b):return hashlib.sha256(b).hexdigest()
def sha(o):return h(json.dumps(o,sort_keys=True,ensure_ascii=False).encode())
def now():return datetime.now(timezone.utc).isoformat()
role=contextvars.ContextVar('role',default='root')
scope=contextvars.ContextVar('scope',default='main')
def manifest(root):
    return {x.relative_to(root).as_posix():h(x.read_bytes()) for x in root.rglob('*') if x.is_file()}
def price(name,u):
    d=u['prompt_tokens_details']
    r=d['cached_tokens']
    w=d.get('cache_write_tokens',0)
    i=u['prompt_tokens']
    o=u['completion_tokens']
    t=OPENAI_DIRECT_PRICING_PER_M[name]
    assert 0<=r+w<=i
    return dict(input=i,read=r,write=w,output=o,usd=((i-r-w)*t['input']+r*t['cache_read']+w*t['cache_write']+o*t['output'])/1e6)
def instrument(s,b,tag):
    for tool in s.tools:
        def wrap(fn,op):
            def run(*args,**kwargs):
                e=dict(role=role.get(),scope=tag,op=op,args=args,kwargs=kwargs,start=b.ms())
                b.events.append(e)
                if op=='read_subsystem_artifact':
                    rel=kwargs.get('rel_path',args[0] if args else '').lstrip('/\\')
                    if not (s.root_dir/rel).resolve().is_relative_to(s.root_dir.resolve()):raise PermissionError('outside fixture')
                if tag!='main' and not op.startswith('verify_'):raise PermissionError('sandbox verify only')
                if op=='patch_queue_retry' and b.mode!='off':
                    with b.write_lock:
                        key=sha([args,kwargs])
                        if b.saved:
                            old,version,data=b.saved
                            e['op']='duplicate_request'
                            if old!=key or version!=b.file.read_bytes():raise PermissionError('write conflict')
                            e.update(end=b.ms(),hash=h(data.encode()),sample=data[:180])
                            return data
                        data=fn(*args,**kwargs)
                        b.saved=key,b.file.read_bytes(),data
                else:data=fn(*args,**kwargs)
                e.update(end=b.ms(),hash=h(data.encode()),sample=data[:180])
                if op=='patch_queue_retry' or op.startswith('verify_'):
                    e.update(version=h((s.root_dir/'queue_svc/retry.py').read_bytes()))
                if op=='patch_queue_retry' and tag=='main' and b.hook:
                    b.loop.call_soon_threadsafe(b.hook)
                return data
            return run
        tool.func=wrap(tool.func,tool.name)

class Bench:
    def __init__(self,model,mode,workload):
        self.model=model
        self.mode=mode
        self.workload=workload
        self.calls=[]
        self.events=[]
        self.tasks=[]
        self.special={}
        self.hook=None
        self.write_lock=threading.Lock()
        self.saved=None
        self.shortcut=None
        self.controller=None
        self.scope=scope
        self.role=role
        self.rec=LiveTraceRecorder(label='whole',provider=P,model_name=model,physics_profile_name=_physics_profile_for(P,model))
        self.llm=_make_model(P,model,self.rec)
        self.llm.max_retries=1
    def ms(self):return round(1000*(time.perf_counter()-self.zero),3)
    def fixture(self,tag):
        base=self.td/tag
        s=_build_live_workload(W,base) if self.workload==W else build_workload(M,base)
        if tag=='main':self.original=manifest(s.root_dir)
        instrument(s,self,tag)
        return s
    def graph(self,s):
        g=create_strata_agent(model=self.llm,tools=s.tools,backend=FilesystemBackend(root_dir=s.root_dir,virtual_mode=True),
           project_digest=SHARED_W5_INCIDENT_RUNBOOK if self.workload==W else '',role_capsules=s.subagent_roles,max_turns=20,include_cache_control=False)
        pool=g.strata_subagent_pool
        old=pool._run_single_subagent
        async def tracked(task,*a,**kw):
            token=role.set(task.role)
            x=dict(id=task.task_id,role=task.role,scope=scope.get(),start=self.ms(),objective=task.objective,dependencies=getattr(task,'_depends_on',[]))
            self.tasks.append(x)
            try:
                out=await old(task,*a,**kw)
                x.update(end=self.ms(),status=out.status,digest=out.digest)
                return out
            finally:role.reset(token)
        pool._run_single_subagent=tracked
        return g
    async def execute(self):
        self.loop=asyncio.get_running_loop()
        b=self
        original=httpx.AsyncClient.post
        async def audit(client,url,**kwargs):
            body=kwargs['json']
            assert str(url)=='https://api.openai.com/v1/chat/completions' and body['model']==b.model
            if len(b.calls)>=26:raise RuntimeError('call limit')
            e=dict(role=role.get(),scope=scope.get(),start=b.ms(),request_sha=sha(body),cap=body['max_completion_tokens'])
            b.calls.append(e)
            try:
                res=await original(client,url,**kwargs)
                e.update(end=b.ms(),http=res.status_code)
                if res.status_code==200:
                    d=res.json()
                    e.update(id=d['id'],served=d['model'],usage=d['usage'],response=d['choices'][0]['message'],**price(b.model,d['usage']))
                    if e['served']!=b.model and not e['served'].startswith(b.model+'-'):raise RuntimeError('unexpected model')
                return res
            except BaseException as exc:
                e.update(end=b.ms(),error=type(exc).__name__)
                raise
        agenerate=type(self.llm)._agenerate
        async def finish(model,messages,*a,**kw):
            if b.shortcut and role.get()=='root':
                text=b.shortcut()
                if text:
                    from langchain_core.outputs import ChatGeneration,ChatResult
                    b.special['bound']=b.ms()
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
            return await agenerate(model,messages,*a,**kw)
        with patch.object(httpx.AsyncClient,'post',audit),patch.object(type(self.llm),'_agenerate',finish):
            self.g=self.graph(self.spec)
            if self.mode!='off':
                from .opt import Combined
                self.controller=Combined(self)
            try:
                result=await self.g.ainvoke({'messages':[('user',self.spec.user_prompt)]},config={'recursion_limit':35})
                return _extract_final_text(result)
            finally:
                if self.controller:await self.controller.drain()
    def run(self):
        with tempfile.TemporaryDirectory(dir=D) as td:
            self.td=Path(td).resolve()
            self.spec=self.fixture('main')
            self.file=self.spec.root_dir/'queue_svc/retry.py'
            start=now()
            self.zero=time.perf_counter()
            final=''
            error=''
            try:
                final=asyncio.run(self.execute())
                strict,reasons=self.spec.verifier(final,self.spec.root_dir)
            except Exception as e:
                error=type(e).__name__
                import traceback
                reasons=[f'{Path(x.filename).name}:{x.lineno}' for x in traceback.extract_tb(e.__traceback__)]
                strict=False
            wall=self.ms()
            after=manifest(self.spec.root_dir)
            return dict(at=start,workload=self.workload,model=self.model,mode=self.mode,wall=wall,strict=strict,reasons=reasons,error=error,
                final=final,prompt=sha([self.spec.user_prompt,SHARED_W5_INCIDENT_RUNBOOK if self.workload==W else '',self.spec.subagent_roles]),
                original=self.original,changed=[p for p in self.original if self.original[p]!=after.get(p)],disk=self.file.read_text(),events=self.events,
                tasks=self.tasks,calls=self.calls,special=self.special,usd=sum(x.get('usd',0) for x in self.calls))

def batch(label,plan):
    with (D/f'{label}.jsonl').open('x',encoding='utf8') as out:
        for idx,(name,mode,pair,w) in enumerate(plan):
            print(now(),idx,name,mode,pair,'start',flush=True)
            row=Bench(name,mode,w).run()
            row.update(pair=pair,idx=idx,stage=label)
            print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
            print(idx,round(row['wall']),row['strict'],row['error'],len(row['calls']),round(row['usd'],6),row['special'],flush=True)
            if row['error'] or any(c.get('http')!=200 for c in row['calls']):break
            time.sleep(1)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='pilot':batch(stage,[(n,'off',0,W) for n in [L,T]])
    else:
        from .plan import schedule
        from .lock import config
        f=json.loads(Path('whole/frozen.json').read_text())
        assert {k:v for k,v in f.items() if k!='at'}==json.loads(json.dumps(config()))
        batch(stage,schedule(stage))
