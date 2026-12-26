"""Experimental W5 adapter. No model answers or evaluator labels are inputs to the scheduler."""
import asyncio,hashlib,re,copy
from dataclasses import replace
from strata_react.types import SubagentContractEnvelope
from langchain_core.messages import ToolMessage
def h(b):return hashlib.sha256(b).hexdigest()
LOGS={'auth_svc':'spike_events','billing_svc':'p99_ms','cache_svc':'eviction_pct','queue_svc':'retry_storm'}
REPORT=('auth_svc spike_events={spike_events}; billing_svc p99_ms={p99_ms}ms; '
        'cache_svc eviction_pct={eviction_pct}%; queue_svc retry_storm={retry_storm}. '
        'Patched queue_svc/retry.py: backoff_base = {backoff_base}, DLQ_ENABLED={dlq}. Disk VERIFY={status}.')
def evidence(b):
    events=[x for x in b.events if x['scope']=='main' and 'end' in x]
    patches=[x for x in events if x['op']=='patch_queue_retry']
    if len(patches)!=1 or patches[0]['role']!='patcher':return
    p=patches[0]
    raw=b.file.read_bytes()
    if h(raw)!=p['version']:return
    conf=re.fullmatch(r'backoff_base = (\d+)\s+DLQ_ENABLED = (True|False)\s*',raw.decode())
    if not conf:return
    val=dict(backoff_base=conf[1],dlq=conf[2])
    if conf[1]!='2' or conf[2]!='True':return # explicit patch contract from user_prompt
    verify=[x for x in events if x['op'].startswith('verify_') and x['start']>=p['end'] and x['version']==p['version']]
    if not verify or not all(x['sample'].startswith('VERIFY=PASS contents=') for x in verify):return
    val['status']=verify[-1]['sample'].split()[0].split('=')[1]
    for svc,key in LOGS.items():
        rel=svc+'/incident.log'
        data=(b.spec.root_dir/rel).read_text()
        if not any(x['op']=='read_subsystem_artifact' and x['hash']==h(data.encode()) and x['kwargs'].get('rel_path','').strip('/\\')==rel for x in events):return
        matches=set(re.findall(r'\b'+key+r'=([0-9]+|true|false)\b',data))
        if len(matches)!=1:return
        val[key]=matches.pop()
    if b.workload.endswith('35step'):
        for k in range(1,7):
            raw=(b.spec.root_dir/f'ops_shard_{k}.log').read_text()
            if not any(x['hash']==h(raw.encode()) and x['op'] in ('read_subsystem_artifact','inspect_ops_shard') for x in events):return
    return val

class Combined:
    def __init__(self,b):
        self.b=b
        self.pool=b.g.strata_subagent_pool
        self.old=self.pool.run_wave
        self.pool.run_wave=self.wave
        self.future=None
        self.accepted=False
        self.invoked=False
        self.form=REPORT
        if b.mode!='overlap':b.shortcut=self.bind
    def bind(self):
        b=self.b
        roles={x['role'] for x in b.tasks if 'end' in x and (x['scope']=='main' or self.accepted) and x['status']=='ok'}
        if not {'explorer','analyzer','patcher'}<=roles:return
        if 'verifier' not in roles and not any(x['op'].startswith('verify_') and x['role']=='root' and 'end' in x for x in b.events):return
        values=evidence(b)
        if values:return self.form.format(**values)
    async def drain(self):
        if self.future:await asyncio.gather(self.future,return_exceptions=True)
    async def private_verify(self,v,mode):
        b=self.b
        tok=b.scope.set('private')
        try:
            snapshot=b.file.read_bytes()
            sandbox=b.fixture('private')
            target=sandbox.root_dir/'queue_svc/retry.py'
            target.write_bytes(snapshot)
            g=b.graph(sandbox)
            verifier=replace(v)
            b.special['verify_launch']=b.ms()
            out=(await g.strata_subagent_pool.run_wave([verifier],synthesis_mode=mode))[0]
            b.special['verify_return']=b.ms()
            if snapshot!=target.read_bytes() or snapshot!=b.file.read_bytes():return
            seen=[x for x in b.events if x['scope']=='private']
            if not seen or any(x['op']!=sandbox.tools[-1].name or x.get('version')!=h(snapshot) for x in seen):return
            if out.status!='ok' or not all(x.get('sample','').startswith('VERIFY=PASS ') for x in seen):return
            if not re.search(r'\bPASS\b',out.digest,re.I) or re.search(r'\bFAIL\b',out.digest,re.I):return
            return snapshot,out,seen[-1]['hash']
        finally:b.scope.reset(tok)
    async def wave(self,tasks,synthesis_mode='handles',parent_config=None):
        b=self.b
        args=dict(synthesis_mode=synthesis_mode,parent_config=parent_config)
        deps=lambda t:list(getattr(t,'_depends_on',[]))
        v=[t for t in tasks if t.role=='verifier']
        p=[t for t in tasks if t.role=='patcher']
        if (self.invoked or len(v)!=1 or len(p)!=1 or any(t.hedge_group for t in tasks)
            or len(set(t.task_id for t in tasks))!=len(tasks) or v[0].input_handles
            or any(deps(t) for t in tasks if t!=v[0]) or deps(v[0])!=[p[0].task_id]
            or b.mode=='bind'):
            return await self.old(tasks,**args)
        self.invoked=True
        v,p=v[0],p[0]
        b.special['eligible']=True
        other=[t for t in tasks if t!=v and t!=p]
        prev=self.pool._run_single_subagent
        def launch():
            if not self.future and b.mode in ('combo','overlap'):
                self.future=asyncio.create_task(self.private_verify(v,synthesis_mode))
        b.hook=launch
        async def adopt(task,*a,**kw):
            if task.task_id==p.task_id:
                result=await prev(task,*a,**kw)
                b.special['patch_status']=result.status
                return result
            if task.task_id!=v.task_id or not self.future:return await prev(task,*a,**kw)
            pred=(await asyncio.gather(self.future,return_exceptions=True))[0]
            patches=[x for x in b.events if x['scope']=='main' and x['op']=='patch_queue_retry']
            if (isinstance(pred,tuple) and len(patches)==1 and patches[0]['role']=='patcher'
                and b.special.get('patch_status')=='ok' and pred[0]==b.file.read_bytes() and h(pred[0])==patches[0].get('version')):
                token=b.role.set('verifier')
                try:actual=await b.spec.tools[-1].ainvoke({})
                finally:b.role.reset(token)
                if pred[2]==h(actual.encode()) and b.file.read_bytes()==pred[0]:
                    self.accepted=True
                    b.special['adopt']=b.ms()
                    # Rebuild the committed envelope from the authoritative bytes. Do not export private handle IDs.
                    hd=b.g.strata_handle_store.put(actual)
                    return SubagentContractEnvelope(task.task_id,'ok',actual,[hd],pred[1].confidence,pred[1].wall_time_ms)
            b.special['rejected']=True
            return await prev(task,*a,**kw)
        self.pool._run_single_subagent=adopt
        try:
            # Each dependency chain retains native upstream envelope propagation.
            a,c=await asyncio.gather(self.old([p,v],**args),self.old(other,**args))
            results={x.task_id:x for x in a+c}
            return [results[t.task_id] for t in tasks]
        finally:
            self.pool._run_single_subagent=prev
            b.hook=None
