"""Reference implementations of wave, hedge_group and v0.4's published W5 fixture."""
from pathlib import Path
import asyncio,tempfile,json,time,re,hashlib
from benchmarks.workloads import build_workload
from strata_react.swarm_runtime import PrefixCoherentSubagentPool,parse_subagent_tasks
from strata_react.types import SubagentContractEnvelope
from strata_react.handles import HandleStore
from strata_react.eag import EAGExecutor

async def sleep(ms):await asyncio.to_thread(time.sleep,ms/1000)

async def wave(mode,i):
    store=HandleStore()
    events=[]
    class Pool(PrefixCoherentSubagentPool):
        async def _run_single_subagent(self,spec,*a,**kw):
            k=spec.task_id
            e={'k':k,'start':ms()}
            events.append(e)
            try:
                if k=='verify':assert 'patch (ok): ready' in spec.objective
                await sleep({'patch':5,'unrelated':18,'verify':12}[k])
                return SubagentContractEnvelope(k,'ok','ready',[],1.)
            finally:e['end']=ms()
    pool=Pool(None,None,store,None,EAGExecutor({},store))
    nodes=parse_subagent_tasks([dict(task_id=k,role='explorer',objective=k,depends_on=['patch'] if k=='verify' else []) for k in ('patch','unrelated','verify')])
    start=time.perf_counter()
    ms=lambda:(time.perf_counter()-start)*1000
    if mode=='wave':out=await pool.run_wave(nodes)
    else:
        # Each chain keeps the existing verified dependency handling.
        a,b=await asyncio.gather(pool.run_wave([nodes[0],nodes[2]]),pool.run_wave([nodes[1]]))
        out=a+b
    return dict(group='wave',method=mode,i=i,wall=ms(),events=events,ok=len(out)==3 and all(x.status=='ok' for x in out))

async def hedge(mode,i):
    events=[]
    class Pool(PrefixCoherentSubagentPool):
        async def _run_single_subagent(self,spec,*a,**kw):
            k=spec.task_id
            e={'k':k,'start':ms()}
            events.append(e)
            try:
                # A local cancellable stream rather than an HTTP request
                for _ in range((6 if i%2 else 2) if k=='primary' else 3):await sleep(4)
                return SubagentContractEnvelope(k,'ok','result',[],1.)
            except asyncio.CancelledError:
                e['cancel']=ms()
                await sleep(4)
                raise
            finally:e['end']=ms()
    s=HandleStore()
    p=Pool(None,None,s,None,EAGExecutor({},s))
    specs=parse_subagent_tasks([dict(task_id=k,objective='read',role='explorer',hedge_group='same') for k in ('primary','backup')])
    start=time.perf_counter()
    ms=lambda:(time.perf_counter()-start)*1000
    out=await p.run_wave(specs if mode=='hedge' else specs[:1])
    return dict(group='hedge',method=mode,i=i,wall=ms(),events=events,ok=sum(x.status=='ok' and x.digest=='result' for x in out)==1)

async def w5(mode,i):
    with tempfile.TemporaryDirectory(dir='results') as tmp:
        base=Path(tmp)
        def fixture(p):
            w=build_workload('W5_multi_agent_marathon_35step',base/p)
            return w,{x.name:x.invoke for x in w.tools},w.root_dir/'queue_svc'/'retry.py'
        w,t,file=fixture('main')
        events=[]
        def mark(s):events.append([s,ms()])
        start=time.perf_counter()
        ms=lambda:(time.perf_counter()-start)*1000
        async def patcher():
            await sleep(7)
            t['patch_queue_retry']({})
            mark('written')
            await sleep(15)
            mark('reported')
        async def verify(tools,path):
            mark('verify_start')
            before=path.read_bytes()
            await sleep(12)
            res=tools['verify_marathon_fix']({})
            assert path.read_bytes()==before
            mark('verify_end')
            return before,res
        task=asyncio.create_task(patcher())
        spec=None
        if mode=='early':
            _,other,f=fixture('private')
            other['patch_queue_retry']({'backoff_base':3 if i%4==3 else 2})
            spec=asyncio.create_task(verify(other,f))
        values=[]
        for svc,regex in [('auth','spike_events=(\\d+)'),('billing','p99_ms=(\\d+)'),('cache','eviction_pct=(\\d+)')]:
            values.append(re.search(regex,t['read_subsystem_artifact']({'rel_path':svc+'_svc/incident.log'}))[1])
        for k in range(1,7):assert f'shard={k} ' in t['inspect_ops_shard']({'shard_id':k})
        await task
        hit=False
        if spec:
            content,result=await spec
            hit=content==file.read_bytes()
        if not hit:content,result=await verify(t,file)
        assert content==file.read_bytes() and result.startswith('VERIFY=PASS') and content.decode().splitlines()==['backoff_base = 2','DLQ_ENABLED = True']
        text=f'{values[0]} {values[1]}ms {values[2]}% '+content.decode().strip().replace(' = True','=true')+' PASS'
        ok=w.verifier(text,w.root_dir)[0]
        return dict(group='w5',method=mode,i=i,wall=ms(),events=events,ok=ok,accepted=hit,final=text,version=hashlib.sha256(content).hexdigest())

async def main():
    with Path('results/controls.jsonl').open('x') as f:
        for fn,methods in [(wave,['wave','ready']),(hedge,['off','hedge']),(w5,['off','early'])]:
            for i in range(12):
                for rep in range(2):
                    for mode in methods[::1 if (i+rep)%2==0 else -1]:
                        x=await fn(mode,i)
                        print(json.dumps(dict(x,rep=rep)),file=f,flush=True)
                        assert x['ok']
            print(fn.__name__,'done')
if __name__=='__main__':asyncio.run(main())
