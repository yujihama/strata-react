"""Fresh restricted W5 slice, frozen separately. No simulated timers in a trial."""
import time,sys,asyncio,random,json,tempfile,re,hashlib
from pathlib import Path
import httpx
from lab.live import T,L,cost,DEFAULT_OPENAI_ENV_PATH,load_api_key_in_memory
from lab.data import history,Policy
from lab.core import Gate,Race,Request
from benchmarks.workloads import build_workload
clock=time.perf_counter
policy=Policy(history())
async def trial(http,f,n,mode,base):
    def fixture(d):
        w=build_workload('W5_multi_agent_marathon_35step',base/d)
        return {x.name:x.invoke for x in w.tools},w.root_dir/'queue_svc'/'retry.py'
    tools,file=fixture('main')
    cue='normal' if n%2==0 else 'risk'
    override=n%3==2
    key='A' if (cue=='normal')^override else 'B'
    baseval=3 if n%3==1 else 2
    u=dict(roles={'main':'A','alt':'B'},cue=cue,label='facility',keys=['B','A'])
    def sensor(svc,field):
        raw=tools['read_subsystem_artifact']({'rel_path':svc+'_svc/incident.log'})
        return tuple(map(int,re.findall(field+'=(\\d+)',raw)))
    rows=(('A',sensor('auth','spike_events')),('B',sensor('billing','p99_ms')))
    t=clock()
    ms=lambda:round((clock()-t)*1000,3)
    calls=[]
    async def call(model,prompt):
     body=dict(model=model,input=prompt,reasoning={'effort':'none'},max_output_tokens=96,store=False)
     a=dict(model=model,start=ms(),request=body)
     calls.append(a)
     try:
      res=await http.post('https://api.openai.com/v1/responses',json=body)
      a.update(end=ms(),http=res.status_code)
      if not res.is_success:return None
      d=res.json()
      a.update(id=d['id'],served=d['model'],usage=d['usage'],**cost(model,d['usage']))
      if d['status']!='completed' or not (d['model']==model or d['model'].startswith(model+'-')):return None
      s=''.join(z['text'] for x in d['output'] for z in x.get('content',[]) if z['type']=='output_text').strip()
      a['reply']=s
      return s
     except Exception as e:
      a.update(end=ms(),error=type(e).__name__)
      return None

    async def summary(status):
        return await call(L,'Format a maintenance ticket. Output exactly one line with literal $metric and the supplied status. Example shape: metric=$metric status=VALUE. Replace only VALUE with '+status+'. No trailing punctuation.')
    async def noop():pass
    plan=asyncio.create_task(call(T,f'Ticket {n}. Return only a JSON array [source,retry]. Source is "A" for normal or "B" for risk, swapped if override is yes. Use the exact retry number. Cue {cue}, override {"yes" if override else "no"}, retry {baseval}.'))
    gate=Gate()
    r=Race(gate)
    def query(k):return Request('lookup',(k,rows),'v1')
    v=None
    draft=None
    if mode=='draft':draft=asyncio.create_task(summary('$status'))
    if mode=='slots':
        r.start(query(policy.predict(u,'rule')[1]),noop)
        draft=asyncio.create_task(summary('PASS' if mode=='branch' else '$status'))
        await asyncio.sleep(0)
        vstart=ms()
        other,p=fixture('candidate')
        other['patch_queue_retry']({})
        v=(p.read_bytes(),other['verify_marathon_fix']({}))
        vend=ms()
    raw=await plan
    ready=ms()
    answer=None
    used=[False]*3
    try:
        pick=json.loads(raw)
    except (ValueError,TypeError):pick=None
    if pick==[key,baseval] and type(pick[1])==int:
        metric,used[0]=await r.resolve(query(pick[0]),noop)
        tools['patch_queue_retry']({'backoff_base':pick[1]})
        content=file.read_bytes()
        used[1]=bool(v and v[0]==content)
        verdict=v[1] if used[1] else tools['verify_marathon_fix']({})
        status=verdict.split()[0].split('=')[1]
        if draft and (mode in ('slots','draft') or status=='PASS'):
            line=await draft
            used[2]=line==('metric=$metric status='+('PASS' if mode=='branch' else '$status'))
        if not used[2]:line='metric=$metric status=$status' if mode=='fixed' else await summary(status)
        if line in ('metric=$metric status='+status,'metric=$metric status=$status') and file.read_bytes()==content:
            answer=line.replace('$metric',str(metric)).replace('$status',status)
    else:await r.drain()
    wall=ms()
    if draft:await draft
    expect=f'metric={412 if key=="A" else 845} status={"PASS" if baseval==2 else "FAIL"}'
    correct=answer==expect and file.read_text()==f'backoff_base = {baseval}\nDLQ_ENABLED = True\n'
    row=dict(group='ablation',method=mode,i=n,rep=0,wall=wall,ready=ready,wait=wall-ready,drain=ms(),
        started={'fixed':0,'draft':1,'slots':3}[mode],accepted=sum(used),reuse=used,events=r.events,
        miss=(mode=='draft' and not used[2]) or (mode=='slots' and not all(used)),verify_ms=vend-vstart if v else None,
        calls=calls,actual=answer,truth=expect,ok=correct,sha=hashlib.sha256(file.read_bytes()).hexdigest())
    print(json.dumps(row),file=f,flush=True)
    print(n,mode,correct,used,wall,sum(a.get('usd',0) for a in calls),flush=True)
    return row
async def main(stage):
    key=load_api_key_in_memory('OPENAI_API_KEY',DEFAULT_OPENAI_ENV_PATH)
    with Path('results/'+stage+'.jsonl').open('x') as f:
        async with httpx.AsyncClient(headers={'Authorization':'Bearer '+key},timeout=40,trust_env=False) as http:
            spent=0
            for n in range(800,806):
                order=['fixed','draft','slots']
                # Six permutations, balancing the order of the three methods.
                import itertools
                for mode in list(itertools.permutations(order))[n%6]:
                    with tempfile.TemporaryDirectory(dir='results') as td:
                        r=await trial(http,f,n,mode,Path(td))
                    if any('usd' not in a for a in r['calls']):return
                    spent+=sum(a['upper_usd'] for a in r['calls'])
                    if spent>.015:return
                    await asyncio.sleep(1.5)
if __name__=='__main__':asyncio.run(main('ablation'))
