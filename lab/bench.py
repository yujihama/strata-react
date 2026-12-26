import asyncio, json, random, sys, time, statistics, secrets, hashlib
from datetime import datetime,timezone
from pathlib import Path
from .core import Race,Gate,Request,bind,digest
from .data import generate,history,Policy
D=Path('results')
POL=Policy(history())
BASE={'plan':['off','pos'],'cont':['off','guess'],'branch':['off','one','both'],'verify':['off','early'],
      'synth':['off','pass'],'delegate':['off','always'],'replay':['off','literal']}
EXTRA={'plan':['role'],'cont':['future','known','post','dynamic'],'branch':['adaptive'],'verify':['stable'],
       'synth':['slots'],'delegate':['gate'],'replay':['rule'],'combo':['off','verify','slots','joint']}
def costs(profile):
    return {'infer':(12,4),'tool':(4,12),'busy':(7,7)}[profile]
def patch(x):return json.dumps(dict(retry=x,dlq=True))
def pick(u,method,group,policy):
    if method=='adaptive':return policy[u['profile']+str(u['noisy'])]['chosen']
    if method=='gate' and (u['noisy'] or u['profile']=='busy'):return 'off'
    if method=='role' and u['noisy']:return 'off'
    if method=='stable' and u['profile']=='busy':return 'off'
    return method

async def trial(group,method,u,v,policy):
    lm,tool=costs(u['profile'])
    busy=u['profile']=='busy'
    gate=Gate()
    sem=asyncio.Semaphore(1 if busy else 4)
    start=time.perf_counter()
    ms=lambda:round((time.perf_counter()-start)*1000,4)
    calls=[]
    async def delay(name,dur,model=False,spec=False):
        e=dict(name=name,ms=dur,spec=spec,begin=ms(),model=model)
        calls.append(e)
        try:
            async with sem:
                e['run']=ms()
                if dur>0:
                    # A real worker may keep running after cancellation. Drain it and charge the tail.
                    worker=asyncio.create_task(asyncio.to_thread(time.sleep,dur/1000))
                    try:await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        e['cancel']=ms()
                        await worker
                        raise
        except asyncio.CancelledError:
            e.setdefault('cancel',ms())
            raise
        finally:e['end']=ms()
    m=pick(u,method,group,policy)
    r=Race(gate)
    def req(op,*args):return Request(op,args,gate.version,tuple(gate.history))
    def launch(q):r.start(q,lambda:delay(q.op,child,model and child>0,True))
    def normal():return delay(q.op,child,model and child>0)
    model=True
    synth=None
    split=None
    if group in ('plan','replay','delegate'):
        model=group=='delegate'
        child=lm if model else tool
        root=asyncio.create_task(delay('planner',lm,True))
        if m!='off':
            pred=POL.predict(u,'rule' if m in ('role','always','gate') else m)
            if pred:
                op,key=pred
                launch(req('delegate' if model else op,key,v['rows']))
        await root
        q=req('delegate' if model else 'lookup',v['target'],v['rows'])
        truth=max(x for k,a in v['rows'] if k==v['target'] for x in a)
    elif group=='cont':
        # known/post: operation supplied by caller. dynamic/future: operation revealed with observation.
        root=asyncio.create_task(delay('observe',tool))
        child=lm
        if m=='guess':launch(req('compute','add',42))
        if m=='future':launch(req('compute','add','$future'))
        if m=='known':
            child=0
            launch(req('compute',v['kind'],'$future'))
        await root
        if m=='post':child=0
        q=req('compute',v['kind'],v['value'] if m in ('guess','off') else '$future')
        x=v['value']+(7 if v['kind']=='add' else -7)
        truth=(x,x>=52)
    elif group=='branch':
        root=asyncio.create_task(delay('check',tool))
        child=lm
        if m in ('one','both'):launch(req('route',False))
        if m=='both':launch(req('route',True))
        await root
        q=req('route',v['fail'])
        truth='investigate' if v['fail'] else 'release'
    elif group in ('verify','combo'):
        child=tool
        model=False
        async def patcher():
            await delay('prepare',lm*.42,True)
            split.set()
            await delay('report',lm*.58,True)
        split=asyncio.Event()
        root=asyncio.create_task(patcher())
        if m in ('early','stable','verify','joint'):
            if u['unstable'] and m!='early':
                await split.wait()
                cand=v['late']
            else:cand=u['draft']
            launch(req('verify',patch(cand),u['suite']))
        if m in ('joint','slots'):
            synth=Race(Gate())
            # The format does not depend on the result. No evidence is committed here.
            synth.start(Request('compose',('$future','$ref.status'),'v1'),lambda:delay('compose',lm,True,True))
        await root
        q=req('verify',patch(v['actual']),u['suite'])
        truth=(v['actual']==u['suite'],digest([patch(v['actual']),u['suite']]))
    elif group=='synth':
        child=lm
        root=asyncio.create_task(delay('audit',tool))
        if m!='off':launch(req('compose','$future','PASS' if m=='pass' else '$ref.status'))
        await root
        q=req('compose','$future',('FAIL' if v['fail'] else 'PASS') if m!='slots' else '$ref.status')
        truth=f"metric={v['metric']} status="+('FAIL' if v['fail'] else 'PASS')
    ready=ms()
    val,hit=await r.resolve(q,normal)
    events=r.events
    accepted=int(hit)
    if group=='cont':val=bind(val,v['value'])
    if group in ('synth','combo'):
        if group=='combo':
            assert val==truth
            status='PASS' if val[0] else 'FAIL'
            truth=f"metric={v['metric']} status="+('FAIL' if v['fail'] else 'PASS')
            if synth:
                fmt,used=await synth.resolve(Request('compose',('$future','$ref.status'),'v1'),lambda:delay('compose',lm,True))
                events+=synth.events
                accepted+=int(used)
            else:
                fmt,_=await Race(Gate()).resolve(Request('compose',('$future','$ref.status'),'v1'),lambda:delay('compose',lm,True))
        else:fmt,status=val,('FAIL' if v['fail'] else 'PASS')
        assert fmt[1]=='$future' and fmt[3] in (status,'$ref.status')
        val=fmt[0]+str(v['metric'])+fmt[2]+status
    wall=ms()
    return dict(group=group,method=method,selected=m,profile=u['profile'],label=u['label'],noisy=u['noisy'],
                wall=wall,ready=ready,wait=wall-ready,started=len(events),accepted=accepted,
                discard=len(events)-accepted,miss=bool(events) and not hit and group!='combo',
                cancel_ms=sum(e['end']-e['cancel'] for e in calls if 'cancel' in e),
                model_calls=sum(e['model'] and 'run' in e for e in calls),actual=val,truth=truth,ok=val==truth,
                committed=len(gate.history),calls=calls,events=events)

def calibrate(rows):
    table={}
    # Time per additional simulated inference is a user preference, varied in analysis.
    for p in ['infer','tool','busy']:
        for noisy in [True,False]:
            rr=[x for x in rows if x['profile']==p and x['noisy']==noisy and x['group']=='branch']
            base={(x['i'],x['rep']):x for x in rr if x['method']=='off'}
            options={}
            for name in ('off','one','both'):
                a=[x for x in rr if x['method']==name]
                delta=lambda x:base[x['i'],x['rep']]['wall']-x['wall']
                avg=statistics.mean
                gain=avg(map(delta,a))
                cost=avg(x['model_calls']-base[x['i'],x['rep']]['model_calls'] for x in a)
                prob=avg(x['accepted'] for x in a)
                hide=avg(min(e['end']-e['run'] for e in x['calls']) for x in base.values())
                recovery=avg([ -delta(x) for x in a if x['miss']] or [0])
                overhead=prob*hide-(1-prob)*recovery-gain
                options[name]=dict(n=len(a),p=prob,hide=hide,recovery=recovery,residual=overhead,
                    gain=gain,extra=cost,score=gain-1.6*cost)
            table[p+str(noisy)]=dict(chosen='off' if p=='busy' else max(options,key=lambda k:options[k]['score']),options=options)
    return table

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def fixed():
    inputs=list(Path('lab').glob('*.py'))+[Path('snapshot.json'),D/'policy.json',D/'history.json']
    return {f.as_posix():sha(f) for f in inputs}
def freeze():
    assert all(sha(p)==h for p,h in json.loads(Path('snapshot.json').read_text())['sha256'].items())
    with (D/'freeze.json').open('x') as f:json.dump(dict(at=datetime.now(timezone.utc).isoformat(),inputs=fixed()),f,indent=2)
async def main(stage):
    variants={g:v.copy() for g,v in BASE.items()}
    if stage not in ('first','cal'):
        for g,v in EXTRA.items():variants.setdefault(g,[]).extend(v)
    policy={}
    if stage in ('first','cal'):
        (D/'history.json').write_text(json.dumps(history(),ensure_ascii=False),encoding='utf8')
    else:policy=json.loads((D/'policy.json').read_text())
    seed,n={'first':(5100,36),'cal':(7200,48),'retest':(6400,24),'paired':(8400,24),'final':(None,48)}[stage]
    if stage=='final':
        assert all(sha(p)==h for p,h in json.loads(Path('snapshot.json').read_text())['sha256'].items())
        assert fixed()==json.loads((D/'freeze.json').read_text())['inputs']
        seed=int(sys.argv[2]) if len(sys.argv)>2 else secrets.randbits(40)
    rows=[]
    with (D/(stage+'.jsonl')).open('x',encoding='utf8') as f:
        for i in range(n):
            u,v=generate(seed,i,stage=='final')
            order=[(g,m) for g in variants for m in variants[g]]
            random.Random(seed+i).shuffle(order)
            for rep in range(2):
                for idx,(g,m) in enumerate(order if not rep else reversed(order)):
                    x=await trial(g,m,u,v,policy)
                    x.update(seed=seed,i=i,rep=rep,idx=idx,case=digest([u,v]))
                    rows.append(x)
                    print(json.dumps(x,ensure_ascii=False),file=f)
                f.flush()
            if i%6==5:print(stage,i+1,len(rows),sum(not x['ok'] for x in rows))
    if stage in ('first','cal'):(D/('policy.json' if stage=='cal' else 'initial_policy.json')).write_text(json.dumps(calibrate(rows),indent=2))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:asyncio.run(main(sys.argv[1]))
