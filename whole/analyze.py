"""Offline-only receipt audit and paired estimates for W5; no model is instantiated."""
import json, csv, re, hashlib, statistics as S, math, itertools, tempfile
from pathlib import Path
from collections import defaultdict,Counter
from .plan import W,M,L,T,schedule
from .lock import config
from benchmarks.run_live_experiments import _build_live_workload
from benchmarks.workloads import build_workload
D=Path('whole/data')
def h(data):return hashlib.sha256(data).hexdigest()
def load(stage):
    path=D/(stage+'.jsonl')
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
def emit(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(v,8) if type(v)==float else v for k,v in row.items()})
def pct(vals,p):return sorted(vals)[math.ceil(len(vals)*p)-1]
def stats(xs):
    means=[S.mean(t) for t in itertools.product(xs,repeat=len(xs))]
    return dict(n=len(xs),mean=S.mean(xs),median=S.median(xs),low=pct(means,.025),high=pct(means,.975),wins=sum(x>0 for x in xs))
def receipts(row,seen):
    totals=Counter()
    for a in row['calls']:
        assert a['http']==200 and a['id'] not in seen and a['served']==row['model']
        assert a['cap']==(4096 if a['role']=='root' else 640) and 0<=a['start']<=a['end']<=row['wall']
        seen.add(a['id'])
        u=a['usage'];d=u['prompt_tokens_details']
        i,o,c,w=u['prompt_tokens'],u['completion_tokens'],d['cached_tokens'],d['cache_write_tokens']
        assert i+o==u['total_tokens'] and 0<=c+w<=i
        rates={T:[1,5,.05,1.25],L:[.1,.5,.01,.125]}[row['model']]
        usd=sum(k*v for k,v in zip(rates,[i-c-w,o,c,w]))/1e6
        assert abs(usd-a['usd'])<1e-10
        totals.update(dict(calls=1,input=i,output=o,cache_read=c,cache_write=w,usd=usd,
             private_calls=int(a['scope']=='private'),private_usd=usd if a['scope']=='private' else 0))
    assert abs(totals['usd']-row['usd'])<1e-9
    return totals

def inspect(row,spec,seen):
    receipt=receipts(row,seen)
    disk=spec.root_dir/'queue_svc/retry.py'
    disk.write_text(row['disk'])
    assert spec.verifier(row['final'],spec.root_dir)[0]==row['strict']
    ops=[e for e in row['events'] if e['scope']=='main' and 'end' in e]
    patches=[e for e in ops if e['op']=='patch_queue_retry']
    vs=[e for e in ops if e['op'].startswith('verify_')]
    dig=h(disk.read_bytes())
    actual=spec.tools[-1].invoke({})
    valid=[e for e in vs if patches and e['start']>=patches[-1]['end'] and e.get('version')==dig==patches[-1]['version'] and e['hash']==h(actual.encode()) and actual.startswith('VERIFY=PASS')]
    logs={x+'_svc/incident.log' for x in ['auth','billing','cache','queue']}
    if row['workload']==M:logs|={f'ops_shard_{i}.log' for i in range(1,7)}
    read=set()
    for e in ops:
        if e['op']=='read_subsystem_artifact':
            rel=e['kwargs'].get('rel_path','').lstrip('/\\')
        elif e['op']=='inspect_ops_shard':rel='ops_shard_'+str(e['kwargs'].get('shard_id'))+'.log'
        else:continue
        if rel in logs and h((spec.root_dir/rel).read_text().encode())==e['hash']:read.add(rel)
    sp=row['special']
    tasks=[x for x in row['tasks'] if x['scope']=='main' or 'adopt' in sp]
    roles={x['role'] for x in tasks}
    four={'explorer','analyzer','patcher','verifier'}<=roles
    ok4={x['role'] for x in tasks if x.get('status')=='ok'}>={'explorer','analyzer','patcher','verifier'}
    patch_task=next((x for x in tasks if x['role']=='patcher' and 'end' in x),None)
    vt=next((x for x in tasks if x['role']=='verifier'),None)
    verify_start=vt['start'] if vt else None
    patch_end=patch_task['end'] if patch_task else None
    patch_write=patches[-1]['end'] if patches else None
    if 'adopt' in sp:
        assert patch_end<=sp['adopt'] and valid and sp['patch_status']=='ok'
        assert len(patches)==1 and patch_write<=sp['verify_launch']<=sp['verify_return']<=sp['adopt']
        assert all(e['op'].startswith('verify_') and e.get('version')==dig and e['hash']==h(actual.encode()) for e in row['events'] if e['scope']=='private')
    if 'bound' in sp:
        assert read==logs and valid and len(patches)==1 and sp['bound']>=valid[-1]['end']
    exact=disk.read_text()=='backoff_base = 2\nDLQ_ENABLED = True\n'
    patch_only=row['changed']==['queue_svc/retry.py']
    observed=bool(logs==read and exact and valid and patch_only)
    normalized=bool(all(re.search(rx,row['final'],re.I) for rx in
                        (r'\b412\b',r'\b845\s*ms\b',r'\b63\s*%',r'\bbackoff_base\s*=\s*2\b',r'\bdlq_enabled\s*=\s*true\b',r'\bpass\b')))
    covered=bool(row['strict'] and observed)
    evidence=bool(covered and len(patches)==1 and four and patches[0]['role']=='patcher' and any(e['role']=='verifier' for e in valid))
    root=[x for x in row['calls'] if x['role']=='root']
    return dict(stage=row['stage'],model=row['model'],mode=row['mode'],pair=row['pair'],idx=row['idx'],
        wall_s=row['wall']/1000,strict=int(row['strict']),covered=int(covered),four=int(four),ok4=int(ok4),
        evidence=int(evidence),observed=int(observed),normalized=int(normalized),all_ok=int(evidence and ok4 and all(x.get('status')=='ok' for x in tasks)),reads=len(read),missing=' '.join(sorted(logs-read)),writes=len(patches),changed_only=int(patch_only),
        blocked_duplicates=sum(e['op']=='duplicate_request' for e in ops),verified=int(bool(valid)),patch_s=patch_write/1000 if patches else None,
        patch_finish_s=patch_end/1000 if patch_end else None,verify_s=verify_start/1000 if vt else None,
        lead_s=(patch_end-verify_start)/1000 if (patch_end and vt) else None,
        verify_finish_s=vt.get('end',0)/1000 if vt else None,final_root_s=(root[-1]['end']-root[-1]['start'])/1000 if 'bound' not in sp else 0,
        root_calls=len(root),eligible=int('eligible' in sp),launched=int('verify_launch' in sp),adopted=int('adopt' in sp),
        rejected=int('rejected' in sp),bound=int('bound' in sp),partial=sum(x.get('status')!='ok' for x in tasks),**receipt)
def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['stage'],row['model'],row['mode']].append(row)
    for (stage,model,mode),a in groups.items():
        times=[x['wall_s'] for x in a]
        ss={key:sum(x[key] for x in a) for key in ('strict','covered','evidence','four','ok4','observed','normalized','all_ok','writes','blocked_duplicates','verified','eligible','launched','adopted','rejected','bound','calls','root_calls','input','output','cache_read','cache_write','usd','private_calls','private_usd')}
        yield dict(stage=stage,model=model,mode=mode,n=len(a),p50=S.median(times),p95=pct(times,.95),mean=S.mean(times),
              usd_ok=ss['usd']/ss['strict'] if ss['strict'] else None,**ss)
def comparison(rows):
    for stage in ('main','long','named'):
        for m in (T,L):
            for base,test in [('off','combo'),('off','ready'),('ready','combo')]:
                query=lambda mode:{x['pair']:x for x in rows if (x['stage'],x['model'],x['mode'])==(stage,m,mode)}
                a,b=query(base),query(test)
                if not a or not b:continue
                keys=sorted(a.keys() & b.keys())
                if not keys:continue
                before=[a[k]['wall_s'] for k in keys]
                after=[b[k]['wall_s'] for k in keys]
                deltas=[a[k]['wall_s']-b[k]['wall_s'] for k in keys]
                yield dict(stage=stage,model=m,base=base,test=test,**stats(deltas),pct_mean=100*(1-sum(after)/sum(before)),
                    pct_median=100*(1-S.median(after)/S.median(before)),cost_change=100*(sum(b[k]['usd'] for k in keys)/sum(a[k]['usd'] for k in keys)-1),
                    delta_series=' '.join(f'{d:.3f}' for d in deltas))
def run(require=False):
    cfg=json.loads(Path('whole/frozen.json').read_text())
    assert {k:v for k,v in cfg.items() if k!='at'}==json.loads(json.dumps(config()))
    rows=[];seen=set();identity={}
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        specs={W:_build_live_workload(W,Path(tmp)/'a'),M:build_workload(M,Path(tmp)/'b')}
        for stage in ['pilot','probe','main','marathon','long','named']:
            data=load(stage)
            if stage=='main' and require:assert len(data)==len(schedule(stage))
            if stage=='long':
                assert h(Path('whole/extended.py').read_bytes())==json.loads(Path('whole/limit.json').read_text())['sha256']
                if require:assert len(data)==len(schedule('marathon'))
            if stage=='named' and (data or require):
                from .named import PLAN,settings
                assert json.loads(json.dumps(settings()))=={k:v for k,v in json.loads(Path('whole/named.json').read_text()).items() if k!='at'}
                if require:assert len(data)==len(PLAN)
            for idx,r in enumerate(data):
                if stage=='named':assert (r['model'],r['mode'],r['pair'],r['workload'])==PLAN[idx]
                assert r['idx']==idx and r['stage']==stage
                if stage in ('main','marathon','long'):assert (r['model'],r['mode'],r['pair'],r['workload'])==schedule('marathon' if stage=='long' else stage)[idx]
                key=(r['workload'],stage=='named')
                assert identity.setdefault(key,(r['original'],r['prompt']))==(r['original'],r['prompt'])
                rows.append(inspect(r,specs[key[0]],seen))
    totals=list(aggregate(rows))
    emit('trials',rows);emit('summary',totals)
    comp=list(comparison(rows))
    if comp:emit('paired',comp)
    summary=dict(trials=len(rows),unique_calls=len(seen),**{k:round(sum(x[k] for x in rows),9) for k in ('strict','covered','four','evidence','input','output','cache_read','cache_write','usd')})
    (D/'audit.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    for r in totals:print(r['stage'],r['model'],r['mode'],r['n'],round(r['p50'],2),'strict,covered,evidence,four,bound,launched,adopted',*[r[k] for k in ('strict','covered','evidence','four','bound','launched','adopted')])
    for r in comp:print(r['model'],r['base'],r['test'],round(r['pct_mean'],1),r['delta_series'])
if __name__=='__main__':
    import sys
    run('--complete' in sys.argv)
