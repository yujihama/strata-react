"""Rebuild reports without authentication. Resample whole cases, keeping reversal pairs intact."""
from pathlib import Path
import statistics as S, random, json, math, csv, hashlib,sys
from collections import defaultdict
D=Path('results')
def read(stage):return [json.loads(x) for x in (D/f'{stage}.jsonl').read_text(encoding='utf8').splitlines()]
def quant(data,p):
    return sorted(data)[math.ceil(len(data)*p)-1] if data else None
def med(xs):
    xs=list(xs)
    return S.median(xs) if xs else None
def dump(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for x in rows:w.writerow({k:round(y,7) if type(y)==float else y for k,y in x.items()})
def bootstrap(data):
    r=random.Random(1949)
    d=[S.mean(v) for v in data.values()]
    b=[sum(r.choices(d,k=len(d)))/len(d) for _ in range(2000)]
    return S.mean(d),quant(b,.025),quant(b,.975)
def summarize(stage,rows,by='',ci=True):
    table=[]
    groups=defaultdict(list)
    for x in rows:groups[x['group'],x.get(by,'')].append(x)
    for (g,part),rr in groups.items():
        for m in sorted({x['method'] for x in rr}):
            a=[x for x in rr if x['method']==m]
            ref={'cold':'ready','wave':'wave','attribution':'fixed','ablation':'fixed'}.get(g,'off')
            if m in ('known','post'):ref='post'
            if m in ('dynamic','future') and g=='cont':ref='dynamic'
            base={(x['i'],x['rep']):x for x in rr if x['method']==ref}
            times=[x['wall'] for x in a]
            pairs=defaultdict(list)
            misses=[]
            for x in a:
                y=base[x['i'],x['rep']]
                assert y.get('case')==x.get('case')
                delta=y['wall']-x['wall']
                pairs[x['i']].append(delta)
                if x.get('miss'):misses.append(-delta)
            gain,lo,hi=bootstrap(pairs) if ci else (S.mean(t for v in pairs.values() for t in v),None,None)
            started=sum(x.get('started',0) for x in a)
            used=sum(x.get('accepted',0) for x in a)
            tail=sum(x.get('cancel_ms',0) for x in a)
            ok=sum(x['ok'] for x in a)
            usd=sum(x.get('usd',0) for x in a)
            api='usd' in a[0]
            table.append(dict(stage=stage,group=g,part=part,method=m,ref=ref,n=len(a),cases=len(pairs),ok=ok,
                 p50=med(times),p95=quant(times,.95),gain=gain,lo=lo,hi=hi,wins=sum(t>0 for v in pairs.values() for t in v),
                 started=started,used=used,discard=started-used,hit=used/started if started else None,
                 discard_rate=1-used/started if started else None,miss_n=len(misses),miss_penalty=med(misses),miss_p95=quant(misses,.95),
                 wait=med(x['wait'] for x in a if 'wait' in x),cancel_tail_ms=tail,
                 calls=sum(x.get('model_calls',0) for x in a) if 'model_calls' in a[0] else None,
                 usd=usd if api else None,per_ok=usd/ok if api and ok else None,
                 **{k:sum(x[k] for x in a) if api else None for k in ('input','output','read','write','waste','drain_ms')}))
    return table
def normalize(stage):
    a=read(stage)
    for x in a:
        if stage in ('live','future'):
            calls=x['calls']
            x.update(group=stage,method=x['mode'],i=x['n'],rep=0,started=int(x['mode'] not in ('fixed','off')),
              miss=x['unused'],drain_ms=x['drain']-x['wall'],model_calls=len(calls),
              waste=sum(c['usd'] for c in calls[1:2]) if x['unused'] else 0,
              **{k:sum(c[k] for c in calls) for k in ('usd','input','output','read','write')})
        if stage in ('w5live','attribution','ablation'):
            calls=x['calls']
            x['group']=stage
            x.update(drain_ms=x['drain']-x['wall'],model_calls=len(calls),
              waste=calls[1]['usd'] if x['started'] and not x['reuse'][2] else 0,
              **{k:sum(c[k] for c in calls) for k in ('usd','input','output','read','write')})
        if stage=='controls':
            x['cancel_ms']=sum(e['end']-e['cancel'] for e in x['events'] if isinstance(e,dict) and 'cancel' in e)
            if x['group']=='w5':
                x['started']=int(x['method']=='early')
                x['miss']=x['started'] and not x['accepted']
    return a

if __name__=='__main__':
    summary=[]
    for stage in ['first','cal','retest','paired','final','controls','cold','live','future','w5live','attribution','ablation']:
        if not (D/f'{stage}.jsonl').exists():continue
        a=normalize(stage)
        if not a:continue
        print(stage,len(a),sum(x['ok'] for x in a))
        summary+=summarize(stage,a)
        if stage=='final':
            for by in ('profile','label'):dump(by,summarize(stage,a,by,False))
        if stage=='cold':dump('drift',summarize(stage,a,'drift'))
    dump('summary',summary)
    for row in summary:
        if row['stage'] in ('final','cold','live','future','controls','w5live','attribution','ablation'):
            print(' '.join(str(round(row[k],2)) if isinstance(row[k],float) else str(row[k]) for k in
              'group method p50 p95 gain lo hi used started miss_penalty calls'.split()))
