"""Independent reconciliation of saved trials, requests, usage and versioned inputs."""
from analyze import read,normalize,D
import csv,hashlib,json,random,statistics as S
from pathlib import Path
from lab.data import generate
from lab.bench import fixed,sha
from lab.core import digest
from collections import Counter
from decimal import Decimal
import sys
origin=json.loads(Path('snapshot.json').read_text())['sha256']
assert all(sha(p)==h for p,h in origin.items())
assert fixed()==json.loads((D/'freeze.json').read_text())['inputs']
for a,p in [('live','lab/live.py'),('future','lab/continuation.py'),('w5live','w5live.py'),('attribution','attribution.py'),('ablation','ablation.py')]:
    assert sha(p) in (D/(a+'.lock')).read_text(encoding='utf-8-sig').lower()
counts={}
for stage,n in dict(first=1080,cal=1440,retest=1392,paired=1392,final=2784,controls=144,cold=288).items():
    rows=read(stage)
    counts[stage]=len(rows)
    assert len(rows)==n and len({(x['group'],x['method'],x['i'],x['rep']) for x in rows})==n
    assert all(x['ok'] and x.get('actual')==x.get('truth') for x in rows)
    if stage in ('cold','controls'):continue
    d={(x['group'],x['method'],x['i'],x['rep']):x for x in rows}
    size=len({(x['group'],x['method']) for x in rows})
    for x in rows:
        assert x['idx']+d[x['group'],x['method'],x['i'],1-x['rep']]['idx']==size-1
        assert x['committed']==1 and x['started']==x['accepted']+x['discard']
        assert all(e['end']<=x['wall']+.01 for e in x['calls'])
        u,v=generate(x['seed'],x['i'],stage=='final')
        assert x['case']==digest([u,v])
        g=x['group']
        if g in ('plan','delegate','replay'):y=max(dict(v['rows'])[v['target']])
        elif g=='cont':
            amount=v['value']+{'add':7,'sub':-7}[v['kind']]
            y=[amount,amount>51]
        elif g=='branch':y='investigate' if v['fail'] else 'release'
        elif g=='verify':
            assert x['actual'][0]==(not v['fail'])
            continue
        else:y='metric='+str(v['metric'])+' status='+('PASS' if not v['fail'] else 'FAIL')
        assert x['actual']==y
for x in read('controls'):
    if x['group']=='wave':
        ev={e['k']:e for e in x['events']}
        assert ev['verify']['start']>=ev['patch']['end']
    if x['group']=='w5':
        assert x['accepted']==(x['method']=='early' and x['i']%4!=3)
        assert sum(e[0]=='verify_start' for e in x['events'])==1+int(x['method']=='early' and x['i']%4==3)
for x in read('cold'):
    assert x['truth']==x['actual']
seen=set()
usage=[]
for stage,n in dict(pilot=1,check=4,live=16,fpilot=4,future=32,wpilot=3,w5live=18,attribution=18,ablation=18).items():
    rows=read(stage)
    assert len(rows)==n
    counts[stage]=len(rows)
    for row in rows:
        assert row['ok']
        if 'target' in row:
            i=row['n']
            rng=random.Random(i)
            if stage in ('live','pilot','check'):
                a,b=[[rng.randrange(10,99) for _ in range(5)] for _ in range(2)]
                assert row['answer']==str(max(b if i%4==3 else a))
            else:
                x=min(rng.sample(range(5,90),6))+7
                assert row['answer']==[x,x>=52]
        else:
            j=row['i']
            assert row['actual']==('metric='+('412' if ((j%2==0) != (j%3==2)) else '845')+' status='+('FAIL' if j%3==1 else 'PASS'))
        assert row['drain']+.1>=max(x['end'] for x in row['calls'])
        for c in row['calls']:
            u=c['usage']
            assert c['model']==c['served']==c['request']['model'] and c['http']==200 and c['id'] not in seen
            seen.add(c['id'])
            i,o,r,w=u['input_tokens'],u['output_tokens'],u['input_tokens_details']['cached_tokens'],u['input_tokens_details']['cache_write_tokens']
            assert i+o==u['total_tokens']
            rates={'gpt-6.1-terra':[1,5,.05,1.25],'gpt-6-luna':[.1,.5,.01,.125]}[c['model']]
            usd=sum(x*y for x,y in zip(rates,[i-r-w,o,r,w]))/1e6
            assert abs(usd-c['usd'])<1e-10
            usage.append(dict(stage=stage,model=c['model'],input=i,output=o,read=r,write=w,usd=usd))
def roll(rows):return dict(calls=len(rows),**{k:round(sum(x[k] for x in rows),9) for k in ('input','output','read','write','usd')})
report=dict(snapshot=len(origin),counts=counts,unique_responses=len(seen),total=roll(usage),
    stages={s:roll([x for x in usage if x['stage']==s]) for s in sorted({x['stage'] for x in usage})},
    models={s:roll([x for x in usage if x['model']==s]) for s in sorted({x['model'] for x in usage})})
print(json.dumps(report,indent=2))
(D/'audit.json').write_text(json.dumps(report,indent=2))
