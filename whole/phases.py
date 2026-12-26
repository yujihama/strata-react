"""Partition observed finalization latency without summing parallel requests."""
import json,csv,statistics as S
from .analyze import load,emit
from .plan import T,L

def union(calls):
    end=total=0
    for start,stop in sorted((x['start'],x['end']) for x in calls):
        total+=max(0,stop-max(start,end))
        end=max(stop,end)
    return total

def split(row):
    tasks=[t for t in row['tasks'] if t.get('end') and (t['scope']=='main' or 'adopt' in row['special'])]
    first=min((x['start'] for x in tasks),default=row['wall'])
    last=max((x['end'] for x in tasks),default=first)
    patch=next((x for x in tasks if x['role']=='patcher'),None)
    verify=next((x for x in tasks if x['role']=='verifier'),None)
    tail=next((x for x in sorted(tasks,key=lambda x:-x['end'])),None)
    tot=union(row['calls'])
    assert 0<=first<=last<=row['wall'] and tot<=row['wall']
    return dict(stage=row['stage'],model=row['model'],mode=row['mode'],pair=row['pair'],first_s=first/1e3,
        team_s=(last-first)/1e3,finish_s=(row['wall']-last)/1e3,http_union_s=tot/1e3,wall_s=row['wall']/1e3,
        verify_gap_s=(verify['start']-patch['end'])/1000 if (verify and patch) else None,
        verify_last=int(tail is not None and tail['role']=='verifier'),last=tail['role'] if tail else 'none',
        after_verifier_s=(last-verify['end'])/1000 if verify else None)
def main():
    rows=[split(r) for stage in ['main','long','named'] for r in load(stage)]
    emit('phases',rows)
    for model in (T,L):
        for mode in ('off','ready','combo'):
            rr=[r for r in rows if r['stage']=='main' and r['model']==model and r['mode']==mode]
            if not rr:continue
            print(model,mode,len(rr),*[round(S.mean(l),3) if (l:=[r[k] for r in rr if r[k]!=None]) else '-' for k in ('first_s','team_s','finish_s','wall_s','http_union_s','verify_gap_s','after_verifier_s')],[r['last'] for r in rr])
if __name__=='__main__':main()
