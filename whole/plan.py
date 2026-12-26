from pathlib import Path
import json,hashlib
T,L='gpt-6.1-terra','gpt-6-luna'
W,M='W5_live_parallel_incident_4subagents','W5_multi_agent_marathon_35step'
def schedule(label):
    if label=='probe':return [(m,'combo',0,W) for m in (T,L)]
    if label=='marathon':return [(m,k,i,M) for i,m in enumerate((T,L)) for k in (['off','combo'] if i==0 else ['combo','off'])]
    if label=='main':
        # Two counterbalanced pairs per half, all arms in one process and one request stream.
        plan=[]
        for i,order in enumerate(['ocr','rco','cro','orc'],1):
            for m in ([T,L] if i%2 else [L,T]):
                plan.extend((m,dict(o='off',r='ready',c='combo')[k],i,W) for k in order)
        return plan
    raise ValueError(label)
