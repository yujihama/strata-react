import random
from collections import Counter

def generate(seed,i,held=False):
    r=random.Random(seed+i)
    group=i%4
    names=['billing','queue','refund','quota'] if not held else ['billing','港湾','病棟在庫','荷重']
    label=names[group]
    cue='risk' if r.random()<.5 else 'normal'
    noisy=group==2
    drift=held and group==3
    p=.5 if noisy else .91
    primary=(cue=='normal') ^ (r.random()>p) ^ drift
    keys=[label+suffix for suffix in ('-a','-b')] if not held or group==0 else [label+str(r.randrange(10,99))+'東',label+str(r.randrange(10,99))+'西']
    # Public role bindings do not encode the selected role.
    roles=dict(zip(('main','alt'),keys))
    target=keys[0 if primary else 1]
    rows=[(key,tuple(r.randrange(2,90) for _ in range(4))) for key in keys]
    if (held and group!=0) or r.random()<.25:rows.reverse()
    kind='sub' if r.random()<(.55 if noisy or drift else .10) else 'add'
    value=r.choice([42,42,42,53]) if not held and group==0 else r.randrange(1,101)
    fail=r.random()<(.5 if noisy else .85 if drift else .12)
    metric=r.randrange(1,1001)
    suite=r.choice([2,3,4])
    change=r.random()<(.60 if noisy else .20)
    actual=suite+int(fail)
    draft=actual if not change else (actual+1)
    profile=['infer','tool','busy'][(i//4)%3]
    public=dict(label=label,cue=cue,roles=roles,keys=[x[0] for x in rows],noisy=noisy,profile=profile,
                draft=draft,suite=suite,unstable=change and r.random()<.8)
    return public,dict(target=target,rows=tuple(rows),kind=kind,value=value,fail=fail,metric=metric,
                       actual=actual,late=actual if r.random()<.88 else draft)

def history():
    out=[]
    for i in range(192):
        u,v=generate(1200,i)
        # Failed first steps are followed by a correction, not treated as successful observations.
        pos=u['keys'].index(v['target'])
        if i%3==0:out.append([u,'lookup',u['keys'][1-pos],False])
        out.append([u,'lookup',v['target'],True])
    return out

class Policy:
    def __init__(self,traces):
        self.literal=Counter()
        self.position=Counter()
        self.rules=Counter()
        for u,op,arg,success in traces:
            c=u['cue']
            if success:
                self.literal[u['label'],c,op,arg]+=1
                self.position[c,u['keys'].index(arg)]+=1
            role=next(k for k,v in u['roles'].items() if v==arg)
            self.rules[c,op,role]+=1 if success else -1
    def predict(self,u,method):
        c=u['cue']
        if method=='rule':
            op,role=max(((op,k) for cue,op,k in self.rules if cue==c),key=lambda x:self.rules[c,*x])
            return op,u['roles'][role]
        if method=='literal':
            key=max(u['keys'],key=lambda k:self.literal[u['label'],c,'lookup',k])
            if not self.literal[u['label'],c,'lookup',key]:return None
        else:
            key=u['keys'][max(range(2),key=lambda n:self.position[c,n])]
        return 'lookup',key
