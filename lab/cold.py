"""Held-out cold-chain release. Manifest selection, temperature peak, route, certificate."""
import asyncio,json,time,random,sys
from pathlib import Path
from .core import Gate,Request,Race
from .data import Policy,history
from .bench import fixed,sha
POL=Policy(history())
async def delay(ms):await asyncio.to_thread(time.sleep,ms/1000)

async def run(seed,i,mode):
    rand=random.Random(seed+1000+i)
    lanes=['T'+str(x) for x in rand.sample(range(3000,9000),2)]
    roles=dict(zip(('main','alt'),lanes))
    rand.shuffle(lanes)
    rows=tuple((k,tuple(rand.randint(-8,12) for _ in range(5))) for k in lanes)
    cue=rand.choice(['normal','risk'])
    u=dict(cue=cue,label='cold',roles=roles,keys=lanes)
    # A signed routing override is learned only after fetching the manifest.
    override=rand.random()<(.9 if i%2 else .1)
    target=roles['main' if (cue=='normal') ^ override else 'alt']
    limit=rand.randint(7,11)
    g=Gate()
    start=time.perf_counter()
    now=lambda:1000*(time.perf_counter()-start)
    def req(op,*args):return Request(op,args,'v1',tuple(g.history))
    def read():return delay(11)
    def reason():return delay(9)
    async def manifest():
        await delay(14)
        return target
    parent=asyncio.create_task(manifest())
    unrelated=asyncio.create_task(delay(24))
    r=Race(g)
    if mode in ('rule','literal','joint'):
        guess=POL.predict(u,'rule' if mode=='joint' else mode)
        if guess:r.start(req(guess[0],guess[1],rows),read)
    selected=await parent
    if mode=='wave':await unrelated
    pick=now()
    peak,hit=await r.resolve(req('lookup',selected,rows),read)
    s=Race(g)
    fmt=Request('compose',('$future','$ref.status'),'v1')
    draft=Race(Gate())
    if mode in ('slots','joint'):draft.start(fmt,reason)
    decision,_=await s.resolve(req('route',peak>limit),reason)
    await unrelated
    form,used=await draft.resolve(fmt,reason)
    # Only publish after both observed peak and authoritative route are present.
    assert form==('metric=','$future',' status=','$ref.status')
    answer=f'{selected} metric={peak} status={decision}'
    g.store.put(answer)
    wall=now()
    data=dict(rows)[target]
    expected=f"{target} metric={sorted(data)[-1]} status="+('investigate' if any(x>limit for x in data) else 'release')
    return dict(group='cold',method=mode,i=i,wall=wall,ready=pick,actual=answer,truth=expected,
       ok=answer==expected,accepted=int(hit)+int(used),started=len(r.events)+len(draft.events),
       miss=bool(r.events) and not hit,events=r.events+draft.events,drift=i%2,seed=seed)
async def main():
    assert fixed()==json.loads(Path('results/freeze.json').read_text())['inputs']
    seed=json.loads(Path('results/final.jsonl').open(encoding='utf8').readline())['seed']
    with Path('results/cold.jsonl').open('x') as f:
        for i in range(24):
            methods=['wave','ready','literal','rule','slots','joint']
            random.Random(seed+i).shuffle(methods)
            for rep in range(2):
                for mode in methods[::1 if rep==0 else -1]:
                    x=await run(seed,i,mode)
                    print(json.dumps(dict(x,rep=rep)),file=f,flush=True)
                    assert x['ok']
if __name__=='__main__':asyncio.run(main())
