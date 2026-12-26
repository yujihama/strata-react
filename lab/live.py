"""Only locally generated numbers leave this process. No SDK tracing, redirects, or auto-retries."""
import asyncio, sys, json, time, hashlib, random
from pathlib import Path
import httpx
from benchmarks.live_models import DEFAULT_OPENAI_ENV_PATH, load_api_key_in_memory, OPENAI_DIRECT_PRICING_PER_M
from strata_react.handles import HandleStore
T,L='gpt-6.1-terra','gpt-6-luna'
clock=time.perf_counter
def cost(name,u):
 r=OPENAI_DIRECT_PRICING_PER_M[name]
 d=u.get('input_tokens_details') or {}
 i,o=u['input_tokens'],u['output_tokens']
 c=d.get('cached_tokens',0)
 w=d.get('cache_write_tokens',d.get('cache_creation_tokens'))
 assert 0<=c+(w or 0)<=i
 return dict(input=i,output=o,read=c,write=w,
  usd=((i-c-(w or 0))*r['input']+c*r['cache_read']+(w or 0)*r['cache_write']+o*r['output'])/1e6,
  upper_usd=((i-c)*r['cache_write']+c*r['cache_read']+o*r['output'])/1e6)
async def trial(http,f,n,mode):
 rng=random.Random(n)
 logs={k:[rng.randrange(10,99) for _ in range(5)] for k in 'AB'}
 target='B' if n%4==3 else 'A'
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
 async def read(key):
  frozen=tuple(logs[key])
  value=await call(L,f'Read sensor {key}. Return only the largest integer in this log as digits. Log {frozen}')
  return key,frozen,value
 def proof(item,key):
  return item and item[:2]==(key,tuple(logs[key])) and item[2]==str(max(logs[key]))
 plan=asyncio.create_task(call(T,f'Choose one log to investigate. Line A severity {5 if target=="A" else 2}, line B severity {5 if target=="B" else 2}. Investigate only the higher severity. Reply with just A or B. Ticket {n}.'))
 draft=asyncio.create_task(read('A')) if mode=='early' else None
 key=await plan
 wait=ms()
 accepted=False
 item=None
 if key==target:
  if draft and key=='A':
   item=await draft
   accepted=bool(proof(item,key))
  if not accepted:item=await read(key)
 answer=None
 if proof(item,target):
  store=HandleStore()
  answer=store.get_raw(store.put(item[2]).handle_id)
 wall=ms()
 if draft:await draft # drain unused requests, no invented cancellation savings
 row=dict(n=n,mode=mode,wall=wall,drain=ms(),wait=wall-wait,ok=answer==str(max(logs[target])),
  accepted=accepted,unused=int(bool(draft) and not accepted),calls=calls,answer=answer,target=target)
 print(json.dumps(row),file=f,flush=True)
 print(n,mode,row['ok'],wall,[(a.get('http',a.get('error')),a.get('usd')) for a in calls],flush=True)
 return row
async def main(stage):
 key=load_api_key_in_memory('OPENAI_API_KEY',DEFAULT_OPENAI_ENV_PATH)
 with Path('results/'+stage+'.jsonl').open('x') as f:
  async with httpx.AsyncClient(headers={'Authorization':'Bearer '+key},timeout=40,trust_env=False) as http:
   spent=0
   for n in {'pilot':[0],'check':[10,11],'live':range(100,108)}[stage]:
    for m in (['off'] if stage=='pilot' else (['off','early'] if n%2==0 else ['early','off'])):
     row=await trial(http,f,n,m)
     if any('usd' not in a for a in row['calls']):return
     spent+=sum(a['upper_usd'] for a in row['calls'])
     if spent>.025:return
     await asyncio.sleep(1.5)
if __name__=='__main__':asyncio.run(main(sys.argv[1]))
