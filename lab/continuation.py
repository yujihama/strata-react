"""Real continuation experiment. Uses the same request/usage instrumentation as delegation."""
import sys, asyncio, json, time, random
from pathlib import Path
import httpx
from .live import T,L,cost,DEFAULT_OPENAI_ENV_PATH,load_api_key_in_memory
from .core import template,bind,HandleStore
clock=time.perf_counter
async def trial(http,f,n,mode):
    logs=random.Random(n).sample(range(5,90),6)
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

    async def read():
        return await call(L,f'From this sensor list return only the smallest number as digits. List {logs}')
    async def draft(x):
        return await call(T,f'Prepare a JSON array for a calculator. Increase sensor {x} by 7 and test whether the result is >=52. Output the instruction, not its result. Format ["add",operand,7,"ge",52]. Use the sensor integer as a number or the literal string "$future" for pending sensor $future. No markdown.')
    def valid(s,x):
        try:
            a=json.loads(s)
            return json.dumps(a)==json.dumps(['add',x,7,'ge',52])
        except (TypeError,ValueError):return False
    obs=asyncio.create_task(read())
    guess=42 if mode=='guess' else '$future'
    pre=asyncio.create_task(draft(guess)) if mode in ('guess','future') else None
    val=await obs
    wait=ms()
    answer=None
    used=False
    if val==str(min(logs)):
        x=int(val)
        if pre and (guess=='$future' or guess==x):used=valid(await pre,guess)
        if used or mode=='fixed' or valid(await draft(x),x):
            expr=template('add',guess if used else x)
            answer=bind(expr,x)
            HandleStore().put(answer)
    wall=ms()
    if pre:await pre
    expected=min(logs)+7
    row=dict(n=n,mode=mode,wall=wall,drain=ms(),wait=wall-wait,ok=answer==(expected,expected>=52),
             accepted=used,unused=int(bool(pre) and not used),calls=calls,answer=answer,target=expected)
    print(json.dumps(row),file=f,flush=True)
    print(n,mode,row['ok'],used,wall,sum(a.get('usd',0) for a in calls),flush=True)
    return row
async def main(stage):
    key=load_api_key_in_memory('OPENAI_API_KEY',DEFAULT_OPENAI_ENV_PATH)
    with Path('results/'+stage+'.jsonl').open('x') as f:
        async with httpx.AsyncClient(headers={'Authorization':'Bearer '+key},timeout=40,trust_env=False) as http:
            spent=0
            for n in ([41] if stage=='fpilot' else range(300,308)):
                order=['off','guess','fixed','future']
                for mode in order[n%4:]+order[:n%4]:
                    r=await trial(http,f,n,mode)
                    if any('usd' not in a for a in r['calls']):return
                    spent+=sum(a['upper_usd'] for a in r['calls'])
                    if spent>.025:return
                    await asyncio.sleep(1.5)
if __name__=='__main__':asyncio.run(main(sys.argv[1]))
