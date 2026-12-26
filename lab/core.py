"""Single event loop, private per-attempt EAG stores. No dynamic imports or eval in the operation language."""
import asyncio, hashlib, json, time, tempfile
from dataclasses import dataclass, field
from pathlib import Path
from strata_react.handles import HandleStore
from strata_react.eag import EAGExecutor
from strata_react.types import EAGNode,EAGPlan

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Request:
    op:str
    args:tuple
    version:str
    deps:tuple=()
    scope:str='read'
    @property
    def key(self):
        return digest(vars(self))

OPS={'lookup','delegate','compute','route','verify','compose'}
@dataclass
class Gate:
    store:HandleStore=field(default_factory=HandleStore)
    history:list=field(default_factory=list)
    cache:dict=field(default_factory=dict)
    allowed:set=field(default_factory=lambda:OPS.copy())
    version:str='v1'
    def check(self,q):
        if q.scope!='read' or q.op not in OPS or q.op not in self.allowed:raise PermissionError(q.op)
        if q.version!=self.version or q.deps!=tuple(self.history):raise ValueError('stale')
    def publish(self,q,slot,expected,result):
        # No await between compare and append. Version and dependency chain are checked again.
        self.check(q)
        if q.key!=expected.key or slot!=len(self.history) or result.key!=q.key:raise ValueError('conflict')
        if digest(result.value)!=result.seal:raise ValueError('mutated')
        hd=self.store.put(result.value)
        self.cache[q.key]=hd.handle_id
        self.history.append(digest([q.key,hd.sha256]))
        return self.store.get_raw(hd.handle_id)

@dataclass(frozen=True)
class Result:
    key:str
    value:object
    seal:str

def template(kind,x='$future'):
    # Only total, typed expressions. Bind an integer observation before evaluating refs.
    return (('net',kind,x,7),('route','ge','$ref.net',52),('report','pair','$ref.net','$ref.route'))

def bind(program,observation):
    if type(observation)!=int:raise ValueError('invalid observation')
    vals={}
    def ref(x):
        if x=='$future':return observation
        if type(x)==int:return x
        if isinstance(x,str) and x.startswith('$ref.'):return vals[x[5:]]
        raise ValueError('unknown ref')
    for label,op,a,b in program:
        if label in vals:raise ValueError('duplicate')
        a,b=ref(a),ref(b)
        vals[label]={'add':lambda:a+b,'sub':lambda:a-b,'ge':lambda:a>=b,'pair':lambda:(a,b)}[op]()
    return vals['report']

async def dag(key,rows,pause):
    # Both nodes and all intermediate results are local to one prediction.
    async def lookup(k):
        await pause()
        return list(dict(rows)[k])
    async def reduce_max(values):return max(values)
    plan=EAGPlan([EAGNode('fetch','lookup',{'k':key}),EAGNode('peak','maximum',{'values':'$fetch.raw'})])
    private=HandleStore()
    out=await EAGExecutor({'lookup':lookup,'maximum':reduce_max},private).execute(plan)
    if out.tripped_guard or 'peak' not in out.completed_nodes:raise ValueError('bad DAG')
    return private.get_raw(out.completed_nodes['peak'].handle_id)

async def work(q,pause):
    op,args=q.op,q.args
    if op in ('lookup','delegate'):
        value=await dag(*args,pause)
    elif op=='verify':
        content,suite=args
        with tempfile.TemporaryDirectory(dir='results') as td:
            p=Path(td)/'candidate.json'
            p.write_bytes(content.encode())
            await pause()
            v=json.loads(p.read_text())
            value=(v=={'retry':suite,'dlq':True} and type(v['retry'])==int and v['dlq'] is True,digest([content,suite]))
    else:
        await pause()
        if op=='compute':value=template(*args)
        elif op=='route':value=('release','investigate')[int(args[0])]
        elif op=='compose':value=('metric=',args[0],' status=',args[1])
        else:raise PermissionError(op)
    return Result(q.key,value,digest(value))

class Race:
    def __init__(self,gate):
        self.gate=gate
        self.slot=len(gate.history)
        self.tasks={}
        self.events=[]
        self.zero=time.perf_counter()
    def ms(self):return round(1000*(time.perf_counter()-self.zero),4)
    def start(self,q,pause):
        self.gate.check(q)
        if q.key not in self.tasks:
            e={'op':q.op,'key':q.key,'start':self.ms()}
            self.events.append(e)
            async def run():
                try:return await work(q,pause)
                except asyncio.CancelledError:
                    e['cancelled']=True
                    raise
                except Exception as err:
                    e['error']=type(err).__name__
                    raise
                finally:e['end']=self.ms()
            self.tasks[q.key]=asyncio.create_task(run())
    async def drain(self,keep=None):
        losers=[t for k,t in self.tasks.items() if k!=keep]
        for t in losers:
            if not t.done():t.cancel()
        if losers:await asyncio.gather(*losers,return_exceptions=True)
    async def resolve(self,q,pause):
        try:
            self.gate.check(q)
            await self.drain(q.key)
            t=self.tasks.get(q.key)
            hit=False
            if t:
                try:
                    result=await t
                    hit=True
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():raise
                except (OSError,ValueError,KeyError):pass
            if not hit:result=await work(q,pause)
            return self.gate.publish(q,self.slot,q,result),hit
        finally:await self.drain()
