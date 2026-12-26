import pytest,asyncio
from dataclasses import replace
from .core import Gate,Request,Result,Race,bind,template,digest
from .bench import trial
from .data import generate,Policy,history

async def instant():await asyncio.sleep(0)
def read():return Request('lookup',('a',(('a',(11,7)),('b',(22,6)))),'v1')
def empty(g):assert not g.history and not g.cache and not g.store.all_ids()
@pytest.mark.parametrize('op',['send','pay','write','delete','shell','http','unknown'])
async def test_forbidden(op):
    g=Gate()
    with pytest.raises(PermissionError):Race(g).start(replace(read(),op=op),instant)
    empty(g)

async def test_late_revocation():
    g=Gate()
    async def revoke():
        g.allowed.clear()
    r=Race(g)
    r.start(read(),revoke)
    with pytest.raises(PermissionError):await r.resolve(read(),instant)
    empty(g)

async def test_isolated_dag_and_wrong_path():
    g=Gate()
    r=Race(g)
    r.start(read(),instant)
    await asyncio.gather(*r.tasks.values())
    empty(g)
    q=replace(read(),args=('b',read().args[1]))
    assert await r.resolve(q,instant)==(22,False)
    assert len(g.store.all_ids())==1 and len(g.history)==1 and read().key not in g.cache
    assert g.store.get_raw(g.store.all_ids()[0])==22

async def test_version_and_dependencies():
    g=Gate()
    r=Race(g)
    r.start(read(),instant)
    g.version='v2'
    q=replace(read(),version='v2')
    assert await r.resolve(q,instant)==(11,False)
    with pytest.raises(ValueError):Race(g).start(q,instant)
    r=Race(g)
    q=replace(q,deps=tuple(g.history))
    r.start(q,instant)
    g.history.append('dependency changed')
    with pytest.raises(ValueError):await r.resolve(q,instant)
    assert len(g.cache)==1

async def test_duplicate_conflict_and_mutation():
    g=Gate()
    r=Race(g)
    r.start(read(),instant)
    r.start(read(),instant)
    assert len(r.tasks)==1
    other=Race(g)
    other.start(read(),instant)
    assert await r.resolve(read(),instant)==(11,True)
    with pytest.raises(ValueError):await other.resolve(read(),instant)
    assert len(g.history)==len(g.cache)==1
    with pytest.raises(ValueError):Gate().publish(read(),0,read(),Result(read().key,12,digest(11)))

@pytest.mark.parametrize('cause',['cancel','exception'])
async def test_recover(cause):
    g=Gate()
    r=Race(g)
    async def fail():raise OSError()
    r.start(read(),fail)
    if cause=='cancel':next(iter(r.tasks.values())).cancel()
    assert await r.resolve(read(),instant)==(11,False)
    assert len(g.history)==1

async def test_parent_cancel():
    g=Gate()
    r=Race(g)
    signal=asyncio.Event()
    r.start(read(),signal.wait)
    task=asyncio.create_task(r.resolve(read(),instant))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert all(t.done() for t in r.tasks.values())
    empty(g)

async def test_stale_verification_suite():
    g=Gate()
    r=Race(g)
    q=Request('verify',('{"retry":2,"dlq":true}',2),'v1')
    r.start(q,instant)
    await asyncio.gather(*r.tasks.values())
    empty(g)
    val,hit=await r.resolve(replace(q,args=(q.args[0],3)),instant)
    assert not hit and not val[0]

async def test_no_false_pass():
    u,v=generate(42,0)
    v.update(fail=True,metric=513)
    x=await trial('synth','pass',u,v,{})
    assert x['actual']=='metric=513 status=FAIL' and x['miss']

def test_expression():
    assert bind(template('sub'),59)==(52,True)
    assert bind(template('add'),44)==(51,False)
    with pytest.raises(KeyError):bind((('report','pair','$ref.missing',1),),5)
    with pytest.raises(ValueError):bind(template('add'),True)
    with pytest.raises(KeyError):bind((('report','exec',1,1),),2)
def test_replay():
    u,v=generate(50,1,True)
    p=Policy(history())
    assert p.predict(u,'literal') is None
    a=p.predict(u,'rule')
    u['keys'].reverse()
    assert p.predict(u,'rule')==a
