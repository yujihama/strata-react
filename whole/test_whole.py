"""Small full-graph counterexamples. The offline transport returns scripted tool calls only."""
import json,asyncio
import pytest,httpx
from unittest.mock import patch
from . import run
from .run import Bench,L,W,create_strata_agent as create_agent
from benchmarks.live_models import LiveDirectOpenAIChatModel

def legacy_graph(**kwargs):
    """Expose the v0.4 envelope hook used by the frozen W5 instrumentation."""
    graph = create_agent(**kwargs, enable_continuous_dag=False,
                         enable_one_turn_leaf_commit=False, enable_transactions=False,
                         deduplicate_identical_mutations=False)
    pool = graph.strata_subagent_pool
    run_internal = pool._run_single_subagent_internal

    async def envelope(*args, **kwargs):
        result, _, _, _, overlay, escalated = await run_internal(*args, **kwargs)
        assert overlay is None and not escalated
        return result

    async def dispatch(*args, **kwargs):
        # The barrier consumes only the envelope and overlay. This test records
        # calls via the scripted transport, not via the new scheduler metrics.
        result = await pool._run_single_subagent(*args, **kwargs)
        return result, 0, "offline", False, None, False

    pool._run_single_subagent = envelope
    pool._run_single_subagent_internal = dispatch
    return graph

def replay(case,mode='combo'):
    counts={}
    def stub(provider,name,rec):
        return LiveDirectOpenAIChatModel(model_name=name,recorder=rec,api_key='offline-test')
    with patch.object(run,'_make_model',stub):
        b=Bench(L,mode,W)
    def scripted(role,tag,n):
        if role=='root':
            if n>1:return 'ordinary root fallback'
            tasks=[dict(task_id=k,role=k,objective='Perform your role',max_turns=3,
                     depends_on=['patcher'] if k=='verifier' else []) for k in ('explorer','analyzer','patcher','verifier')]
            if case=='unplanned':tasks.pop()
            if case=='extra_dependency':tasks[-1]['depends_on'].append('analyzer')
            return 'delegate_wave',dict(tasks=tasks,synthesis_mode='hybrid')
        if n>1:
            if role=='verifier' and tag=='private':
                if case=='stale':b.file.write_text('backoff_base = 7\nDLQ_ENABLED = True\n')
                if case=='failed':return '{"status":"failed","digest":"FAIL"}'
            return json.dumps(dict(status='ok',digest='VERIFY=PASS' if role=='verifier' else 'ok'))
        if role in ('explorer','analyzer'):
            names=['auth','billing'] if role=='explorer' else ['cache','queue']
            if case=='missing' and role=='explorer':names.pop()
            nodes=[dict(node_id=k,op='read_subsystem_artifact',args=dict(rel_path=k+'_svc/incident.log')) for k in names]
        if role=='patcher':
            nodes=[dict(node_id='patch',op='patch_queue_retry',args={'backoff_base':2,'dlq_enabled':True})]
            if case=='duplicate':nodes.append(dict(nodes[0],node_id='again',depends_on=['patch']))
        if role=='verifier':
            nodes=[dict(node_id='check',op='verify_incident_fix',args={})]
            if case=='unauthorized' and tag=='private':nodes=[dict(node_id='bad',op='patch_queue_retry',args={})]
        return 'execute_eag',dict(nodes=nodes)
    async def respond(client,request,*args,**kwargs):
        role,tag=run.role.get(),run.scope.get()
        key=role,tag
        counts[key]=n=counts.get(key,0)+1
        result=scripted(role,tag,n)
        msg=dict(role='assistant',content=None)
        if isinstance(result,tuple):
            name,arg=result
            msg['tool_calls']=[dict(id=f'test_{len(counts)}_{n}',type='function',function=dict(name=name,arguments=json.dumps(arg)))]
        else:msg['content']=result
        return httpx.Response(200,request=request,json=dict(id='test',model=L,usage=dict(prompt_tokens=5,total_tokens=10,completion_tokens=5,
            prompt_tokens_details=dict(cached_tokens=0,cache_write_tokens=0)),choices=[dict(index=0,message=msg,finish_reason='stop')]))
    fixture=b.fixture
    def varied(tag):
        s=fixture(tag)
        if case=='different':
            for svc,old,new in [('auth','412','731'),('billing','845','901'),('cache','63','87')]:
                f=s.root_dir/(svc+'_svc')/'incident.log'
                f.write_text(f.read_text().replace(old,new))
        return s
    b.fixture=varied
    with patch.object(httpx.AsyncClient,'send',respond), patch.object(run,'create_strata_agent',legacy_graph):
        result=b.run()
    assert not result['error'],result['reasons']
    return result

@pytest.mark.parametrize('case',['ok','different','missing','stale','failed','unauthorized','duplicate','extra_dependency','unplanned'])
def test_closed_loop(case):
    r=replay(case)
    s=r['special']
    if case in ('stale','failed','unauthorized'):
        assert s.get('rejected') and 'adopt' not in s
        assert any(e['role']=='verifier' and e['scope']=='main' for e in r['tasks'])
    elif case in ('extra_dependency','unplanned'):
        assert 'verify_launch' not in s
    else:assert 'adopt' in s
    if case in ('missing','stale','unplanned'):
        assert 'bound' not in s and r['final']=='ordinary root fallback'
    elif case=='different':
        assert not r['strict'] # frozen fixture has the old labels
        assert all(x in r['final'] for x in ('731','901ms','87%')) and '412' not in r['final']
    else:assert r['strict']
    if case=='duplicate':
        assert sum(e['op']=='duplicate_request' for e in r['events'])==1
        assert sum(e['op']=='patch_queue_retry' for e in r['events'])==1

def test_comparator_does_not_speculate():
    r=replay('ok','ready')
    assert 'verify_launch' not in r['special'] and 'bound' in r['special'] and r['strict']
    assert all(x['scope']=='main' for x in r['tasks'])
