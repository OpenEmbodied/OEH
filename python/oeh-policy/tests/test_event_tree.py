"""Event history is evidence-bound, durable and separate from executable subgoals."""
import copy
import json

import pytest
from jsonschema import validate

from oeh_policy.task_tree import EventTree, SCHEMA, LEGACY_SCHEMA
from oeh_policy.task_tree_runtime import update_schema, query_schema
from test_task_tree import tree, update, split, goal, prepare, replan, complete


def event(summary='A demonstrator moved the block'):
    return {'operation':'record_event','node_id':'current','summary':summary,'evidence_refs':['image-demo']}


def record(t, *ops, uid='observation', timestamp=1.):
    value={'update_id':uid,'expected_revision':t.revision,'operations':list(ops or [event()])}
    validate(value,update_schema())
    source={'call_id':'main-observer','observation_id':'image-demo','request_id':'r',
            'native_step':0,'sim_time_s':timestamp,'evidence_time':timestamp,'available_evidence_refs':['image-demo'],
            'evidence_owner':t.current_id}
    return t.update(value,source=source),value,source


def test_scene_event_needs_no_action_and_never_enters_task_queues(tmp_path):
    t=tree(tmp_path,max_depth=1)
    update(t,split(goal('observe',True),goal('reproduce',True),goal('home',True)))
    queues=copy.deepcopy(t.state['queues']);current=t.current_id
    result,value,source=record(t)
    assert result['status']=='stored' and t.current_id==current and t.state['queues']==queues
    assert not t.state['attempts'] and t.state['last_departure_time'] is None
    eid=t.state['event_queue'][0];node=t.state['nodes'][eid]
    assert node['kind']=='event' and node['is_leaf'] and node['children']==[]
    assert node['depth']==2 and node['event_type']=='scene_observation'
    assert node['evidence']=={'kind':'primary_llm_observation_claim','verified':False,
        'provided_at':1.,'observation_id':'image-demo','evidence_refs':['image-demo']}
    assert node['source']==source
    assert all(eid not in q['node_ids'] for q in t.state['queues'])
    assert t.update(value,source=source)==result and t.state['event_queue']==[eid]
    with pytest.raises(ValueError,match='binding'):
        t.check_binding({'node_id':eid,'revision':t.revision})
    for operation in ('prepare','complete','decompose'):
        op={'prepare':prepare(),'complete':complete(),'decompose':split(goal('invalid'))}[operation]
        op['node_id']=eid
        with pytest.raises(ValueError,match='current queue head'):
            update(t,op)
    assert t.context()['EventQueue']==[t.model_node(eid)]
    assert 'EventQueue' not in t.context(include_partial=False)
    query={'kind':'task_tree_query','operation':'event_queue','node_id':None}
    validate(query,query_schema())
    assert t.query('event_queue')['EventQueue']==[t.model_node(eid)]


def test_uncited_event_accepts_time_and_summary_without_claiming_verified_success(tmp_path):
    t=tree(tmp_path)
    op={**event('history recalled by primary LLM'), 'evidence_refs':[], 'time_s':0.5}
    record(t, op, timestamp=1.)
    node=t.state['nodes'][t.state['event_queue'][0]]
    assert node['start_time_s']==node['end_time_s']==0.5
    assert node['evidence']['evidence_refs']==[] and node['evidence']['verified'] is False
    assert t.current_id=='task-0' and t.state['nodes']['task-0']['status']=='in_progress'
    assert t.state['last_departure_time'] is None
    with pytest.raises(ValueError,match='future'):
        record(t, {**op,'time_s':2.},uid='future',timestamp=1.)


def test_completion_can_use_a_time_without_an_evidence_attachment(tmp_path):
    t=tree(tmp_path)
    op={**complete(),'evidence_refs':[], 'time_s':0.5}
    value={'update_id':'time-only','expected_revision':0,'operations':[prepare(),op]}
    validate(value,update_schema())
    t.update(value,source={'sim_time_s':1.,'evidence_owner':'previous-leaf'})
    assert t.current_id is None
    root=t.state['nodes']['task-0']
    assert root['departure']['evidence_provided_at']==0.5 and root['end_time_s']==1.
    assert root['completion']['verified'] is False


def test_replan_and_cancel_preserve_observation_history_and_append_failure_events(tmp_path):
    t=tree(tmp_path)
    update(t,split(goal('observe',True),goal('reproduce',True),goal('home',True)))
    record(t)
    eid=t.state['event_queue'][0];original=copy.deepcopy(t.state['nodes'][eid])
    update(t,replan())  # Cancel the active plan without reporting completion.
    assert t.current_id=='task-0' and t.state['nodes'][eid]==original
    assert len(t.state['event_queue'])==2
    failure=t.state['nodes'][t.state['event_queue'][1]]
    assert failure['kind']=='event' and failure['event_type']=='failed_replan'
    assert failure['is_leaf'] and failure['children']==[]
    assert failure['evidence']['provided_at']==t.state['last_departure_time']
    assert t.context(full=True)['EventQueue']==t.model_event_queue()
    restored=tree(tmp_path)
    assert restored.state==t.state
    bad=copy.deepcopy(t.state);bad['nodes'][eid]['summary']='rewrite'
    with pytest.raises(ValueError,match='immutable'):t._commit(bad)
    bad=copy.deepcopy(t.state);bad['event_queue'].reverse()
    with pytest.raises(ValueError,match='reordered'):t._commit(bad)


@pytest.mark.parametrize('failure',['missing_ref','future_time','old_owner','fabricated_time','mutate_event'])
def test_invalid_event_batches_are_atomic(tmp_path,failure):
    t=tree(tmp_path);before=t.path.read_bytes()
    value={'update_id':'bad','expected_revision':0,'operations':[prepare(),event()]}
    source={'evidence_time':1.,'available_evidence_refs':['image-demo'],'evidence_owner':t.current_id}
    if failure=='missing_ref':value['operations'][-1]['evidence_refs']=['invented']
    elif failure=='future_time':source['evidence_time']=float('inf')
    elif failure=='old_owner':source['evidence_owner']='old-task'
    elif failure=='fabricated_time':value['operations'][-1]['provided_at']=999
    else:value['operations'].append({'operation':'remove_event','node_id':'current'})
    with pytest.raises(ValueError):t.update(value,source=source)
    assert t.path.read_bytes()==before


def test_demonstration_history_is_not_current_reproduction_evidence(tmp_path):
    t=tree(tmp_path)
    update(t,split(goal('observe',True),goal('reproduce',True),goal('home',True)))
    record(t)
    update(t,complete())  # Only the observe subgoal has been reported achieved.
    assert t.state['nodes'][t.current_id]['subgoal']=='reproduce'
    assert t.state['nodes'][t.current_id]['status']=='in_progress'
    before=t.path.read_bytes()
    for ref in ('image-demo',t.state['event_queue'][0]):
        value={'update_id':'old-proof','expected_revision':t.revision,
               'operations':[{**complete(),'evidence_refs':[ref]}]}
        with pytest.raises(ValueError,match='supplied'):
            t.update(value,source={'evidence_time':20.,'evidence_owner':t.current_id,
                                  'available_evidence_refs':['current-execution-image']})
        assert t.path.read_bytes()==before


def test_v3_checkpoint_migration_retains_provenance_and_defers_disk_write(tmp_path):
    t=tree(tmp_path);update(t,split(goal('old plan',True)));update(t,replan())
    legacy=copy.deepcopy(t.state);legacy['schema']=LEGACY_SCHEMA;legacy.pop('event_queue')
    legacy.pop('current_leaf_entry')  # added after v6 (b58bc2696); no v3 checkpoint has it
    for node in legacy['nodes'].values():
        if node['kind']=='subgoal':node['kind']='task'
        else:
            node['kind']='replan';node.pop('event_type');node.pop('is_leaf')
    t.path.write_text(json.dumps(legacy),encoding='utf-8');before=t.path.read_bytes()
    restored=tree(tmp_path)
    assert isinstance(restored,EventTree) and restored.state['schema']==SCHEMA
    assert restored.path.read_bytes()==before
    assert restored.state['migration']['source_schema']==LEGACY_SCHEMA
    assert restored.state['updates']==legacy['updates'] and restored.state['queues']==legacy['queues']
    for eid in restored.state['event_queue']:
        for field in ('history','reason','removed_queue'):
            assert restored.state['nodes'][eid][field]==legacy['nodes'][eid][field]
    assert restored.state['nodes'][eid]['source']['sim_time_s'] is None
    assert restored.state['nodes'][eid]['evidence']['kind']==legacy['nodes'][eid]['evidence']['kind']
    # Legacy unknown lifetime cannot authenticate a new evidence timestamp.
    with pytest.raises(ValueError, match='closed'):
        record(restored,timestamp=3.)
    update(restored,prepare())
    assert json.loads(restored.path.read_text())['schema']==SCHEMA


@pytest.mark.asyncio
async def test_runtime_records_external_event_with_null_action_and_delivers_queue(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from oeh_policy.teacher import runtime_tool
    from test_task_tree_runtime import setup_brain, envelope, mutation, packet
    from oeh_policy.task_tree_runtime import query
    from oeh_policy.context.memory_routes import task_update as apply_update
    from oeh_policy.context_controller import BaseContextController
    brain=setup_brain(tmp_path)
    observation=packet()
    payload=envelope(execute=False,ops=mutation([{**event(),'evidence_refs':['image-1']}]))
    validate(payload,runtime_tool(brain.runtime)['parameters'])
    apply_update(brain,payload,observation,'call-observe')
    brain._propose.assert_not_awaited()
    t=brain.runtime.task_tree
    assert not t.state['attempts'] and t.current_id=='task-0'
    assert query(brain.runtime,{'kind':'task_tree_query','operation':'event_queue','node_id':None})['EventQueue']==t.model_event_queue()
    delivered=[]
    brain.conversation=SimpleNamespace(add_packet=lambda text,images:delivered.append(json.loads(text)))
    brain.working_set={}
    brain.runtime.stmem=None
    controller=BaseContextController(brain.runtime)
    await controller.prepare_turn(brain,observation)
    assert delivered[-1]['semantic_context']['EventQueue']==t.model_event_queue()
    assert 'state_context' in delivered[-1] and 'task_progress' not in delivered[-1]['semantic_context']
    controller.on_delivery({})
    delivered.clear();await controller.prepare_turn(brain,observation)
    assert 'EventQueue' not in delivered[-1]['semantic_context']
    controller.requires_recovery=True
    await controller.prepare_turn(brain,observation)
    assert delivered[-1]['semantic_context']['EventQueue']==t.model_event_queue()
    from oeh_policy.semmem_lifecycle import close_episode
    brain.runtime.gate=SimpleNamespace(step=0)
    before=t.path.read_bytes()
    result=close_episode(brain.runtime,'cancelled')
    assert not result['completion_evidence_added']
    saved=json.loads(before)
    assert t.state['event_queue']==saved['event_queue']
    assert all(t.state['nodes'][eid]==saved['nodes'][eid] for eid in saved['event_queue'])
    assert t.state['episode_closed'] and t.state['nodes']['task-0']['end_time_s'] is None


@pytest.mark.asyncio
async def test_teacher_null_action_event_round_precedes_any_robot_proposal(tmp_path):
    from test_task_tree_runtime import setup_brain,envelope,mutation,packet
    from oeh_policy.teacher import runtime_tool
    brain=setup_brain(tmp_path)
    first=envelope(execute=False,ops=mutation([{**event(),'evidence_refs':['image-1']}]))
    second=envelope(ops=mutation([prepare()],revision=1,uid='prepare-execution'),
                    binding={'node_id':'task-0','revision':2})
    for payload in (first,second):validate(payload,runtime_tool(brain.runtime)['parameters'])
    async def answer(*args):
        if not brain.runtime.task_tree.state['event_queue']:
            return {'call_id':'observe','arguments':json.dumps(first)}
        brain._propose.assert_not_awaited()
        assert not brain.runtime.task_tree.state['attempts']
        return {'call_id':'execute','arguments':json.dumps(second)}
    brain._call=answer
    await brain._decide(None,packet(),[])
    assert brain._propose.await_count==1 and len(brain.runtime.task_tree.state['event_queue'])==1
    assert len(brain.runtime.task_tree.state['attempts'])==1
    assert brain.invalid==0


@pytest.mark.parametrize('corruption',['duplicate','reorder','missing'])
def test_checkpoint_requires_one_complete_ordered_event_queue(tmp_path,corruption):
    t=tree(tmp_path);record(t);record(t,event('A second change'),uid='second')
    bad=copy.deepcopy(t.state)
    if corruption=='duplicate':bad['event_queue'].append(bad['event_queue'][0])
    elif corruption=='reorder':bad['event_queue'].reverse()
    else:bad['event_queue'].pop()
    t.path.write_text(json.dumps(bad),encoding='utf-8')
    with pytest.raises(ValueError,match='EventQueue'):tree(tmp_path)
