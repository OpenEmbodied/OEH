"""Simulation-second history: interval boundaries, observations, lifetime and migration."""
import copy
import json
from types import SimpleNamespace

import pytest
from jsonschema import validate

from oeh_policy.task_tree import EventTree, LEGACY_EVENT_SCHEMA, SCHEMA
from oeh_policy.task_tree_runtime import history_query_schema, query, source, ensure_tree
from oeh_policy.teacher import runtime_tool
from oeh_policy.semmem_lifecycle import close_episode
from test_task_tree import goal, split, prepare, complete, replan
from test_event_tree import event


def new(tmp_path, **kwargs):
    return EventTree(tmp_path,episode_id='episode',instruction='imitate',start_time_s=0,**kwargs)


def apply(t, at, *ops, observed=None):
    value={'update_id':f'u{t.revision}','expected_revision':t.revision,'operations':list(ops)}
    return t.update(value,source={'sim_time_s':at,'observation_time_s':at if observed is None else observed,
        'evidence_time':float(at),'evidence_owner':t.current_id,'available_evidence_refs':['image-demo','image-1'],
        'observation_id':'image-demo'})


def history(t,tl,tr,offset=0,limit=32):
    return t.query('leaf_history',tl=tl,tr=tr,offset=offset,limit=limit)


def test_closed_boundaries_overlap_active_and_nested_nonleaf_exclusion(tmp_path):
    t=new(tmp_path)
    apply(t,2,split(goal('observe',True),goal('reproduce',True),goal('home',True)))
    observed=t.current_id
    apply(t,4,event())
    event_id=t.state['event_queue'][0]
    apply(t,5,complete())
    reproduction=t.current_id
    assert (t.state['nodes'][observed]['start_time_s'],t.state['nodes'][observed]['end_time_s'])==(2,5)
    assert t.state['nodes'][reproduction]['start_time_s']==5 and t.state['nodes'][reproduction]['end_time_s'] is None
    assert t.state['nodes']['task-3']['start_time_s'] is None  # planned home has not begun
    assert [n['node_id'] for n in history(t,4,4)['nodes']]==[observed,event_id]
    assert {n['node_id'] for n in history(t,5,5)['nodes']}=={observed,reproduction}
    assert [n['node_id'] for n in history(t,6,100)['nodes']]==[reproduction]
    assert 'task-0' not in {n['node_id'] for n in history(t,0,100)['nodes']}
    assert history(t,0,100)['unknown_time_count']==1
    assert not t.state['attempts']  # observations/plan updates fabricate no actions
    assert all({'start_time_s','end_time_s','interval_state'}<=set(n) for row in t.context(full=True)['TaskTree'] for n in row)


def test_equal_step_creation_order_pagination_and_old_observation_step(tmp_path):
    t=new(tmp_path);apply(t,1,prepare())
    apply(t,5,event('later observation'))
    apply(t,6,event('earlier captured observation'),observed=3)
    apply(t,6,event('same-step A'),event('same-step B'))
    before=t.path.read_bytes()
    result=history(t,0,10)
    events=[n for n in result['nodes'] if n['kind']=='event']
    assert [n['start_time_s'] for n in events]==[3,5,6,6]
    assert [n['summary'] for n in events[-2:]]==['same-step A','same-step B']
    pages=[];offset=0
    while True:
        page=history(t,0,10,offset,2);pages.extend(page['nodes'])
        if page['next_offset'] is None:break
        offset=page['next_offset']
    assert pages==result['nodes'] and t.path.read_bytes()==before
    assert not t.state['attempts']


@pytest.mark.parametrize('tl,tr,offset,limit',[
    (-1,2,0,32),(3,2,0,32),(True,2,0,32),(0,float('inf'),0,32),
    (0,float('nan'),0,32),(None,2,0,32),(0,2,-1,32),(0,2,0,33),(0,2,0,0)])
def test_invalid_ranges_and_pages_are_read_only(tmp_path,tl,tr,offset,limit):
    t=new(tmp_path);before=t.path.read_bytes()
    with pytest.raises(ValueError):history(t,tl,tr,offset,limit)
    assert t.path.read_bytes()==before


def test_replan_retires_intervals_preserves_events_and_cancel_closes_without_success(tmp_path):
    t=new(tmp_path)
    apply(t,2,split(goal('observe',True),goal('reproduce',True)))
    active=t.current_id;pending='task-2'
    apply(t,3,event());eid=t.state['event_queue'][0];immutable=copy.deepcopy(t.state['nodes'][eid])
    apply(t,7,replan(children=[goal('replacement',True)]))
    assert t.state['nodes'][active]['end_time_s']==7
    assert t.state['nodes'][pending]['start_time_s'] is None and t.state['nodes'][pending]['end_time_s']==7
    failure=t.state['nodes'][t.state['event_queue'][-1]]
    assert failure['start_time_s']==failure['end_time_s']==7
    active=t.current_id
    rt=SimpleNamespace(cfg={'semmem':{'policy':'hierarchical-policy'}},output=tmp_path,episode_id='episode',
                       task_tree=t,memory_clock=SimpleNamespace(now=9,last=True),gate=SimpleNamespace(step=99),emit=lambda *a:None)
    record=close_episode(rt,'cancelled')
    assert record['closed_time_s']==9 and 'closed_at' not in record and not record['completion_evidence_added']
    assert t.state['nodes'][active]['start_time_s']==7 and t.state['nodes'][active]['end_time_s']==9
    assert t.state['nodes'][active]['status']=='in_progress'  # no invented success
    assert t.state['nodes'][eid]==immutable
    assert all(n['interval_state']=='closed' for n in t.state['nodes'].values())
    assert history(t,10,10)['nodes']==[]
    before=t.path.read_bytes();assert close_episode(rt,'retry')==record and t.path.read_bytes()==before
    with pytest.raises(ValueError,match='closed'):apply(t,10,prepare())
    restored=new(tmp_path)
    assert restored.state==t.state and restored.state['episode_closed']
    with pytest.raises(ValueError,match='episode_id'):
        EventTree(tmp_path,episode_id='different',instruction='imitate')


def test_unverified_legacy_seconds_stay_unknown_and_roundtrip_preserves_evidence(tmp_path):
    t=new(tmp_path);apply(t,2,split(goal('observe',True)));apply(t,4,event());apply(t,5,complete())
    legacy=copy.deepcopy(t.state);legacy['schema']=LEGACY_EVENT_SCHEMA
    for key in ('time_domain','last_time_s','episode_closed'):legacy.pop(key)
    for node in legacy['nodes'].values():
        for key in ('start_time_s','end_time_s','interval_state'):node.pop(key)
        # Only simulation seconds survive in this fixture; not enough to infer steps.
        node.get('source',{}).pop('native_step',None);node.get('source',{}).pop('observation_step',None)
        for name in ('departure','completion'):
            node.get(name,{}).get('source',{}).pop('native_step',None)
    t.path.write_text(json.dumps(legacy));before=t.path.read_bytes()
    restored=new(tmp_path)
    assert restored.path.read_bytes()==before and restored.state['schema']==SCHEMA
    assert all(n['start_time_s'] is None and n['end_time_s'] is None for n in restored.state['nodes'].values())
    assert history(restored,0,999)['nodes']==[] and history(restored,0,999)['unknown_time_count']>0
    eid=restored.state['event_queue'][0]
    assert restored.state['nodes'][eid]['evidence']['evidence_refs']==legacy['nodes'][eid]['evidence']['evidence_refs']
    assert restored.state['nodes'][eid]['evidence']['provided_at'] is None
    restored.close_intervals(20)
    assert new(tmp_path).state==restored.state


def test_legacy_native_steps_without_proof_stay_unknown(tmp_path):
    t=new(tmp_path);apply(t,2,split(goal('observe',True)));apply(t,4,event());apply(t,5,complete())
    legacy=copy.deepcopy(t.state);legacy['schema']=LEGACY_EVENT_SCHEMA
    for node in legacy['nodes'].values():
        for key in ('start_time_s','end_time_s','interval_state'):node.pop(key)
    t.path.write_text(json.dumps(legacy));restored=new(tmp_path)
    assert restored.state['nodes']['task-1']['start_time_s'] is None
    assert restored.state['nodes']['task-1']['end_time_s'] is None
    eid=restored.state['event_queue'][0]
    assert restored.state['nodes'][eid]['start_time_s'] is None and restored.state['nodes'][eid]['end_time_s'] is None


def test_public_memory_facade_schema_and_first_prompt_expose_seconds_query(tmp_path):
    from test_task_tree_runtime import make_runtime,packet
    from oeh_policy.teacher import runtime_prompt
    rt=make_runtime(tmp_path)
    p={**packet(),'sim_time_s':.048,'scene_frame':{'sim_time':.044}}
    t=ensure_tree(rt,p)
    assert t.state['nodes']['task-0']['start_time_s']==.048
    src=source(p,'c',rt)
    assert src['sim_time_s']==.048 and src['observation_time_s']==.044
    value={'kind':'task_tree_query','operation':'leaf_history','node_id':None,'tl':.044,'tr':.048,'offset':0,'limit':32}
    validate(value,history_query_schema())
    branches=runtime_tool(rt)['parameters']['properties']['memory_query']['items']['properties']['query']['anyOf']
    validate(value,{'anyOf':branches})
    result=query(rt,value)
    assert result==history(t,.044,.048) and result['time_domain']=='episode_simulation_seconds'
    assert 'start_time_s' in runtime_prompt(rt) and 'leaf_history' in runtime_prompt(rt)
    with pytest.raises(ValueError):query(rt,{**value,'unexpected_clock':'UTC'})


def test_future_observation_and_backwards_update_are_rejected_atomically(tmp_path):
    t=new(tmp_path);apply(t,5,prepare());before=t.path.read_bytes()
    with pytest.raises(ValueError,match='future'):apply(t,6,event(),observed=7)
    with pytest.raises(ValueError,match='backwards'):apply(t,4,prepare())
    assert t.path.read_bytes()==before


def test_missing_close_time_is_unknown_not_a_wall_clock_guess(tmp_path):
    t=new(tmp_path);apply(t,2,prepare());t.close_intervals()
    root=t.state['nodes']['task-0']
    assert root['start_time_s']==0 and root['end_time_s'] is None and root['interval_state']=='closed'
    assert history(t,0,100)['nodes']==[] and history(t,0,100)['unknown_time_count']==1


def test_legacy_closeout_keeps_unknown_time_and_preserves_original_file(tmp_path):
    t=new(tmp_path)
    directory=tmp_path/'semmem';directory.mkdir()
    path=directory/'episode-closeout.json'
    path.write_text(json.dumps({'schema':'oeh.semmem.episode-closeout.v1','episode_id':'episode',
                               'closed_at':1234567890.,'native_step':8}))
    before=path.read_bytes()
    rt=SimpleNamespace(cfg={'semmem':{'policy':'hierarchical-policy'}},output=tmp_path,episode_id='episode',
                       task_tree=t,gate=SimpleNamespace(step=99),emit=lambda *a:None)
    close_episode(rt,'retry')
    assert t.state['nodes']['task-0']['end_time_s'] is None and path.read_bytes()==before


@pytest.mark.parametrize('schema', ['oeh.semmem.episode-closeout.v1',
                                    'oeh.semmem.episode-closeout.v2',
                                    'oeh.semmem.episode-closeout.future'])
def test_unverified_closeout_timestamp_never_mutates_tree_time(tmp_path, schema):
    t = new(tmp_path)
    apply(t, 2, prepare())
    directory = tmp_path / 'semmem'
    directory.mkdir()
    path = directory / 'episode-closeout.json'
    # A familiar field name is not proof of the time coordinate's semantics.
    path.write_text(json.dumps({'schema': schema, 'episode_id': 'episode',
                               'closed_time_s': 987654321.0, 'native_step': 8}))
    original = path.read_bytes()
    rt = SimpleNamespace(cfg={'semmem': {'policy': 'hierarchical-policy'}},
                         output=tmp_path, episode_id='episode', task_tree=t)
    result = close_episode(rt, 'retry')
    assert result['closed_time_s'] is None
    assert t.state['episode_end_time_s'] is None
    assert t.state['nodes']['task-0']['end_time_s'] is None
    assert t.state['episode_closed']
    assert path.read_bytes() == original


def test_current_closeout_restores_saved_simulation_time_to_open_tree(tmp_path):
    t = new(tmp_path)
    apply(t, 2, prepare())
    directory = tmp_path / 'semmem'
    directory.mkdir()
    path = directory / 'episode-closeout.json'
    record = {'schema': 'oeh.semmem.episode-closeout.v3',
              'episode_id': 'episode', 'closed_time_s': 3.5}
    path.write_text(json.dumps(record))
    original = path.read_bytes()
    rt = SimpleNamespace(cfg={'semmem': {'policy': 'hierarchical-policy'}},
                         output=tmp_path, episode_id='episode', task_tree=t)
    assert close_episode(rt, 'retry') == record
    assert t.state['episode_end_time_s'] == 3.5
    assert t.state['nodes']['task-0']['end_time_s'] == 3.5
    assert t.state['nodes']['task-0']['status'] == 'in_progress'
    assert path.read_bytes() == original
