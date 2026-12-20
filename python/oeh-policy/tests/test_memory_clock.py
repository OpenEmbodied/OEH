"""CPU-only transport and physical-time provenance fixtures; no simulator/model."""
import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from oeh_policy.memory_time import EpisodeClock, seconds
from oeh_policy.robodojo_clock import RoboDojoClock
from oeh_policy.deploy import NativeGateway
from oeh_policy.runtime import Runtime
from oeh_policy.memory_migration import upgrade_tree
from oeh_policy.task_tree import EventTree
from test_deploy import Env, Client, Log


def native():
    return SimpleNamespace(sim=SimpleNamespace(_sim_step_counter=500, physics_dt=.004))


def test_actual_substeps_zero_origin_precision_waits_and_reset(tmp_path):
    env=native(); source=RoboDojoClock(env); clock=EpisodeClock(tmp_path,'episode')
    assert clock.accept(source.sample())==0  # reset/settling's 500 ticks excluded
    for ticks in (1,3,10,11,250):
        env.sim._sim_step_counter=500+ticks
        value=source.sample()
        assert clock.accept(value)==ticks*.004
        assert clock.accept(source.sample())==value['sim_time_s']  # reads/render/LLM waits
    assert clock.now==1.
    assert EpisodeClock(tmp_path,'episode').now==1.
    with pytest.raises(ValueError,match='episode'):EpisodeClock(tmp_path,'other')
    with pytest.raises(ValueError,match='reset'):clock.accept(RoboDojoClock(env).sample())
    env.sim._sim_step_counter=0
    with pytest.raises(ValueError):source.sample()


def test_clock_validation_rejects_missing_counter_guess_nonfinite_and_changed_period(tmp_path):
    env=native(); source=RoboDojoClock(env); value=source.sample(); clock=EpisodeClock(tmp_path,'e')
    clock.accept(value)
    for patch in ({'sim_time_s':.04},{'physics_dt_s':float('nan')},{'physics_tick':True},
                  {'sim_time_s':True},{'source':'action_count_over_25'},{'epoch':'other'}):
        before=clock.path.read_bytes()
        with pytest.raises(ValueError):clock.accept({**value,**patch})
        assert clock.path.read_bytes()==before
    with pytest.raises(ValueError):clock.accept(None)
    env.sim.physics_dt=.002
    with pytest.raises(ValueError):source.sample()


@pytest.mark.parametrize('advance,fail',[(0,False),(1,False),(3,False),(10,False),(27,False),(0,True),(3,True)])
def test_gateway_counts_actual_partial_and_zero_execution_not_receipts(observation,tmp_path,advance,fail):
    env=Env(observation);env.sim=native().sim
    def take(action):
        env.steps+=1;env.sim._sim_step_counter+=advance
        if fail:raise RuntimeError('partial execution')
    env.take_action=take
    client=Client({});gateway=NativeGateway(env,client,Log(),stmem_calibration=True)
    # Calibration fixture is independent of time; avoid importing a simulator.
    gateway.stamp(observation)
    if fail:
        with pytest.raises(RuntimeError):gateway.take_action({})
        assert any(name=='invalidate_simulation_clock' for name,_ in client.calls)
        assert not any(name=='after_action' for name,_ in client.calls)
    else:
        gateway.take_action({});gateway.acknowledge(gateway.stamp(observation))
        receipt=next(data['obs'] for name,data in client.calls if name=='after_action')
        assert receipt['simulation_clock']['sim_time_s']==advance*.004
        assert gateway.acknowledged==1
    assert env.steps==1


@pytest.mark.asyncio
async def test_runtime_uses_physics_clock_not_control_hz_or_receipts(tmp_path):
    runtime=SimpleNamespace(stmem=object(),output=tmp_path,episode_id='e',gate=SimpleNamespace(step=999),
                            cfg={'review':{'control_hz':25}})
    env=native(); source=RoboDojoClock(env)
    with pytest.raises(ValueError):Runtime._packet_sim_time(runtime)
    await Runtime.update_simulation_clock(runtime,source.sample())
    env.sim._sim_step_counter+=3
    await Runtime.update_simulation_clock(runtime,source.sample())
    assert Runtime._packet_sim_time(runtime)==.012
    assert runtime.gate.step==999


def test_legacy_v5_requires_explicit_physical_samples_and_preserves_raw_archive(tmp_path):
    tree=EventTree(tmp_path,episode_id='e',instruction='observe',start_time_s=0)
    legacy=copy.deepcopy(tree.state);legacy['schema']='oeh.semmem.event-tree.v5'
    root=legacy['nodes']['task-0'];root.pop('start_time_s');root.pop('end_time_s')
    root.update(start_step=0,end_step=None)
    legacy.pop('time_domain');legacy.pop('last_time_s');legacy.update(step_domain='simulation_step',last_step=0)
    legacy.pop('current_leaf_entry')  # added after v6 (b58bc2696); no v5 checkpoint has it
    tree.path.write_text(json.dumps(legacy));raw=tree.path.read_bytes()
    unknown=EventTree(tmp_path,episode_id='e',instruction='observe')
    assert unknown.state['nodes']['task-0']['start_time_s'] is None
    assert tree.path.read_bytes()==raw
    source=RoboDojoClock(native())
    artifact=tmp_path/'physical-clock-evidence.json'
    artifact.write_text(json.dumps({'episode_id':'e','observations':[{'native_step':0,'clock':source.sample()}]}))
    proof={'episode_id':'e','evidence_artifact':str(artifact),'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}
    restored=EventTree(tmp_path,episode_id='e',instruction='observe',migration_provenance=proof)
    assert restored.state['nodes']['task-0']['start_time_s']==0
    restored.close_intervals(.004)
    assert (tmp_path/'task-tree.legacy-v5.json').read_bytes()==raw
    assert restored.state['migration']['evidence_artifact']==str(artifact)
    with pytest.raises(ValueError):upgrade_tree(legacy,{**proof,'episode_id':'other'})
    with pytest.raises(ValueError):upgrade_tree(legacy,{**proof,'sha256':'0'*64})


def test_substep_interval_and_frame_queries_do_not_merge_distinct_instants(tmp_path):
    from test_event_tree_time import new,apply,history
    from test_event_tree import event
    from oeh_policy.stmem_frames import SceneFrames
    from oeh_policy.stmem_queries import validate_query
    tree=new(tmp_path/'tree')
    apply(tree,.004,event('first'));apply(tree,.008,event('second'))
    assert [n['summary'] for n in history(tree,.004,.004)['nodes'] if n['kind']=='event']==['first']
    frames=SceneFrames(tmp_path/'frames')
    frame=frames.capture({},sim_time=.004)
    frames.capture({},sim_time=.008)
    assert frames.query(times_s=[.004])['total_images']==3
    with pytest.raises(TypeError):frames.query(native_steps=[1])
    for bad in (True,-1,float('inf'),float('nan')):
        with pytest.raises(ValueError):frames.query(times_s=[bad])
        with pytest.raises(ValueError):seconds(bad)
    with pytest.raises(ValueError):validate_query({'operation':'frames','native_steps':[1]})
    frames.link_entities(frame['frame_id'],{'entities':[]});frames.delivered(frame['frame_id'],'call')
    data=''.join(f.read_text() for f in (tmp_path/'frames').glob('*.jsonl'))
    assert not any(key in data for key in ('capture_time','linked_at','recorded_at','native_step'))


def test_frame_legacy_raw_archive_is_not_silently_reinterpreted(tmp_path):
    from oeh_policy.stmem_frames import SceneFrames
    index=tmp_path/'frames.jsonl'
    index.write_text(json.dumps({'frame_id':'old','native_step':1,'sim_time':.04,'capture_time':123,'cameras':{}})+'\n')
    raw=index.read_bytes(); frames=SceneFrames(tmp_path)
    assert frames.query()['unknown_time_count']==1 and frames.query()['total_images']==0
    assert index.read_bytes()==raw


def test_failed_physics_clock_stays_unknown_across_restore(tmp_path):
    source=RoboDojoClock(native());clock=EpisodeClock(tmp_path,'e')
    clock.accept(source.sample());clock.invalidate()
    for value in (clock,EpisodeClock(tmp_path,'e')):
        with pytest.raises(ValueError,match='uncertain'):value.accept(source.sample())
        with pytest.raises(ValueError,match='uncertain'):_=value.now


def test_failed_runner_close_does_not_claim_last_known_time_as_exact_end(tmp_path):
    from oeh_policy.memory.semmem_lifecycle import close_episode
    clock=EpisodeClock(tmp_path,'e');clock.accept(RoboDojoClock(native()).sample())
    tree=EventTree(tmp_path/'semmem',episode_id='e',instruction='observe',start_time_s=0)
    runtime=SimpleNamespace(cfg={'semmem':{'policy':'hierarchical-policy'}},output=tmp_path,
        episode_id='e',memory_clock=clock,task_tree=tree,emit=lambda *a:None)
    record=close_episode(runtime,'runner_failed')
    assert record['closed_time_s'] is None
    assert tree.state['nodes']['task-0']['end_time_s'] is None
    assert tree.state['nodes']['task-0']['status']=='in_progress'
