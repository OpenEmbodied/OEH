"""Real worker artifact publication and Context/reset composition; numeric models are fixtures.

No real NN, model API, native/GPU/controller or object GT is used here. Integration
requires the documented Main-base overlay; Coder's older Runtime is not replaced.
"""
import asyncio
import copy
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from jsonschema import validate

# This checkout deliberately does not wholesale merge Main's planner runtime.
# The reviewed isolated overlay (or its future Main integration) supplies it.
pytest.importorskip('oeh_policy.planner', reason='Main planner integration overlay required; old Coder runtime is not replaced')

from oeh_policy.perception import public_geometry_query as geometry
from oeh_policy.perception.multiview import manifest, save_capture
from oeh_policy.perception.stmem_perception import PerceptionWorker
from oeh_policy.memory.spatial_service import SpatialMemoryService
from test_multiview import FakeModels, capture


def pipeline(root, *, frame='cap1', now=.1, stamp=(0, 1), fusion=None):
    root.mkdir(parents=True, exist_ok=True)
    cap = capture()
    cap.update(capture_id=frame, sim_time_s=now)
    models = FakeModels()
    if fusion:
        models.cfg['multiview']['fusion'] = fusion
    worker = PerceptionWorker({**models.cfg, 'labels': ['charger']}, root/'worker', models)
    source = root/'input.npz'
    save_capture(source, cap)
    batch = worker.process({'input': str(source), 'time': now, 'camera': 'cam_head',
        'frame_id': 'env_relative_world', 'scene_frame_id': frame, 'sim_time_s': now})
    memory = SpatialMemoryService(root/'memory', {})
    admitted = memory.observe(batch)
    store = geometry.GeometryStore(root/'worker', root/'geometry', models.cfg['multiview'])
    result = store.prepare(batch, admitted, manifest(cap), stamp)
    if store.current is None:
        # Expose exact code exception only to local test diagnostics, not LLM.
        store._prepare(batch, admitted, manifest(cap), stamp)
    assert result['status'] == 'prepared_not_yet_runtime_committed'
    return SimpleNamespace(cap=cap, models=models, worker=worker, batch=batch, memory=memory,
        admitted=admitted, store=store, root=root)


def request(packet, **changes):
    value = dict(kind='query_geometry', request_id=packet['request_id'],
        observation_id=packet['observation_id'], scene_frame_id=packet['scene_frame']['frame_id'],
        query_id='g1', reason='Inspect a visible surface hypothesis without motion.',
        points=[dict(camera='cam_head', pixel=[28., 21.])])
    value.update(changes)
    return value


def runtime_for(p):
    ready = asyncio.Event(); ready.set()
    runtime = SimpleNamespace(cfg={'mode': 'planner', 'review': {'query_geometry': True}, 'stmem': {'x': 1}},
        gate=SimpleNamespace(step=0), planner_observation_sequence=1, planner_packet_stamp=(0, 1),
        planner_observation_ready=ready, planner_observation_error=False, observed_step=0, closed=False,
        review=SimpleNamespace(observation_id='obs', closed=lambda _: False), stmem=SimpleNamespace(geometry_store=p.store,
            latest_scene={'frame_id':p.cap['capture_id'],'sim_time':p.cap['sim_time_s']}))
    packet = dict(request_id='r', observation_id='obs', native_step=0, sim_time_s=p.cap['sim_time_s'],
                  scene_frame={'frame_id': p.cap['capture_id']})
    return runtime, packet


def test_real_worker_artifacts_admitted_without_model_or_memory_query_writes(tmp_path):
    p = pipeline(tmp_path)
    source = p.store.current.metadata
    assert set(p.store.current.views) == set(geometry.CAMERAS)
    assert source['frame_id'] == 'cap1' and source['capture_sha256'] == geometry.canonical_sha(manifest(p.cap))
    assert source['model']['checkpoint_sha256'] == 'a'*64
    assert source['views'][0]['depth_role'] == 'published_reference'
    assert source['views'][1]['depth_role'] == 'raw_unfused_cached_prediction'
    assert len(list((tmp_path/'geometry').iterdir())) == 1  # small source JSON only
    assert not any(x.suffix in {'.npz', '.npy', '.png'} for x in (tmp_path/'geometry').iterdir())
    assert not p.store.current.views['cam_head'].depth.flags.writeable


@pytest.mark.asyncio
async def test_cpu_point_is_idempotent_bounded_and_no_truth_or_motion_write(tmp_path):
    p = pipeline(tmp_path); runtime, packet = runtime_for(p)
    before = copy.deepcopy(p.memory.read_snapshot())
    result = await geometry.query_geometry(runtime, request(packet), packet, None)
    assert result['status'] == 'computed'
    point = result['points'][0]
    assert point['predicted_surface_point_world_m'] == pytest.approx([0, 0, 1])
    assert point['semantic_identity'] == 'unverified' and point['TCP'] is None
    assert point['raw_model_confidence'] is None and point['supporting_views'] == 2
    assert 'not confidence interval' in point['local_depth_statistics_m']['scope']
    assert result['native_actions'] == result['memory_fact_writes'] == result['model_calls'] == 0
    assert p.memory.read_snapshot() == before and runtime.gate.step == 0
    result['source']['frame_id'] = 'MUTATED_RETURN'
    again = await geometry.query_geometry(runtime, request(packet), packet, None)
    assert again['source']['frame_id'] == 'cap1'
    with pytest.raises(ValueError, match='different inputs'):
        await geometry.query_geometry(runtime, request(packet, reason='changed'), packet, None)
    for i in range(40):
        await geometry.query_geometry(runtime, request(packet, query_id=f'g{i+2}'), packet, None)
    assert len(p.store.replies) == 32


@pytest.mark.asyncio
@pytest.mark.parametrize('field,value', [('observed_step', -1), ('planner_observation_error', True),
    ('planner_observation_sequence', 2), ('planner_packet_stamp', (0, 0)), ('closed', True)])
async def test_memory_admission_alone_does_not_authorize_query(tmp_path, field, value):
    p = pipeline(tmp_path); runtime, packet = runtime_for(p)
    setattr(runtime, field, value)
    result = await geometry.query_geometry(runtime, request(packet), packet, None)
    assert result['status'] == 'stale' and result['points'] == []
    assert not p.store.replies


@pytest.mark.asyncio
async def test_ready_event_error_and_cpu_observation_race_are_fail_closed(tmp_path):
    p = pipeline(tmp_path); runtime, packet = runtime_for(p)
    runtime.planner_observation_ready.clear()
    assert (await geometry.query_geometry(runtime, request(packet), packet, None))['status'] == 'stale'
    runtime.planner_observation_ready.set()
    entered, release = threading.Event(), threading.Event()
    original = p.store.compute
    def compute(*args):
        entered.set(); release.wait(2); return original(*args)
    p.store.compute = compute
    task = asyncio.create_task(geometry.query_geometry(runtime, request(packet), packet, None))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        runtime.planner_observation_sequence += 1
    finally:
        release.set()
    assert (await task)['status'] == 'stale' and not p.store.replies


@pytest.mark.parametrize('change', [dict(points=[]), dict(points=[dict(camera='cam_head', pixel=[True, 3])]),
    dict(points=[dict(camera='cam_head', pixel=[float('nan'), 3])]), dict(path='/private/GT'),
    dict(points=[dict(camera='cam_head', pixel=[1, 2])]*5), dict(points=[dict(camera='GT', pixel=[1, 2])])])
def test_schema_and_direct_validator_reject_private_or_unbounded_inputs(change):
    packet=dict(request_id='r', observation_id='o', scene_frame={'frame_id': 'f'})
    with pytest.raises(ValueError): geometry.validate_request(request(packet, **change))


@pytest.mark.parametrize('kind', ['depth', 'affine', 'pose', 'pins', 'capture', 'numeric', 'missing', 'wire'])
def test_bad_source_invalidates_geometry_but_keeps_committed_memory(tmp_path, kind):
    p = pipeline(tmp_path); before = copy.deepcopy(p.memory.read_snapshot())
    frame = tmp_path/'worker/frame-000000'
    cap = manifest(p.cap)
    if kind == 'depth': np.save(frame/'depth.npy', np.full((42, 56), 2.))
    if kind in {'affine', 'pose'}:
        path = frame/'calibration.json'; value = json.loads(path.read_text())
        value['pixel_from_original' if kind == 'affine' else 'world_from_camera'][0][0] += 1
        path.write_text(json.dumps(value))
    if kind in {'pins', 'capture', 'numeric'}:
        path=frame/'multiview.json'; value=json.loads(path.read_text())
        if kind=='pins':value['model']['api_sha256']='0'*64
        elif kind=='capture':value['capture_id']='different'
        else:value['numeric_state']['stable']=False
        path.write_text(json.dumps(value))
    if kind=='missing':(frame/'multiview.npz').unlink()
    if kind=='wire':(frame/'multiview.npz').write_bytes(b'not a zip')
    result=p.store.prepare(p.batch,p.admitted,cap,(0,1))
    assert result['status']=='unavailable' and p.store.current is None
    assert p.memory.read_snapshot()==before


@pytest.mark.parametrize('status', ['cached', 'geometry_unavailable', 'failed'])
def test_no_old_points_when_no_new_geometry(status,tmp_path):
    p=pipeline(tmp_path)
    result=p.store.prepare({**p.batch,'status':status},p.admitted,manifest(p.cap),(0,2))
    assert result['status']=='unavailable' and p.store.current is None


@pytest.mark.asyncio
async def test_patch_discontinuity_holes_outside_and_missing_view_are_unknown(tmp_path):
    p=pipeline(tmp_path);runtime,packet=runtime_for(p)
    # Controlled worker numeric output, not manually fabricated tool cache.
    original=p.models.predict
    def predict(images,**kwargs):
        result=original(images,**kwargs);result.depth[0,20,28]=1.5;return result
    p.models.depth_model.inference=predict
    cap=p.cap;cap.update(capture_id='cap2',sim_time_s=.2)
    for view in cap['views']:view['calibration']['capture_sequence']=2
    save_capture(tmp_path/'input.npz',cap)
    batch=p.worker.process({'input':str(tmp_path/'input.npz'),'time':.2,'camera':'cam_head',
        'frame_id':'env_relative_world','scene_frame_id':'cap2','sim_time_s':.2})
    admitted=p.memory.observe(batch)
    assert p.store.prepare(batch,admitted,manifest(cap),(0,1))['status'].startswith('prepared')
    packet.update(sim_time_s=.2,scene_frame={'frame_id':'cap2'})
    runtime.stmem.latest_scene={'frame_id':'cap2','sim_time':.2}
    result=await geometry.query_geometry(runtime,request(packet,points=[dict(camera='cam_head',pixel=[28,21]),
        dict(camera='cam_head',pixel=[0,0]),dict(camera='cam_head',pixel=[999,999])]),packet,None)
    assert [x['status'] for x in result['points']]==['discontinuous_depth_patch','incomplete_depth_patch','outside_original_image']
    assert all(x['predicted_surface_point_world_m'] is None for x in result['points'])


def host_fixture(tmp_path, runtime, cap):
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    models=FakeModels(); cal=tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head':{**cap['views'][0]['calibration'],'source':'observation'}}))
    runtime.cfg['stmem']={**models.cfg,'calibration_file':str(cal),'camera':'cam_head','labels':['charger'],
        'perception_seconds':20,'max_query_calls':4}
    runtime.stmem_camera_metadata={v['camera']:v['calibration'] for v in cap['views']}
    runtime.observation={'vision':{v['camera']:{'color':v['rgb']} for v in cap['views']},'instruction':'original task'}
    client=SpatialWorkerClient(runtime)
    worker=PerceptionWorker({**models.cfg,'labels':['charger']},client.directory/'perception',models)
    async def invoke(payload, timeout):return worker.process(payload)
    client.request=invoke
    runtime.stmem=client
    return client,worker


@pytest.mark.asyncio
async def test_actual_host_prepare_is_not_runtime_commit_and_publisher_error_is_nonfatal(tmp_path):
    p=pipeline(tmp_path/'fixture');runtime,packet=runtime_for(p)
    runtime.output=tmp_path/'host';runtime.output.mkdir();runtime.emit=lambda *a:None
    client,worker=host_fixture(tmp_path,runtime,p.cap)
    result=await client.observe(.1)
    assert result['entities'] and client.geometry_store.current is not None
    packet['scene_frame']['frame_id']=client.latest_scene['frame_id']
    runtime.planner_observation_ready.clear()
    assert (await geometry.query_geometry(runtime,request(packet),packet,None))['status']=='stale'
    runtime.planner_observation_ready.set()
    assert (await geometry.query_geometry(runtime,request(packet),packet,None))['status']=='computed'
    # A publisher failure is contained after successful Memory admission.
    original=worker.process
    def corrupt(payload):
        batch=original(payload)
        (client.directory/'perception'/f"frame-{batch['sample_index']:06d}"/'multiview.npz').write_bytes(b'bad wire')
        return batch
    async def invoke(payload,timeout):return corrupt(payload)
    client.request=invoke
    for metadata in runtime.stmem_camera_metadata.values():metadata['capture_sequence']=2
    result=await client.observe(.2)
    assert result.get('status')!='stale_worker_unavailable'
    assert client.memory_service.read_snapshot()['snapshot']['snapshot_time']==.2
    assert client.geometry_store.current is None


@pytest.mark.asyncio
async def test_actual_context_teacher_and_staged_reset_carry_dated_reply_no_reexecution(tmp_path):
    from test_stage_reset_policy import setup, ready, control
    from test_task_tree import update,prepare
    from test_task_tree_runtime import envelope
    from oeh_policy.teacher import TeacherBrain
    runtime,packet,client,_=setup(tmp_path/'runtime')
    runtime.cfg['mode']='planner';runtime.cfg['review']['query_geometry']=True
    runtime.gate=SimpleNamespace(step=0,pending=None)
    runtime.planner_observation_sequence=1;runtime.planner_packet_stamp=(0,1)
    runtime.observed_step=0;runtime.planner_observation_ready=asyncio.Event();runtime.planner_observation_ready.set()
    runtime.planner_observation_error=False
    runtime.review.observation_id=packet['observation_id']
    runtime.review.candidate=[]
    packet['native_step']=0
    cap=capture();cap['sim_time_s']=packet['sim_time_s']
    spatial,worker=host_fixture(tmp_path,runtime,cap)
    await spatial.observe(packet['sim_time_s'])
    spatial.process=SimpleNamespace(returncode=None)  # controlled in-process worker transport
    packet['scene_frame']={'frame_id':spatial.latest_scene['frame_id'],'sim_time':packet['sim_time_s'],'images':[]}
    runtime.memory.observe(packet,runtime.observation)
    store=spatial.geometry_store
    update(runtime.task_tree,prepare())
    value=envelope(execute=False,binding={'node_id':'current','revision':runtime.task_tree.revision})
    value.update(action=request(packet),after_action=[])
    client.responses[1]['output'][0]['arguments']=json.dumps(value)
    brain=TeacherBrain(runtime,client=client)
    controller,cid=await ready(brain,packet)
    # This exact query envelope came from the sole delivered second main call.
    validate(value,brain.tool['parameters'])
    before=copy.deepcopy(runtime.task_tree.state)
    result=await controller.dispatch_actions(brain,value,packet,cid,{'count':0},4)
    assert result['continue_turn'] and runtime.task_tree.state==before
    reply=brain.memory_replies[-1][0]['geometry_query_response']
    assert reply['status']=='computed'
    stored=copy.deepcopy(reply)
    count=len(store.replies)
    # StageReset's existing carried-replies path is exercised, not a parallel reset.
    control_value=control(packet);control_value['after_action']=[]
    await controller.stage_control(brain,control_value,packet,cid,carry_replies=True)
    prepared=json.dumps(controller.stage_records.read(kind='reset_prepared'))
    assert 'geometry_query_response' in prepared and stored['source']['source_id'] in prepared
    assert 'measurement_time_s' in prepared and 'historical' in prepared
    assert len(store.replies)==count and runtime.gate.step==0
    await brain._call(packet)
    assert controller.thread_id=='new' and not controller.awaiting_delivery
    assert len(client.bodies)==3  # same primary only; no helper model
    assert 'geometry_query_response' in json.dumps(client.bodies[-1])
    assert len(store.replies)==count
    runtime.planner_observation_sequence+=1
    assert (await geometry.query_geometry(runtime,request(packet,query_id='after-reset-stale'),packet,
        {'node_id':runtime.task_tree.current_id,'revision':runtime.task_tree.revision}))['status']=='stale'


def test_default_off_preserves_schema_prompt_and_cfg(tmp_path):
    from test_task_tree_runtime import make_runtime
    from oeh_policy.teacher import runtime_prompt,runtime_tool
    runtime=make_runtime(tmp_path);runtime.cfg['mode']='planner'
    before=copy.deepcopy(runtime.cfg)
    geometry.validate_config(runtime.cfg)
    assert runtime.cfg==before
    prompt=runtime_prompt(runtime);tool=runtime_tool(runtime)
    assert 'query_geometry' not in prompt and 'query_geometry' not in json.dumps(tool)
    runtime.cfg['review']['query_geometry']=False
    assert runtime_prompt(runtime)==prompt and runtime_tool(runtime)==tool
    runtime.cfg['review']['query_geometry']=True
    assert 'query_geometry' in runtime_prompt(runtime)
    assert 'query_geometry' in json.dumps(runtime_tool(runtime))
    runtime.cfg['mode']='review-stmem'
    with pytest.raises(ValueError):geometry.validate_config(runtime.cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize('late_failure',[False,True])
async def test_actual_runtime_final_commit_or_late_ledger_failure_gates_source(
        tmp_path, config, observation, backend, late_failure):
    from test_planner_mode import setup as planner_setup
    from oeh_policy import planner
    from oeh_policy.runtime import Runtime
    runtime, packet=planner_setup(tmp_path,config,observation,backend)
    runtime.cfg['review']['query_geometry']=True
    spatial,worker=host_fixture(tmp_path,runtime,capture())
    runtime.update_simulation_clock=AsyncMock()
    runtime._packet_sim_time=lambda:.1
    runtime._student_subgoal_input=lambda value:Runtime._student_subgoal_input(runtime,value)
    runtime.client=SimpleNamespace(call=AsyncMock(side_effect=OSError('fixture late ledger failure') if late_failure else None))
    native=copy.deepcopy(observation)
    cap=capture()
    native['vision']={v['camera']:{'color':v['rgb'],'stmem_calibration':v['calibration']} for v in cap['views']}
    if late_failure:
        with pytest.raises(OSError):await Runtime.update_obs(runtime,native)
    else:await Runtime.update_obs(runtime,native)
    assert spatial.geometry_store.current is not None
    assert runtime.planner_observation_ready.is_set()
    planner.begin_observation(runtime)
    packet.update(native_step=0,observation_id=runtime.review.observation_id,sim_time_s=.1,
        scene_frame={'frame_id':spatial.latest_scene['frame_id'],'sim_time':.1})
    result=await geometry.query_geometry(runtime,request(packet),packet,None)
    assert result['status']==('stale' if late_failure else 'computed')
    assert backend.calls==0 and backend.updates==[] and runtime.gate.step==0


def test_off_host_creates_no_geometry_cache_or_artifact_work(tmp_path,monkeypatch):
    p=pipeline(tmp_path/'numeric');runtime,packet=runtime_for(p)
    runtime.cfg['review'].pop('query_geometry')
    runtime.output=tmp_path/'host';runtime.output.mkdir();runtime.emit=lambda *a:None
    monkeypatch.setattr(geometry,'file_sha',lambda _:pytest.fail('default OFF must not hash query artifacts'))
    spatial,worker=host_fixture(tmp_path,runtime,p.cap)
    assert spatial.geometry_store is None and not (runtime.output/'public-geometry').exists()


@pytest.mark.parametrize('setting',[1,None,'yes'])
def test_config_rejects_non_boolean_without_mutation(setting):
    cfg={'mode':'planner','review':{'query_geometry':setting},'stmem':{'x':1}}
    before=copy.deepcopy(cfg)
    with pytest.raises(ValueError):geometry.validate_config(cfg)
    assert cfg==before


# Canonical prompt + tool hashes of the default (geometry-off) planner and review-stmem contracts, rendered in a separate
# process. First recorded at caa887e50; moved by da7ba355f (2026-10-29, all-task home planning in the first RoboDojo
# context), the prompt every frozen line (d3bf3b14e, 360039494, 640ffd933) and integ/gen-achieved render byte for byte.
# Intentional future prompt changes require a new documented baseline, not weakening parity.
GOLDEN_PROMPT_SHA = {
    "[\"planner\", false, false, false]": "6ee45ba0dffb5a0bc829edff934307c7a378c42df8bcf685f7786fd8e96e926d",
    "[\"planner\", false, false, true]": "9c3bdff08dca7271106ac813a68ae3249d69f16aeda4aaa30817e7af0a1a18ba",
    "[\"planner\", false, true, false]": "6ee45ba0dffb5a0bc829edff934307c7a378c42df8bcf685f7786fd8e96e926d",
    "[\"planner\", false, true, true]": "9c3bdff08dca7271106ac813a68ae3249d69f16aeda4aaa30817e7af0a1a18ba",
    "[\"planner\", true, false, false]": "6ee45ba0dffb5a0bc829edff934307c7a378c42df8bcf685f7786fd8e96e926d",
    "[\"planner\", true, false, true]": "9c3bdff08dca7271106ac813a68ae3249d69f16aeda4aaa30817e7af0a1a18ba",
    "[\"planner\", true, true, false]": "6ee45ba0dffb5a0bc829edff934307c7a378c42df8bcf685f7786fd8e96e926d",
    "[\"planner\", true, true, true]": "9c3bdff08dca7271106ac813a68ae3249d69f16aeda4aaa30817e7af0a1a18ba",
    "[\"review-stmem\", false, false, false]": "0a16b8b42fee92e358475fc59c9e746912aaa111655ec6aa4419228e7e1ef9bc",
    "[\"review-stmem\", false, false, true]": "296cf1449e624735312ca4a5cd5238f5fa63aeb43abbf8f8df897119f7f172e1",
    "[\"review-stmem\", false, true, false]": "0a16b8b42fee92e358475fc59c9e746912aaa111655ec6aa4419228e7e1ef9bc",
    "[\"review-stmem\", false, true, true]": "296cf1449e624735312ca4a5cd5238f5fa63aeb43abbf8f8df897119f7f172e1",
    "[\"review-stmem\", true, false, false]": "3882fa56025c77e3421d8e365e3b566a03fb9a30d9c0688a8b788cedaf452987",
    "[\"review-stmem\", true, false, true]": "3bd477573cb031464f09f5b23dca374e1df9297efcb82e089006de0da8e09ed9",
    "[\"review-stmem\", true, true, false]": "0a16b8b42fee92e358475fc59c9e746912aaa111655ec6aa4419228e7e1ef9bc",
    "[\"review-stmem\", true, true, true]": "296cf1449e624735312ca4a5cd5238f5fa63aeb43abbf8f8df897119f7f172e1",
}


@pytest.mark.parametrize('mode,bounded,budget,tree',[
    (mode,bounded,budget,tree) for mode in ('planner','review-stmem')
    for bounded in (False,True) for budget in (False,True) for tree in (False,True)])
def test_exact_default_prompt_and_schema_equal_unmodified_source(tmp_path,mode,bounded,budget,tree):
    import os
    from test_task_tree_runtime import make_runtime
    from oeh_policy.teacher import runtime_prompt,runtime_tool
    key=json.dumps([mode,bounded,budget,tree])
    expected_hashes = GOLDEN_PROMPT_SHA
    baseline=os.environ.get('OEH_GEOMETRY_BASELINE_OUTPUTS')
    expected=json.loads(Path(baseline).read_text())[key] if baseline else None
    runtime=make_runtime(tmp_path,bounded=bounded,budget=budget);runtime.cfg['mode']=mode
    if not tree:runtime.cfg.pop('semmem')
    actual={'prompt':runtime_prompt(runtime),'tool':runtime_tool(runtime)}
    if expected is not None:assert actual==expected
    assert geometry.canonical_sha(actual)==expected_hashes[key]


@pytest.mark.asyncio
async def test_reference_fusion_holes_do_not_use_raw_reference_depth(tmp_path):
    p=pipeline(tmp_path/'base',fusion='consistent_only');runtime,packet=runtime_for(p)
    original=p.models.predict
    def conflict(images,**kwargs):
        prediction=original(images,**kwargs);prediction.depth[1:]=2.;return prediction
    p.models.depth_model.inference=conflict
    cap=p.cap;cap.update(capture_id='holes',sim_time_s=.2)
    for v in cap['views']:v['calibration']['capture_sequence']=2
    save_capture(p.root/'input.npz',cap)
    batch=p.worker.process({'input':str(p.root/'input.npz'),'time':.2,'camera':'cam_head',
        'frame_id':'env_relative_world','scene_frame_id':'holes','sim_time_s':.2})
    admitted=p.memory.observe(batch)
    assert p.store.prepare(batch,admitted,manifest(cap),(0,1))['status'].startswith('prepared')
    assert np.isnan(p.store.current.views['cam_head'].depth).all()
    with np.load(p.root/'worker/frame-000001/multiview.npz') as wire:
        assert np.isfinite(wire['view_0_depth']).all()  # raw ref was available
    packet.update(sim_time_s=.2,scene_frame={'frame_id':'holes'})
    runtime.stmem.latest_scene={'frame_id':'holes','sim_time':.2}
    result=await geometry.query_geometry(runtime,request(packet),packet,None)
    assert result['points'][0]['status']=='invalid_depth_patch'
    assert result['points'][0]['predicted_surface_point_world_m'] is None


@pytest.mark.asyncio
async def test_closed_worker_invalidates_snapshot_and_cannot_return_old_reply(tmp_path):
    p=pipeline(tmp_path/'numeric');runtime,packet=runtime_for(p)
    runtime.output=tmp_path/'host';runtime.output.mkdir();runtime.emit=lambda *a:None
    spatial,worker=host_fixture(tmp_path,runtime,p.cap)
    await spatial.observe(.1)
    packet['scene_frame']['frame_id']=spatial.latest_scene['frame_id']
    assert (await geometry.query_geometry(runtime,request(packet),packet,None))['status']=='computed'
    await spatial.close()
    assert spatial.geometry_store.current is None
    result=await geometry.query_geometry(runtime,request(packet),packet,None)
    assert result['status']=='unavailable' and result['points']==[] and result['reason']=='worker_closed'


@pytest.mark.asyncio
async def test_wrong_leaf_revision_or_host_scene_never_returns_point(tmp_path):
    p=pipeline(tmp_path);runtime,packet=runtime_for(p)
    runtime.task_tree=SimpleNamespace(check_binding=lambda _:(_ for _ in ()).throw(ValueError('stale leaf')))
    with pytest.raises(ValueError,match='stale leaf'):
        await geometry.query_geometry(runtime,request(packet),packet,{'node_id':'old','revision':2})
    runtime.task_tree=None
    runtime.stmem.latest_scene={'frame_id':'changed','sim_time':.1}
    assert (await geometry.query_geometry(runtime,request(packet),packet,None))['status']=='stale'


def test_actual_old_producer_wire_without_numeric_identity_is_unavailable(tmp_path):
    p=pipeline(tmp_path)
    original=p.models.infer_capture
    def legacy_producer(*args):
        result=original(*args)
        for key in ('numeric_state','execution_digest'):result['provenance'].pop(key)
        return result
    p.models.infer_capture=legacy_producer
    cap=p.cap;cap.update(capture_id='legacy-service',sim_time_s=.2)
    for view in cap['views']:view['calibration']['capture_sequence']=2
    save_capture(tmp_path/'input.npz',cap)
    batch=p.worker.process({'input':str(tmp_path/'input.npz'),'time':.2,'camera':'cam_head',
        'frame_id':'env_relative_world','scene_frame_id':'legacy-service','sim_time_s':.2})
    admitted=p.memory.observe(batch)
    before=copy.deepcopy(p.memory.read_snapshot())
    result=p.store.prepare(batch,admitted,manifest(cap),(0,2))
    assert result=={'status':'unavailable','reason':'numeric_execution_identity_unreported',
        'missing_provenance_fields':['numeric_state','execution_digest']}
    assert p.store.current is None and p.memory.read_snapshot()==before


@pytest.mark.asyncio
@pytest.mark.skipif(not __import__('os').environ.get('OEH_TEST_KERNEL'), reason='explicit real Kernel required')
async def test_actual_kernel_geometry_aux_then_hold_one_old_source_rejected_new_source_valid(
        tmp_path, config, observation, backend, monkeypatch):
    """Actual Rust Kernel/SDK + actual Worker/Memory/Context, fake numeric model/teacher.

    Physical state transitions are controlled fixture observations, NOT Native
    simulation. No network model, real credential, NN inference or GPU is used.
    """
    from oeh_policy import stmem_runtime,planner
    from oeh_policy.runtime import Runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from test_review_mode import review_config
    from test_planner_mode import envelope,action
    from test_task_tree_runtime import text_packages,mutation
    from test_task_tree import prepare
    models=FakeModels();models.infer_calls=0
    original_infer=models.infer_capture
    def infer(*args):models.infer_calls+=1;return original_infer(*args)
    models.infer_capture=infer
    cap=capture();cal=tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head':{**cap['views'][0]['calibration'],'source':'observation'}}))
    cfg=review_config(config,tmp_path,'http://127.0.0.1:9/v1')
    cfg.update(mode='planner',wall_seconds=60,semmem={'policy':'hierarchical-policy'},
        stmem={**models.cfg,**{key:'/fixture' for key in ('python','da3_checkpoint','sam3_checkpoint')},
            'calibration_file':str(cal),'camera':'cam_head','labels':['charger'],'perception_seconds':.5})
    cfg['review']['query_geometry']=True
    original_spatial=stmem_runtime.SpatialWorkerClient
    class Spatial(original_spatial):
        async def start(self):
            self.fixture_worker=PerceptionWorker({**models.cfg,'labels':['charger']},self.directory/'perception',models)
        async def request(self,payload,timeout):return self.fixture_worker.process(payload)
        async def read_snapshot(self):
            result=await super().read_snapshot()
            result['perception']='available'  # fixture transport is in-process, no fake process handle
            return result
    class Primary:
        def __init__(self):
            self.closed=threading.Event();self.fresh_seen=threading.Event();self.bodies=[]
            self.first_packet=None;self.current_packet=None;self.before_spatial=None
        def preflight(self):return {'status':'synthetic_ok'}
        def close(self):self.closed.set()
        def create(self,body):
            self.bodies.append(copy.deepcopy(body));packages=text_packages(body)
            public=[p['state_context']['framework_context'] for p in packages if 'state_context' in p][-1]
            scene=[p['stmem_scene_frame'] for p in packages if 'stmem_scene_frame' in p][-1]
            visible={**public,'scene_frame':scene}
            sem=[p['semantic_context'] for p in packages if 'semantic_context' in p][-1]
            binding={'node_id':sem['current_node_id'],'revision':sem['revision']}
            if len(self.bodies)<=2:assert runtime.gate.step==0 and models.infer_calls==1
            if len(self.bodies)==1:
                self.first_packet=copy.deepcopy(visible)
                self.before_spatial=copy.deepcopy(runtime.stmem.memory_service.read_snapshot())
                binding['revision']=1
                answer=envelope(request(visible),binding,mutation([prepare()]))
            elif len(self.bodies)==2:
                assert len(self.bodies)==2 and 'geometry_query_response' in json.dumps(body)
                assert 'predicted_surface_point' in json.dumps(body)
                assert runtime.stmem.memory_service.read_snapshot()==self.before_spatial
                # Aux query has created no Kernel motion; primary explicitly chooses hold1.
                answer=envelope(action(public,'hold'),binding)
            elif len(self.bodies)==3:
                assert runtime.gate.step==1 and models.infer_calls==2
                self.current_packet=copy.deepcopy(visible)
                answer=envelope(request(visible,query_id='g-current'),binding)
            else:
                assert len(self.bodies)==4 and runtime.gate.step==1 and models.infer_calls==2
                assert 'g-current' in json.dumps(body)
                assert runtime.stmem.geometry_store.current.metadata['source_id'] in json.dumps(body)
                assert 'geometry_query_response' in json.dumps(body)
                self.fresh_seen.set()
                # Park the synthetic primary without returning another action.
                # Normal Runtime close releases it; no real provider is involved.
                self.closed.wait()
                raise RuntimeError('controlled synthetic primary closed after fresh geometry proof')
            return {'id':str(len(self.bodies)),'usage':{'input_tokens':100,'output_tokens':5},
                'output':[{'type':'function_call','name':'robodojo_execute','call_id':f'c{len(self.bodies)}',
                           'arguments':json.dumps(answer)}]},[]
    monkeypatch.setattr(stmem_runtime,'SpatialWorkerClient',Spatial)
    primary=Primary();runtime=Runtime(cfg,backend,teacher_model=primary)
    sim=SimpleNamespace(_sim_step_counter=0,physics_dt=.04)
    clock=RoboDojoClock(SimpleNamespace(sim=sim))
    observation['vision']={v['camera']:{'color':v['rgb'],'stmem_calibration':v['calibration']} for v in cap['views']}
    pending=None
    try:
        await runtime.start();observation['simulation_clock']=clock.sample()
        await runtime.update_obs(observation)
        rows=await runtime.get_action()
        assert len(rows)==1 and len(primary.bodies)==2 and runtime.gate.step==0
        old_source=runtime.stmem.geometry_store.current.metadata['source_id']
        for row in rows:
            ticket=await runtime.before_action(row)
            observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
            await runtime.after_action(ticket,row,observation['state'],False,simulation_clock=clock.sample())
            for value in observation['vision'].values():value['stmem_calibration']['capture_sequence']+=1
            observation['simulation_clock']=clock.sample();await runtime.update_obs(observation)
        for _ in range(100):
            if runtime.review.previous is not None:break
            await asyncio.sleep(.01)
        assert runtime.review.previous['mode']=='hold' and runtime.review.previous['executed_steps']==1
        assert runtime.gate.step==1 and models.infer_calls==2 and backend.calls==0 and backend.updates==[]
        assert runtime.stmem.geometry_store.current.metadata['source_id']!=old_source
        binding={'node_id':runtime.task_tree.current_id,'revision':runtime.task_tree.revision}
        with pytest.raises(ValueError,match='another request/observation'):
            await geometry.query_geometry(runtime,request(primary.first_packet),primary.first_packet,binding)
        # Actual official-loop get_action creates the next request/packet via
        # Runtime's ordinary path. The primary selects the fresh query and parks
        # on its returned result. No private routing field is assigned by test.
        pending=asyncio.create_task(runtime.get_action())
        assert await asyncio.to_thread(primary.fresh_seen.wait,5)
        assert not pending.done() and runtime.gate.step==1 and models.infer_calls==2
        current=primary.current_packet
        stale=request(current,query_id='old-source',scene_frame_id=primary.first_packet['scene_frame']['frame_id'])
        response=await geometry.query_geometry(runtime,stale,current,binding)
        assert response['status']=='stale' and response['points']==[]
        assert runtime.gate.step==1 and models.infer_calls==2 and len(primary.bodies)==4
    finally:
        primary.closed.set()
        await runtime.close('synthetic_geometry_test_complete')
        if pending is not None:
            pending.cancel()
            try:await pending
            except (asyncio.CancelledError,RuntimeError):pass
