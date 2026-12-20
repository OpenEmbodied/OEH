"""Invisible audits, safe shutdown and lightweight scene presentation without a model."""
import copy
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from jsonschema import validate

from oeh_policy.context_views import scene_frame_model_view
from oeh_policy.runtime import Runtime
from oeh_policy.semmem_lifecycle import close_episode
from oeh_policy.stmem_frames import SceneFrames
from oeh_policy.stmem_runtime import SpatialWorkerClient
from oeh_policy.stmem_queries import query_schemas, validate_query
from test_task_tree import tree, update, prepare, complete, split, goal, replan, SOURCE


@pytest.mark.parametrize('operation', ['full_tree', 'all_queues', 'queue', 'subtree', 'chain', 'chain-span', 'children'])
def test_every_model_query_hides_audits_but_keeps_full_planning(operation, tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('first', True), goal('later', True)))
    for i in range(50):
        aid = f'private-attempt-{i}'
        t.record_attempt(aid, {'node_id': t.current_id, 'revision': t.revision},
                         source={**SOURCE, 'private_trace': 'PRIVATE_SOURCE'}, action={'raw': 'PRIVATE_ACTION'})
        t.record_result(aid, {'result': 'PRIVATE_RESULT'})
    update(t, complete())
    update(t, replan(1, [goal('replacement', True)]))
    raw = copy.deepcopy(t.state)
    query = t.query(operation, None if operation in ('full_tree', 'all_queues', 'queue') else t.state['root_id'])
    for value in (query, t.context(full=True)):
        text = json.dumps(value)
        assert not any(s in text for s in ('attempt_ids', 'action_attempts', 'private-attempt-', 'PRIVATE_SOURCE', 'PRIVATE_ACTION', 'PRIVATE_RESULT'))
    full = t.query('full_tree')['TaskTree']
    assert {n['node_id'] for row in full for n in row} == set(raw['nodes'])
    assert all(n['child_count'] == len(n['children']) for row in full for n in row)
    assert any(n.get('event_type') == 'failed_replan' and n['history'] and n['reason'] for row in full for n in row)
    assert full[1][0]['completion']['judge'] == 'primary_llm'
    assert full[1][0]['departure']['evidence_provided_at'] == 2.0
    assert t.state == raw and len(json.loads(t.path.read_text())['attempts']) == 50


def test_scene_metadata_keeps_evidence_and_deduplicates_references(tmp_path):
    refs = [{'entity_id': 'entity-a', 'evidence': 'obs-a', 'state_time': .04}]
    frame = {'frame_id': 'scene-a', 'native_step': 1, 'sim_time': .04,
             'images': [{'camera': c, 'frame_id': 'scene-a', 'sim_time': .04, 'size': [16, 12],
                         'original_size': [64, 48], 'k': 4, 'entity_state_refs': refs,
                         'artifact': 'PRIVATE_PATH', 'sha256': 'PRIVATE_HASH', 'calibration': {'secret': 'RAW_CALIBRATION'}}
                        for c in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')]}
    original = copy.deepcopy(frame)
    projected = scene_frame_model_view(frame)
    assert projected['entity_state_refs'] == refs
    assert len(projected['images']) == 3
    assert all(im['size'] == [16, 12] for im in projected['images'])
    assert not any(v in json.dumps(projected) for v in ('PRIVATE_PATH', 'PRIVATE_HASH', 'RAW_CALIBRATION'))
    frame['images'][1]['entity_state_refs'] = [{'entity_id': 'different', 'evidence': 'other'}]
    projected = scene_frame_model_view(frame)
    assert projected['camera_entity_state_refs']['cam_left_wrist'][0]['evidence'] == 'other'
    assert original['images'][1]['entity_state_refs'] == refs


@pytest.mark.asyncio
async def test_calibration_query_matches_archived_frame_and_leaves_images_unchanged(tmp_path):
    store = SceneFrames(tmp_path)
    rgb = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    calibration = {'K': np.eye(3).tolist(), 'world_from_camera': np.eye(4).tolist(), 'units': 'm'}
    frame = store.capture({'cam_head': {'color': rgb}}, sim_time=.16, calibrations={'cam_head': calibration})
    original = (tmp_path / frame['cameras']['cam_head']['artifact']).read_bytes()
    worker = SpatialWorkerClient.__new__(SpatialWorkerClient)
    worker.scene_frames = store
    query = {'kind': 'memory_query', 'operation': 'frame_calibration', 'frame_id': frame['frame_id'], 'cameras': []}
    schema = next(s for s in query_schemas() if s['properties']['operation']['enum'] == ['frame_calibration'])
    validate(query, schema); validate_query(query)
    result = await worker.query(query, .16)
    assert result['image_space'] == 'original_pixels'
    assert result['cameras'][0]['calibration'] == calibration
    assert result['cameras'][1]['calibration'] is None and result['cameras'][1]['status'] == 'unknown'
    assert (await worker.query(query, .15))['status'] == 'missing'
    frames_query = {'operation': 'frames', 'times_s': [.16], 'cameras': ['cam_head'], 'k': 1, 'limit': 1}
    raw = store.query(times_s=[.16], cameras=['cam_head'], k=1, limit=1)
    view = await worker.query(frames_query, .16)
    assert raw['_image_items'] == view['_image_items']
    assert 'calibration' not in view['images'][0] and 'artifact' not in view['images'][0]
    assert 'calibration' in raw['images'][0]
    assert original == (tmp_path / frame['cameras']['cam_head']['artifact']).read_bytes()


def close_runtime(tmp_path, task_tree):
    events = []
    return SimpleNamespace(output=tmp_path, episode_id='episode', cfg={'semmem': {'policy': 'hierarchical-policy'}},
        task_tree=task_tree, closed=False, review=None, gate=SimpleNamespace(step=10, pending=None, stop=Mock()),
        teacher=None, turn_ended=None, executing=None, cleanup_errors=[], fast=None, plugin=None,
        brain_client=None, teacher_client=None, client=None, watcher=None, kernel=None, kernel_log=None,
        short_socket=None, teacher_relayed=None, started=time.monotonic(),
        stmem=SimpleNamespace(close=AsyncMock()), emit=lambda *args: events.append(args), events=events)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['benchmark_success', 'episode_closed', 'operator_stop'])
async def test_episode_closure_does_not_require_tree_achievement_or_add_evidence(tmp_path, reason):
    t = tree(tmp_path)
    before = t.path.read_bytes()
    t._check = Mock(side_effect=AssertionError('closing must not validate or complete the task tree'))
    runtime = close_runtime(tmp_path, t)
    await Runtime.close(runtime, reason)
    result = json.loads((tmp_path / 'semmem/episode-closeout.json').read_text())
    assert result['lifecycle_status'] == 'closed' and result['achievement_assessment'] == 'unconfirmed'
    assert result['reason'] == reason and not result['completion_evidence_added']
    assert t.current_id == 'task-0' and t.state['episode_closed']
    assert t.state['nodes']['task-0']['status']==json.loads(before)['nodes']['task-0']['status']
    assert t.state['nodes']['task-0']['end_time_s'] is None
    assert runtime.closed and (tmp_path / 'seal.json').exists()
    await Runtime.close(runtime, 'second-close')
    assert len([e for e in runtime.events if e[0] == 'semmem_episode_closed']) == 1


def test_natural_task_close_retains_only_prior_llm_achievement(tmp_path):
    t = tree(tmp_path)
    update(t, prepare()); update(t, complete())
    runtime = close_runtime(tmp_path, t)
    before = t.path.read_bytes()
    result = close_episode(runtime, 'task_finished')
    assert result['achievement_assessment'] == 'reported_achieved'
    assert not result['completion_evidence_added'] and t.state['episode_closed']
    assert t.state['nodes']==json.loads(before)['nodes']


@pytest.mark.asyncio
async def test_stmem_cleanup_failure_cannot_prevent_semantic_closeout_or_seal(tmp_path):
    runtime = close_runtime(tmp_path, None)
    runtime.stmem.close.side_effect = RuntimeError('fixture worker exit failure')
    await Runtime.close(runtime)
    assert (tmp_path / 'semmem/episode-closeout.json').exists()
    assert (tmp_path / 'seal.json').exists()
    assert runtime.cleanup_errors == [{'stage': 'stmem_close', 'error': 'RuntimeError'}]


@pytest.mark.asyncio
async def test_cancelled_worker_cleanup_still_kills_and_reaps_owned_process(monkeypatch):
    import asyncio
    worker = SpatialWorkerClient.__new__(SpatialWorkerClient)
    waiting = asyncio.Event()
    async def wait_for_reply():
        waiting.set()
        await asyncio.Event().wait()
    worker.process = SimpleNamespace(returncode=None, pid=12345,
        stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()),
        stdout=SimpleNamespace(readline=AsyncMock(side_effect=wait_for_reply)), wait=AsyncMock())
    worker.failed = False
    worker.stderr = Mock()
    worker.geometry_store = None  # what __init__ sets when the geometry query is off
    kill = Mock()
    monkeypatch.setattr('oeh_policy.stmem_runtime.os.killpg', kill)
    task = asyncio.create_task(worker.close())
    await asyncio.wait_for(waiting.wait(), 5)  # fail, not hang, if close() never reaches the graceful wait
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    kill.assert_called_once()
    worker.process.wait.assert_awaited_once()
    worker.stderr.close.assert_called_once()


@pytest.mark.asyncio
async def test_concurrent_runtime_closers_wait_for_the_same_seal(tmp_path):
    import asyncio
    runtime = close_runtime(tmp_path, None)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed_worker_close():
        entered.set()
        await release.wait()

    runtime.stmem.close.side_effect = delayed_worker_close
    first = asyncio.create_task(Runtime.close(runtime, 'first-reason'))
    await entered.wait()
    second = asyncio.create_task(Runtime.close(runtime, 'second-reason'))
    try:
        await asyncio.sleep(0)
        assert runtime.closed  # Admission must close before cleanup finishes.
        assert not second.done(), 'another close caller must not stop the loop before sealing'
        assert not (tmp_path / 'seal.json').exists()
    finally:
        release.set()
        await asyncio.gather(first, second)
    assert (tmp_path / 'seal.json').exists()
    assert runtime.stmem.close.await_count == 1
    assert [e[1]['reason'] for e in runtime.events if e[0] == 'attempt_closed'] == ['first-reason']


@pytest.mark.asyncio
async def test_cancelling_one_close_waiter_preserves_shared_cleanup(tmp_path):
    import asyncio
    runtime = close_runtime(tmp_path, None)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed_worker_close():
        entered.set()
        await release.wait()

    runtime.stmem.close.side_effect = delayed_worker_close
    first = asyncio.create_task(Runtime.close(runtime, 'first-reason'))
    await entered.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(Runtime.close(runtime, 'second-reason'))
    try:
        await asyncio.sleep(0)
        assert not second.done()
    finally:
        release.set()
        await second
    assert (tmp_path / 'seal.json').exists()
    assert runtime.stmem.close.await_count == 1


@pytest.mark.asyncio
async def test_later_close_caller_observes_original_seal_failure(tmp_path, monkeypatch):
    import oeh_policy.runtime as runtime_module
    runtime = close_runtime(tmp_path, None)

    def failed_digest(path):
        raise OSError('fixture inventory read failure')

    monkeypatch.setattr(runtime_module, 'file_digest', failed_digest)
    for reason in ('first-reason', 'later-reason'):
        with pytest.raises(OSError, match='inventory read failure'):
            await Runtime.close(runtime, reason)
    assert runtime.stmem.close.await_count == 1
    assert not (tmp_path / 'seal.json').exists()


@pytest.mark.asyncio
async def test_close_started_by_executing_task_finishes_after_its_unwind(tmp_path):
    import asyncio
    runtime = close_runtime(tmp_path, None)
    unwound = asyncio.Event()

    async def operation():
        try:
            await Runtime.close(runtime, 'executing-caller')
        finally:
            unwound.set()

    runtime.executing = asyncio.create_task(operation())
    await asyncio.wait_for(unwound.wait(), 1)
    await asyncio.wait_for(Runtime.close(runtime, 'endpoint-caller'), 1)
    assert runtime.executing.cancelled()
    assert (tmp_path / 'seal.json').exists()


@pytest.mark.asyncio
async def test_libero_close_ack_waits_for_runtime_cleanup_already_started(tmp_path):
    import asyncio
    from types import MethodType
    from oeh_policy.libero_server import LiberoService
    runtime = close_runtime(tmp_path, None)
    runtime.close = MethodType(Runtime.close, runtime)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed_worker_close():
        entered.set()
        await release.wait()

    runtime.stmem.close.side_effect = delayed_worker_close
    first = asyncio.create_task(runtime.close('first-reason'))
    await entered.wait()
    reply = asyncio.create_task(LiberoService.end_episode(SimpleNamespace(runtime=runtime), 'client_closed'))
    try:
        await asyncio.sleep(0)
        assert not reply.done(), 'close acknowledgment must wait for cleanup and seal'
    finally:
        release.set()
        await asyncio.gather(first, reply)
    assert reply.result() == {'type': 'oeh_close_ack'}
    assert (tmp_path / 'seal.json').exists()


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,close_during_generation', [('slow', False), ('fast', False), ('fast', True)])
async def test_nonreview_motion_cannot_offer_after_shutdown_starts(mode, close_during_generation):
    import asyncio
    from oeh_policy.runtime import MotionPlugin
    loop = asyncio.get_running_loop()
    ready, done = loop.create_future(), loop.create_future()
    done.set_result({'executed_steps': 1})
    runtime = SimpleNamespace(cfg={'mode': mode, 'max_chunk_steps': 1, 'model_id': 'synthetic', 'action_limits': {}},
        closed=not close_during_generation, active='slow' if mode == 'slow' else 'fast',
        executing=None, ready=ready, consumed=False, observation_id='o', observation={'state': {}},
        method=SimpleNamespace(check_intent=Mock(), primitives=Mock(return_value=[{'row': 1}]),
                               phase='grasp', target='object'),
        gate=SimpleNamespace(stopped=False, offer=Mock(return_value=done), deadline=time.monotonic()+10, stop=Mock()),
        emit=Mock(), backend_input_sha256='synthetic', decision_deadline=time.monotonic()+10,
        contract=SimpleNamespace(validate_action=lambda row, limits: row))

    def generate():
        if close_during_generation:
            runtime.closed = True
        return [{'row': 1}]

    runtime.backend = SimpleNamespace(get_action=generate)
    plugin = MotionPlugin.__new__(MotionPlugin)
    plugin.runtime, plugin.disposed = runtime, asyncio.Event()
    ctx = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=Mock(), trace_id='trace', exec_id='exec')
    params = {'mode': 'wait' if mode == 'slow' else 'vla', 'observation_id': 'o',
              'execute_steps': 1, 'phase': 'grasp', 'target': 'object'}
    try:
        with pytest.raises(RuntimeError, match='cancelled|expired|closed'):
            await plugin.act(params, ctx)
    finally:
        if ready.done() and not ready.cancelled():
            ready.exception()  # Consume the refusal sent to the synthetic waiting endpoint.
    runtime.gate.offer.assert_not_called()
