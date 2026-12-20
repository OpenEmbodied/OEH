"""Actual Context input comes from committed Memory, not runtime caches."""
import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from oeh_policy.context.data_fetcher import DataFetcher
from oeh_policy.context.data_fetcher import bind_decision
from oeh_policy.memory.facade import MemoryFacade
from oeh_policy.teacher import TeacherBrain
from oeh_policy.memory.task_tree_runtime import ensure_tree
from test_task_tree_runtime import make_runtime, packet, RecordingClient, text_packages, seed_scene
from test_task_tree import prepare, update


@pytest.mark.asyncio
async def test_fetch_is_read_only_and_preserves_public_decision_fields(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    current = {**packet(), 'candidate_id': 'candidate-original', 'student_proposal': {'rows': [1, 2]},
               'previous_result': {'status': 'executed'}, 'custom_public': {'keep': True}}
    runtime.memory.observe(current, {'state': {'left_ee_pose': [1, 2, 3], 'private_truth': 'secret'}})
    ensure_tree(runtime, current)
    runtime.observation = {'state': {'left_ee_pose': ['poison']}}
    runtime.stmem.last_context = {'entities': [{'entity_id': 'poison'}]}
    runtime.stmem.committed_context = {'snapshot_time': 1., 'entities': [{'entity_id': 'committed'}]}
    before = {str(p): p.read_bytes() for p in (tmp_path / 'fixture-memory').rglob('*') if p.is_file()}
    monkeypatch.setattr(Image, 'open', Mock(side_effect=AssertionError('fetch cannot decode')))
    monkeypatch.setattr(runtime.task_tree, 'context', Mock(side_effect=AssertionError('not live projection')))
    value = await DataFetcher(runtime).fetch('r')
    assert value['packet'] == {k: v for k, v in current.items() if k != 'spatial_context'}
    assert value['machine_state'] == {'left_ee_pose': [1, 2, 3]}
    assert value['spatial']['entities'][0]['entity_id'] == 'committed'
    assert value['modules']['state_registry']['version'] == 1
    assert value['modules']['semmem']['version'] == 0
    assert before == {str(p): p.read_bytes() for p in (tmp_path / 'fixture-memory').rglob('*') if p.is_file()}
    value['packet']['student_proposal']['rows'].append('mutated')
    assert runtime.memory.state_registry.latest()['framework']['student_proposal']['rows'] == [1, 2]


@pytest.mark.asyncio
async def test_actual_calls_ignore_poisoned_transport_and_refresh_committed_tree(tmp_path):
    runtime = make_runtime(tmp_path)
    current = {**packet(), 'student_proposal': {'rows': 7}, 'previous_result': {'executed_steps': 2}}
    runtime.memory.observe(current, {'state': {'left_ee_pose': [1, 2, 3]}})
    tree = ensure_tree(runtime, current)
    runtime.observation = {'state': {'left_ee_pose': ['poison']}}
    runtime.stmem.last_context = {'entities': [{'entity_id': 'poison'}]}
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    transport = {**current, 'student_proposal': {'rows': 'poison'}, 'previous_result': 'poison'}
    await brain._call(transport)
    state = text_packages(client.bodies[-1])[-1]['state_context']
    assert state['framework_context']['student_proposal'] == {'rows': 7}
    assert state['framework_context']['previous_result'] == {'executed_steps': 2}
    assert state['machine_state'] == {'left_ee_pose': [1, 2, 3]}
    update(tree, prepare())
    await brain._call(transport)
    latest = text_packages(client.bodies[-1])[-1]['semantic_context']
    assert latest['revision'] == 1 and latest['current_task']['is_leaf'] is True
    assert len(client.bodies) == 2


@pytest.mark.asyncio
async def test_unavailable_perception_does_not_erase_committed_snapshot(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.stmem.read_snapshot = AsyncMock(return_value={'status': 'ok', 'perception': 'unavailable',
        'availability': {'status': 'write_failed'}, 'snapshot': {'snapshot_time': 0., 'entities': []}})
    value = await DataFetcher(runtime).fetch('r')
    assert value['spatial']['snapshot_time'] == 0.
    assert value['modules']['stmem']['perception'] == 'unavailable'
    assert value['modules']['stmem']['availability']['status'] == 'write_failed'
    runtime.stmem.read_snapshot.return_value = {'status': 'not_observed', 'snapshot': None}
    assert (await DataFetcher(runtime).fetch('r'))['spatial']['status'] == 'unavailable'


@pytest.mark.asyncio
async def test_future_spatial_or_wrong_decision_is_not_mixed_into_turn(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.stmem.committed_context = {'snapshot_time': 2., 'entities': []}
    with pytest.raises(ValueError, match='newer'):
        await DataFetcher(runtime).fetch('r')
    with pytest.raises(ValueError, match='match requested'):
        await DataFetcher(runtime).fetch('different')
    record = runtime.memory.state_registry._snapshot
    record.pop('decision_snapshot_schema')
    with pytest.raises(ValueError, match='fresh observation'):
        await DataFetcher(runtime).fetch('r')


@pytest.mark.asyncio
async def test_waiting_and_auxiliary_rounds_use_decision_geometry_not_future_holds(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.stmem.committed_context = {'snapshot_time': 1., 'sample_index': 1,
        'entities': [{'entity_id': 'original', 'description': ''}]}
    await bind_decision(runtime, packet())
    fetcher = DataFetcher(runtime)
    # Annotation of the same observation is visible without becoming new geometry.
    runtime.stmem.committed_context['entities'][0]['description'] = 'confirmed block'
    assert (await fetcher.fetch('r'))['spatial']['entities'][0]['description'] == 'confirmed block'
    # The native loop advances while the model is thinking; a fresh fetch must
    # still support an auxiliary-only follow-up on the original decision.
    runtime.stmem.committed_context = {'snapshot_time': 2., 'sample_index': 2,
        'entities': [{'entity_id': 'future'}]}
    value = await fetcher.fetch('r')
    assert value['spatial']['snapshot_time'] == 1.
    assert value['spatial']['entities'][0]['entity_id'] == 'original'
    assert value['spatial']['entities'][0]['description'] == 'confirmed block'
    assert runtime.stmem.committed_context['snapshot_time'] == 2.
    new = {**packet(), 'request_id': 'r2', 'sim_time_s': 2.}
    runtime.memory.observe(new, {})
    await bind_decision(runtime, new)
    assert (await fetcher.fetch('r2'))['spatial']['entities'][0]['entity_id'] == 'future'


@pytest.mark.asyncio
async def test_decision_changed_while_reading_modules_is_rejected(tmp_path):
    runtime = make_runtime(tmp_path)
    async def advancing_snapshot():
        runtime.memory.observe({**packet(), 'request_id': 'r2'}, {})
        return {'status': 'ok', 'snapshot': {'snapshot_time': 1.}}
    runtime.stmem.read_snapshot = advancing_snapshot
    with pytest.raises(ValueError, match='decision changed'):
        await DataFetcher(runtime).fetch('r')


@pytest.mark.asyncio
async def test_context_failure_is_not_counted_as_a_provider_call_or_usage(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.review.packet = packet()
    runtime.review.failed = {}
    runtime.review.give_up = lambda rid, reason: runtime.review.failed.update({rid: reason})
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    brain.context_controller.prepare_turn = AsyncMock(side_effect=ValueError('snapshot failure'))
    from types import SimpleNamespace
    await brain.on_turn(SimpleNamespace(done=AsyncMock()))
    assert brain.calls == 0 and not client.bodies
    assert brain.summary()['framework_failures'] == 1
    assert runtime.review.failed['r'] == 'ValueError'
    assert not any(k in {'model_call', 'usage'} for k, _ in runtime.events)


def test_failed_memory_decision_stops_instead_of_repeating_holds():
    from types import SimpleNamespace
    from oeh_policy.runtime import Runtime
    runtime = SimpleNamespace(cfg={'stmem': {'enabled': True}}, llm_budget=None,
        review=SimpleNamespace(packet={'request_id': 'r'}, failed={'r': 'ValueError'}, fatal=None),
        gate=SimpleNamespace(stop=Mock()), emit=Mock())
    with pytest.raises(RuntimeError, match='memory decision failed'):
        Runtime._review_fatal_check(runtime)
    runtime.gate.stop.assert_called_once_with('teacher_fatal')
    assert runtime.review.fatal_error['code'] == 'memory_decision_failed'


@pytest.mark.asyncio
async def test_recovery_uses_memory_frame_and_missing_is_explicit(tmp_path):
    runtime = make_runtime(tmp_path)
    current, _ = seed_scene(runtime, packet(), count=3)
    runtime.review.images = [{'type': 'input_image', 'image_url': 'poison'}]
    ensure_tree(runtime, current)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    assert 'poison' not in json.dumps(client.bodies[-1])
    recovery = text_packages(client.bodies[-1])[-1]
    assert recovery['stmem_scene_frame']['frame_id'] == current['scene_frame']['frame_id']
    (tmp_path / 'fixture-images' / 'original.png').unlink()
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    recovery = text_packages(client.bodies[-1])[-1]
    assert len(recovery['stmem_scene_frame']['missing_images']) == 3
    assert recovery['stmem_scene_frame']['images'] == []


@pytest.mark.asyncio
async def test_referenced_frame_missing_manifest_is_explicit(tmp_path):
    runtime = make_runtime(tmp_path)
    current, _ = seed_scene(runtime, packet())
    runtime.stmem.read_scene_frame.return_value = {'status': 'not_observed', 'snapshot': None}
    with pytest.raises(ValueError, match='scene frame is unavailable'):
        await DataFetcher(runtime).fetch(current['request_id'])


@pytest.mark.asyncio
async def test_failed_supplemental_archive_reaches_next_model_without_changing_authority(tmp_path):
    runtime = make_runtime(tmp_path)
    current = {**packet(), 'candidate_id': 'kernel-candidate',
               'student_proposal': {'rows': [7]}, 'previous_result': {'executed_steps': 2}}
    runtime.memory.observe(current, {})
    archive = runtime.memory.action_history
    archive.record('candidate', request_id='older', time_s=0., candidate_id='old-archive')
    archive.path = tmp_path  # Opening a directory as a file fails; kernel decision is unaffected.
    with pytest.raises(OSError):
        archive.record('receipt', request_id='r', time_s=1., result={'executed_steps': 2})
    runtime.stmem.read_snapshot = AsyncMock(return_value={'status': 'ok',
        'availability': {'status': 'write_failed', 'error_type': 'OSError', 'commit_status': 'unknown'},
        'snapshot': {'snapshot_time': 0., 'entities': []}})
    runtime.stmem.read_scene_frame.return_value = {'status': 'not_observed', 'snapshot': None,
        'availability': {'status': 'write_failed', 'operations': {
            'capture': {'status': 'available'},
            'link_entities': {'status': 'write_failed', 'error_type': 'OSError', 'commit_status': 'unknown'}}}}
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain._call(current)
    package = text_packages(client.bodies[-1])[-1]
    status = package['memory_status']['modules']
    assert status['action_history']['availability']['status'] == 'write_failed'
    assert status['action_history']['availability']['error_type'] == 'IsADirectoryError'
    assert status['action_history']['source'] == 'action_history'
    assert status['action_history']['version'] == 0 and status['action_history']['time_s'] == 0.
    assert status['stmem']['availability']['commit_status'] == 'unknown'
    assert status['scene_frames']['availability']['operations']['link_entities']['status'] == 'write_failed'
    state = package['state_context']['framework_context']
    assert state['student_proposal'] == {'rows': [7]}
    assert state['previous_result'] == {'executed_steps': 2}
    assert state['candidate_id'] == 'kernel-candidate'
    assert 'old-archive' not in json.dumps(package)  # No duplicate ActionHistory payload.
    assert 'retry authorization' in package['memory_status']['scope']
    runtime.stmem.read_scene_frame.assert_awaited_with(frame_id=None, now=1., metadata_only=True)


@pytest.mark.asyncio
async def test_successful_empty_archives_do_not_add_memory_status(tmp_path):
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain._call(packet())
    assert all('memory_status' not in row for row in text_packages(client.bodies[-1]))
