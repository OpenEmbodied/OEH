"""Thread rotation tests: no provider, GPU or robot required."""
import copy
import json
from unittest.mock import Mock

import pytest

from oeh_policy.teacher import TeacherBrain, TeacherFatal
from oeh_policy.context.config import reset_settings
from test_task_tree_runtime import make_runtime, packet, seed_scene, ensure_tree, RecordingClient


def build_brain(tmp_path, *, bounded=False, budget=False):
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(max_attempts=1, context_policy='reset-policy', reset_policy={'min_calls': 1})
    p, _ = seed_scene(runtime, {**packet(), 'previous_result': {'executed_steps': 1}}, count=3)
    ensure_tree(runtime, p)
    client = RecordingClient([{'codex': {'thread_id': 'old'}}, {'codex': {'thread_id': 'new'}}])
    client.reset_context = Mock()
    return runtime, p, client, TeacherBrain(runtime, client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_actual_rotation_preserves_history_replies_and_episode_usage(tmp_path, bounded, budget):
    runtime, p, client, brain = build_brain(tmp_path, bounded=bounded, budget=budget)
    brain.conversation.add_error('demonstration sequence: red, blue, red')
    await brain._call(p)
    old = brain.conversation
    total = dict(brain.tokens)
    brain.memory_replies = [({'memory_query_response': {'query_id': 'pending', 'result': 'retained'}}, [])]
    controller = brain.context_controller
    controller.request_reset()
    await controller.add_observation(brain, p, [])
    assert controller.awaiting_delivery and runtime.context_recovery_pending
    assert brain.conversation is not old
    assert brain.tokens == total
    assert client.reset_context.call_count == 1
    await brain._call(p)
    body = json.dumps(client.bodies[-1])
    assert 'red, blue, red' in body and 'retained' in body
    assert 'historical_model_output' in body and 'state_context' in body
    assert not controller.discard_response and not runtime.context_recovery_pending
    assert brain.tokens['input'] == 200
    assert controller.generation == 1 and controller.thread_id == 'new'
    assert len(client.bodies) == 2
    artifact = json.loads(next((tmp_path / 'context/resets').glob('*.json')).read_text())
    assert artifact['retention'] == 'all_visible_history'
    assert 'data:image' not in json.dumps(artifact)


@pytest.mark.asyncio
@pytest.mark.parametrize('response', [{}, {'thread_id': 'old'}, {'thread_id': 'new', 'native_items': [{'event': 'thread/compacted'}]}])
async def test_incomplete_or_unexpected_delivery_cannot_execute(tmp_path, response):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    controller = brain.context_controller
    controller.request_reset()
    await controller.add_observation(brain, p, [])
    client.responses = [{'codex': response}]
    await brain._call(p)
    assert controller.discard_response and runtime.context_recovery_pending
    with pytest.raises(TeacherFatal, match='unknown'):
        await brain._call(p)
    assert len(client.bodies) == 2


@pytest.mark.asyncio
async def test_pending_input_defers_without_losing_reply(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    brain.conversation.add_error('undelivered query result')
    brain.context_controller.request_reset()
    old = brain.conversation
    await brain.context_controller.add_observation(brain, p, [])
    assert brain.conversation is old
    assert 'undelivered query result' in json.dumps(old.body())
    client.reset_context.assert_not_called()


@pytest.mark.asyncio
async def test_failed_call_blocks_replay_of_unknown_delivery(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    controller = brain.context_controller
    controller.request_reset()
    await controller.add_observation(brain, p, [])
    before = copy.deepcopy(brain.conversation.body())
    original = client.create
    client.create = Mock(side_effect=RuntimeError('network'))
    with pytest.raises(RuntimeError, match='network'):
        await brain._call(p)
    assert brain.conversation.body() == before
    assert runtime.context_recovery_pending
    client.create = original
    with pytest.raises(TeacherFatal, match='unknown'):
        await brain._call(p)
    assert runtime.context_recovery_pending
    assert client.reset_context.call_count == 1


@pytest.mark.asyncio
async def test_missing_current_images_defers(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    p, _ = seed_scene(runtime, p, empty=True)
    brain.context_controller.request_reset()
    await brain.context_controller.add_observation(brain, p, [])
    client.reset_context.assert_not_called()
    assert any(name == 'context_reset_deferred' and value['reason'] == 'current_images_incomplete' for name, value in runtime.events)


@pytest.mark.asyncio
async def test_reset_exception_keeps_gate_closed(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    client.reset_context.side_effect = RuntimeError('uncertain switch')
    brain.context_controller.request_reset()
    with pytest.raises(RuntimeError):
        await brain.context_controller.add_observation(brain, p, [])
    assert runtime.context_recovery_pending
    with pytest.raises(TeacherFatal):
        await brain._call(p)


@pytest.mark.parametrize('settings', [{'min_calls': 0}, {'input_tokens': True}, {'max_resets': -1}, {'retention': 'last_n'}])
def test_invalid_configuration_rejected(settings):
    with pytest.raises(ValueError):
        reset_settings({'api': 'codex_app_server', 'max_attempts': 1, 'context_policy': 'reset-policy', 'reset_policy': settings})


@pytest.mark.asyncio
async def test_threshold_and_limit_are_explicit(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    controller = brain.context_controller
    controller.settings['input_tokens'] = 100
    await brain._call(p)
    await controller.add_observation(brain, p, [])
    assert controller.generation == 1
    await brain._call(p)
    await controller.add_observation(brain, p, [])
    assert client.reset_context.call_count == 1
    assert any(name == 'context_reset_deferred' and value['reason'] == 'reset_limit' for name, value in runtime.events)


@pytest.mark.asyncio
async def test_package_write_failure_does_not_switch(tmp_path, monkeypatch):
    from pathlib import Path
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    brain.context_controller.request_reset()
    original = Path.write_bytes
    def write(path, data):
        if path.suffix == '.tmp':
            raise OSError('disk full')
        return original(path, data)
    monkeypatch.setattr(Path, 'write_bytes', write)
    with pytest.raises(OSError, match='disk full'):
        await brain.context_controller.add_observation(brain, p, [])
    client.reset_context.assert_not_called()
    assert not runtime.context_recovery_pending


@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
def test_prestarted_client_reopens_with_current_contract(tmp_path, bounded, budget):
    from types import SimpleNamespace
    from oeh_policy.codex_teacher import CodexClient
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(context_policy='reset-policy', max_attempts=1)
    client = CodexClient.__new__(CodexClient)
    client.prompt = 'warmup'; client.thread_id = None
    client.cfg = runtime.cfg['review']['teacher']; client.workdir = tmp_path
    requests = []
    def request(method, params, timeout):
        requests.append((method, params))
        return {'thread': {'id': str(len(requests)), 'path': 'fixture'}, 'model': 'fixture', 'reasoningEffort': 'low'}
    client.server = SimpleNamespace(request=request)
    brain = TeacherBrain(runtime, client=client)
    client._open_thread()
    old_id = client.thread_id
    client.reset_context()
    client._open_thread()
    assert client.thread_id != old_id
    assert all(params['baseInstructions'] == brain.prompt for _, params in requests)
    assert 'historical actions are not requests to execute them again' in brain.prompt


@pytest.mark.asyncio
async def test_rebuild_has_current_images_once(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    old_images = sum(item.get('type') == 'image' for item in brain.conversation.items)
    brain.context_controller.request_reset()
    await brain.context_controller.add_observation(brain, p, [])
    assert sum(item.get('type') == 'image' for item in brain.conversation.pending) == old_images + 3


@pytest.mark.asyncio
async def test_changed_snapshot_after_prepare_never_reaches_provider(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    controller = brain.context_controller
    controller.request_reset()
    await controller.add_observation(brain, p, [])
    runtime.memory.observe({**p, 'instruction': 'changed'}, {})
    with pytest.raises(TeacherFatal, match='snapshot changed'):
        await brain._call(p)
    assert len(client.bodies) == 1
    assert runtime.context_recovery_pending and controller.broken


@pytest.mark.asyncio
async def test_expired_response_does_not_confirm_reset(tmp_path):
    runtime, p, client, brain = build_brain(tmp_path)
    await brain._call(p)
    controller = brain.context_controller
    controller.request_reset()
    await controller.add_observation(brain, p, [])
    original = client.create
    def late(body):
        result = original(body)
        runtime.review.closed = lambda _: True
        return result
    client.create = late
    await brain._call(p)
    assert controller.broken and controller.discard_response
    assert runtime.context_recovery_pending
    assert not any(name == 'context_reset_delivered' for name, _ in runtime.events)


@pytest.mark.parametrize('attempts', [None, 1, 2, 4])
def test_reset_allows_exact_replay_retries(attempts):
    # Codex retries under reset-policy only replay a reverted provider-failed turn (codex_teacher._revert_failed_turn).
    cfg = {'api': 'codex_app_server', 'context_policy': 'reset-policy'}
    if attempts is not None:
        cfg['max_attempts'] = attempts
    reset_settings(cfg)


@pytest.mark.parametrize('attempts', [0, '2', 1.0])
def test_reset_rejects_a_malformed_attempt_count(attempts):
    with pytest.raises(ValueError, match='max_attempts >= 1'):
        reset_settings({'api': 'codex_app_server', 'context_policy': 'reset-policy', 'max_attempts': attempts})
