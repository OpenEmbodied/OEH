"""Actual call delivery across the state/memory boundary; no live model or simulator."""
import copy
import json
from unittest.mock import Mock

import pytest

from oeh_policy.context_controller import BaseContextController
from oeh_policy.state_context import model_context as state_context
from oeh_policy.context_views import scene_frame_model_view
from oeh_policy.teacher import TeacherBrain, TeacherUnavailable
from oeh_policy.task_tree_runtime import ensure_tree
from test_task_tree_runtime import make_runtime, packet, RecordingClient, text_packages, seed_scene


@pytest.mark.asyncio
async def test_base_no_reset_or_prune_is_independent_of_spatial_worker(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.stmem = None
    runtime.cfg['review']['teacher']['context_reset_every'] = 1
    ensure_tree(runtime, packet())
    client = RecordingClient()
    client.reset_context = Mock(side_effect=AssertionError('base cannot reset'))
    brain = TeacherBrain(runtime, client=client)
    conversation = brain.conversation
    conversation.prune = Mock(side_effect=AssertionError('base cannot prune'))
    real_create = client.create
    def create(body):
        result = real_create(body)
        runtime.review.closed = lambda _: True
        return result
    client.create = create
    await brain._decide(None, packet(), [])
    assert brain.context_controller.policy == 'base-policy'
    assert brain.conversation is conversation
    client.reset_context.assert_not_called()
    conversation.prune.assert_not_called()
    assert not any(name == 'teacher_context_reset' for name, _ in runtime.events)


@pytest.mark.asyncio
@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('budget', [False, True])
@pytest.mark.parametrize('semmem', [False, True])
async def test_recovery_restores_saved_task_background_in_actual_input(tmp_path, api, bounded, budget, semmem):
    from oeh_policy.memory.episode_memory import EpisodeMemory
    from oeh_policy.teacher import make_conversation

    runtime = make_runtime(tmp_path, api=api, bounded=bounded, budget=budget)
    if not semmem:
        runtime.cfg.pop('semmem')
    runtime.memory = EpisodeMemory(tmp_path / 'memory')
    first = packet()
    first['task_context'] = {'process': 'unique public task background', 'requires_arm_return': False}
    runtime.memory.observe(first, {})
    if semmem:
        ensure_tree(runtime, first)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain._call(first)

    # Lose all transport-local history; reopen the persisted source as on restart.
    runtime.memory = EpisodeMemory(tmp_path / 'memory')
    brain.conversation = make_conversation(brain.cfg, runtime.episode_id, brain.prompt, brain.tool, brain.views)
    brain.context_controller.requires_recovery = True
    later = packet()
    original = copy.deepcopy(later)
    await brain._call(later)
    body = client.bodies[-1]
    packages = text_packages(body) if api == 'openai_responses' else [
        json.loads(item['text']) for item in body['input'] if item.get('type') == 'text']
    recovery = next(item for item in packages if 'context_recovery' in item)
    assert recovery['state_context']['framework_context']['task_context'] == first['task_context']
    assert later == original  # Reconstruction never rewrites the observation packet.
    assert runtime.memory.task_desc.get()['task_context'] == first['task_context']
    assert len(client.bodies) == 2  # Recovery introduces no helper call.


@pytest.mark.parametrize('recover', [False, True])
@pytest.mark.parametrize('current', [None, {'process': 'new public background'}])
async def test_saved_background_only_fills_missing_recovery_field(tmp_path, recover, current):
    from oeh_policy.memory.episode_memory import EpisodeMemory

    runtime = make_runtime(tmp_path)
    runtime.cfg.pop('semmem')
    runtime.memory = EpisodeMemory(tmp_path / 'memory')
    runtime.memory.observe({**packet(), 'task_context': {'process': 'saved'}}, {})
    brain = TeacherBrain(runtime, client=RecordingClient())
    brain.context_controller.requires_recovery = recover
    value = packet()
    if current is not None:
        value['task_context'] = current
    runtime.memory.observe(value, {})
    await brain.context_controller.prepare_turn(brain, value)
    state = text_packages(brain.conversation.body())[-1]['state_context']['framework_context']
    expected = current if current is not None else {'process': 'saved'} if recover else None
    assert state.get('task_context') == expected


async def test_recovery_without_saved_background_does_not_invent_it(tmp_path):
    from oeh_policy.memory.episode_memory import EpisodeMemory

    runtime = make_runtime(tmp_path)
    runtime.cfg.pop('semmem')
    runtime.memory = EpisodeMemory(tmp_path / 'memory')
    runtime.memory.observe(packet(), {})
    brain = TeacherBrain(runtime, client=RecordingClient())
    brain.context_controller.requires_recovery = True
    await brain.context_controller.prepare_turn(brain, packet())
    state = text_packages(brain.conversation.body())[-1]['state_context']['framework_context']
    assert 'task_context' not in state


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded', [False, True])
async def test_state_without_semmem_and_persistent_history_never_resets(tmp_path, bounded):
    runtime = make_runtime(tmp_path, bounded=bounded)
    runtime.cfg.pop('semmem')
    runtime.cfg['review']['teacher']['context_reset_every'] = 1
    p = packet()
    p.update(instruction='original goal', counters={'executed_steps': 3}, remaining_steps=17,
             student_proposal={'rows': 5, 'table': [[i, .123456789] for i in range(5)]},
             previous_result={'executed_steps': 2}, custom_public={'keep': 'source'},
             scene_frame={'frame_id': 'frame', 'images': []})
    p, _ = seed_scene(runtime, p, empty=True)
    original = copy.deepcopy(p)
    runtime.memory.observe(p, {})
    closed = False
    runtime.review.closed = lambda _: closed
    client = RecordingClient()
    client.reset_context = Mock(side_effect=AssertionError('base controller must not reset'))
    real_create = client.create
    def create(body):
        nonlocal closed
        result = real_create(body)
        closed = True
        return result
    client.create = create
    brain = TeacherBrain(runtime, client=client)
    conversation = brain.conversation
    conversation.prune = Mock(side_effect=AssertionError('memory history must not be pruned'))
    for _ in range(2):
        closed = False
        await brain._decide(None, p, [])
    assert brain.context_controller.policy == 'base-policy'
    assert brain.conversation is conversation
    assert len(client.bodies) == 2
    client.reset_context.assert_not_called()
    packages = text_packages(client.bodies[-1])
    states = [v['state_context'] for v in packages if 'state_context' in v]
    assert len(states) == 2
    assert not any('semantic_context' in v for v in packages)
    assert states[-1] == state_context(runtime, p, machine_state={})
    assert states[-1]['framework_context']['custom_public'] == {'keep': 'source'}
    observations = [v for v in packages if 'request_id' in v]
    assert len(observations) == 2
    assert all('student_proposal' not in v and 'instruction' not in v for v in observations)
    assert all(v['stmem_scene_frame'] == scene_frame_model_view(p['scene_frame']) for v in observations)
    assert p == original


@pytest.mark.asyncio
async def test_query_update_replies_and_images_arrive_once_on_next_call(tmp_path):
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    image = {'type': 'input_image', 'image_url': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRmkAAAAASUVORK5CYII='}
    replies = [({'memory_query_response': {'query_id': 'q', 'result': {'status': 'ok'}}}, [image]),
               ({'memory_update_response': {'status': 'stored', 'verified': False}}, []),
               ({'semmem_update_response': {'revision': 0}}, [])]
    brain.memory_replies = copy.deepcopy(replies)
    await brain._call(packet())
    packages = text_packages(client.bodies[-1])
    assert packages[:3] == [response for response, _ in replies]
    assert set(packages[-1]) == {'state_context', 'semantic_context'}
    assert client.bodies[-1]['input'][1]['content'][1] == image
    assert brain.context_controller.replies == []
    assert len(client.bodies) == 1
    await brain._call(packet())
    packages = text_packages(client.bodies[-1])
    assert sum('memory_query_response' in v for v in packages) == 1
    assert sum('memory_update_response' in v for v in packages) == 1
    assert 'partial_tree' not in packages[-1]['semantic_context']


@pytest.mark.asyncio
@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
@pytest.mark.parametrize('failure', ['input_limit', 'transport'])
async def test_failed_delivery_retains_reply_and_does_not_ack_tree_revision(tmp_path, api, failure):
    runtime = make_runtime(tmp_path, api=api)
    ensure_tree(runtime, packet())
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    brain.memory_replies = [({'memory_query_response': {'query_id': 'keep', 'result': {'value': 42}}}, [])]
    brain.context_controller.requires_recovery = True
    if failure == 'input_limit':
        brain.cfg['max_input_chars'] = 1
    else:
        real_create = client.create
        fail_once = True
        def create(body):
            nonlocal fail_once
            if fail_once:
                fail_once = False
                raise TeacherUnavailable('fixture transport timeout')
            return real_create(body)
        client.create = create
    with pytest.raises(TeacherUnavailable):
        await brain._call(packet())
    assert client.bodies == []
    assert brain.context_controller.requires_recovery
    assert runtime.context_recovery_pending
    assert brain.context_controller.delivered_revision is None
    assert any('memory_query_response' in str(v) for v in brain.conversation.items)
    brain.cfg['max_input_chars'] = None
    await brain._call(packet())
    assert brain.context_controller.delivered_revision == 0
    assert not brain.context_controller.requires_recovery
    assert not runtime.context_recovery_pending
    body = client.bodies[0]
    parts = text_packages(body) if api == 'openai_responses' else [
        json.loads(v['text']) for v in body['input'] if v.get('type') == 'text']
    assert sum('memory_query_response' in v for v in parts) == 1
    assert 'partial_tree' in parts[-1]['semantic_context']


def test_state_adapter_does_not_consult_semantic_memory(tmp_path):
    runtime = make_runtime(tmp_path)
    p = packet()
    expected = state_context(runtime, p)
    runtime.task_tree = object()  # No state adapter access to plan state or tree methods.
    runtime.cfg['semmem'] = {'policy': 'base-policy'}
    assert state_context(runtime, p) == expected
    assert not {'policy', 'evidence', 'current_node', 'partial_tree'} & expected.keys()
    assert BaseContextController.policy == 'base-policy'


@pytest.mark.asyncio
async def test_restored_tree_supplies_full_recovery_and_retains_public_taskspec(tmp_path):
    runtime = make_runtime(tmp_path)
    p = packet()
    p['task_spec'] = {'id': 'public', 'source_pin': 'source', 'protocol': 'public rules'}
    t = ensure_tree(runtime, p)
    runtime.task_tree = None
    restored = ensure_tree(runtime, p)
    assert restored.restored
    omitted_spec_packet = packet()
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain._call(omitted_spec_packet)
    package = text_packages(client.bodies[-1])[-1]
    assert package['semantic_context']['TaskTree'] == t.model_tree_rows()
    assert package['semantic_context']['TaskQueues'] == t.model_queue_rows()
    assert package['state_context']['framework_context']['task_spec'] == p['task_spec']
    assert 'task_spec' not in omitted_spec_packet


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [None, 'base-policy', 'hierarchical-policy'])
async def test_compaction_rehydrates_unchanged_entities_images_and_optional_tree(tmp_path, policy):
    from unittest.mock import AsyncMock
    from test_task_tree_runtime import envelope
    from test_task_tree import update, prepare
    runtime = make_runtime(tmp_path)
    if policy is None:
        runtime.cfg.pop('semmem')
    else:
        runtime.cfg['semmem'] = {'policy': policy}
    t = ensure_tree(runtime, packet())
    if t: update(t, prepare())
    runtime.stmem.committed_context = {'snapshot_time': 1., 'entities': [
        {'entity_id': 'blue', 'label': 'blue block', 'description': 'blue block', 'box': {}}]}
    image = {'type': 'input_image', 'image_url': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRmkAAAAASUVORK5CYII='}
    current, saved_images = seed_scene(runtime, packet(), count=3)
    runtime.review.images = [image] * 3  # Poisoned transport-local cache is not the Memory image source.
    binding = {'node_id': t.current_id, 'revision': t.revision} if t else None
    motion = envelope(binding=binding)
    output = lambda cid: [{'type': 'function_call', 'call_id': cid, 'name': 'robodojo_execute', 'arguments': json.dumps(motion)}]
    client = RecordingClient([
        {'codex': {'thread_id': 'one', 'native_items': [{'item': 'contextCompaction'}]}, 'output': output('lost')},
        {'codex': {'thread_id': 'one', 'native_items': []}, 'output': output('accepted')}])
    brain = TeacherBrain(runtime, client=client)
    async def propose(*args): runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    await brain._decide(None, current, runtime.review.images)
    assert brain.calls == 2 and brain._propose.await_count == 1
    packages = text_packages(client.bodies[-1])
    notifications = [p['stmem_notification'] for p in packages if 'stmem_notification' in p]
    assert len(notifications) == 2 and notifications[0] == notifications[1]
    assert notifications[-1]['entities'][0]['entity_id'] == 'blue'
    assert 'state_context' in packages[-1]
    assert packages[-1]['context_recovery']['previous_response_not_executed'] is True
    assert sum(part['type'] == 'input_image' for part in client.bodies[-1]['input'][-1]['content']) == 3
    if t:
        assert 'TaskTree' in packages[-1]['semantic_context'] and 'TaskQueues' in packages[-1]['semantic_context']
    elif policy:
        assert 'TaskTree' not in packages[-1]['semantic_context']
    else:
        assert 'semantic_context' not in packages[-1]
    assert len([e for e in runtime.events if e[0] == 'context_recovery_delivered']) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [None, 'base-policy', 'hierarchical-policy'])
async def test_repeated_compaction_never_executes_action_and_stops_at_retry_bound(tmp_path, policy):
    from unittest.mock import AsyncMock
    runtime = make_runtime(tmp_path)
    if policy is None: runtime.cfg.pop('semmem')
    else: runtime.cfg['semmem'] = {'policy': policy}
    t = ensure_tree(runtime, packet())
    runtime.cfg['review']['teacher']['max_invalid'] = 2
    client = RecordingClient([{'codex': {'thread_id': 'one', 'native_items': [{'item': 'contextCompaction'}]}}] * 2)
    brain = TeacherBrain(runtime, client=client)
    brain._propose = AsyncMock()
    from oeh_policy.teacher import TeacherFatal
    with pytest.raises(TeacherFatal, match='repeated context loss') as caught:
        await brain._decide(None, packet(), [])
    assert brain.calls == 2
    brain._propose.assert_not_awaited()
    assert caught.value.errors[-1]['code'] == 'context_recovery_exhausted'
    assert runtime.context_recovery_pending
    if t: assert 'TaskTree' in text_packages(client.bodies[-1])[-1]['semantic_context']
