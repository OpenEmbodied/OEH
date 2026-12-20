import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy.context.image_refs import ImageReferences, PREFIX
from oeh_policy.context.operation_records import run_aux
from oeh_policy.teacher import TeacherBrain, TeacherFatal
from test_task_tree_runtime import make_runtime, packet, RecordingClient, seed_scene

IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRmkAAAAASUVORK5CYII='}


def test_token_diagnostics_do_not_download_missing_tokenizer(tmp_path, monkeypatch):
    import tiktoken.registry
    from oeh_policy.context.token_attribution import local_text_tokens
    monkeypatch.setattr(tiktoken.registry, 'ENCODINGS', {})
    monkeypatch.setenv('TIKTOKEN_CACHE_DIR', str(tmp_path))
    with pytest.raises(RuntimeError, match='cache unavailable'):
        local_text_tokens('must remain offline')


def test_image_reference_roundtrip_restart_and_integrity(tmp_path):
    images = ImageReferences(tmp_path)
    refs = images.symbolize([IMAGE, IMAGE])
    assert refs[0] == refs[1] and refs[0]['image_url'].startswith(PREFIX)
    assert 'base64' not in json.dumps(refs)
    assert len(images.entries) == 1
    reopened = ImageReferences(tmp_path)
    assert reopened.materialize(refs) == [IMAGE, IMAGE]
    assert refs[0]['image_url'].startswith(PREFIX)
    row = next(iter(reopened.entries.values()))
    (tmp_path / row['asset']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='match'):
        reopened.materialize(refs)


@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server', 'openai_chat', 'anthropic_messages', 'claude_code'])
def test_image_hydration_matches_original_transport_body(tmp_path, api):
    from oeh_policy.teacher import make_conversation, runtime_tool
    runtime = make_runtime(tmp_path, api=api)
    brain = TeacherBrain(runtime, client=RecordingClient())
    plain = make_conversation(brain.cfg, runtime.episode_id, brain.prompt, runtime_tool(runtime), 3)
    text = json.dumps({'request_id': 'r'})
    plain.add_packet(text, [IMAGE])
    brain.context_controller.append_packet(brain, text, [IMAGE])
    symbolic = brain.conversation.body()
    assert 'data:image/' not in json.dumps(symbolic)
    assert brain.context_controller.materialize(symbolic) == plain.body()


@pytest.fixture
def o200k_cache(monkeypatch):
    """token_attribution counts text only from a local o200k_base cache and never downloads in the task loop. A CI
    worker may have no cache (and must not download one), so this test counts text with a deterministic stand-in:
    it checks the attribution by module and round, not the tokenizer."""
    from oeh_policy.context import token_attribution
    monkeypatch.setattr(token_attribution, 'local_text_tokens',
                        lambda value: max(1, len(value if isinstance(value, str) else json.dumps(value, default=str)) // 4))


@pytest.mark.asyncio
@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
async def test_only_request_contains_pixels_and_tokens_are_by_module_and_round(tmp_path, api, o200k_cache):
    runtime = make_runtime(tmp_path, api=api)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    current, expected_images = seed_scene(runtime, packet())
    await brain.context_controller.add_observation(brain, current, [IMAGE])
    await brain._call(packet())
    assert 'base64,' not in json.dumps(brain.conversation.items)
    assert PREFIX in json.dumps(brain.conversation.items)
    assert expected_images[0]['image_url'] in json.dumps(client.bodies[0])
    first_items = copy.deepcopy(brain.conversation.items)
    await brain._call({**packet(), 'decision': 2})
    rounds = [row for kind, row in runtime.events if kind == 'context_module_tokens']
    assert [row['model_call'] for row in rounds] == [1, 2]
    assert rounds[0]['modules']['vision']['new_tokens_estimate'] > 0
    assert rounds[1]['modules']['vision']['new_tokens_estimate'] == 0
    for module, row in rounds[0]['modules'].items():
        assert rounds[1]['modules'][module]['previous_accumulated_tokens_estimate'] == row['accumulated_tokens_estimate']
    assert rounds[1]['modules']['task_llm']['new_tokens_estimate'] > 0
    assert not any(kind == 'teacher_context_reset' for kind, _ in runtime.events)
    assert brain.conversation.items[:len(first_items)] == first_items
    assert 'base64,' not in (tmp_path / 'teacher' / 'call-0001.json').read_text()


@pytest.mark.asyncio
async def test_missing_image_fails_before_model_call(tmp_path):
    runtime = make_runtime(tmp_path)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    current, expected_images = seed_scene(runtime, packet())
    await brain.context_controller.add_observation(brain, current, [IMAGE])
    registry = brain.context_controller.image_refs
    (registry.directory / next(iter(registry.entries.values()))['asset']).unlink()
    with pytest.raises(TeacherFatal, match='resolution'):
        await brain._call(packet())
    assert client.bodies == []


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['io', 'cancel'])
async def test_auxiliary_failure_signal_does_not_claim_rollback(failure):
    events = []
    brain = SimpleNamespace(runtime=SimpleNamespace(emit=lambda *args: events.append(args)))
    error = OSError('disk failed') if failure == 'io' else __import__('asyncio').CancelledError()
    with pytest.raises(type(error)):
        await run_aux(brain, packet(), 'operation-call', 'memory_update', AsyncMock(side_effect=error))
    outcome = events[-1][1]
    assert outcome['call_id'] == 'operation-call'
    assert outcome['status'] == ('exception' if failure == 'io' else 'cancelled_result_unknown')
    if failure == 'io':
        assert outcome['commit_status'] == 'unknown'


@pytest.mark.asyncio
async def test_committed_auxiliary_is_recorded_when_dependent_action_is_rejected(tmp_path):
    from test_task_tree_runtime import setup_brain, envelope, mutation
    from test_task_tree import prepare
    brain = setup_brain(tmp_path)
    bad = envelope(ops=mutation([prepare()]), binding={'node_id': 'task-0', 'revision': 1})
    bad['action']['mode'] = 'invalid-mode'
    good = envelope(binding={'node_id': 'task-0', 'revision': 1})
    brain._call = AsyncMock(side_effect=[{'call_id': 'one', 'arguments': json.dumps(bad)},
                                         {'call_id': 'two', 'arguments': json.dumps(good)}])
    await brain._decide(None, packet(), [])
    outcomes = [row for kind, row in brain.runtime.events if kind == 'task_operation']
    assert any(row['call_id'] == 'one' and row['operation'] == 'semmem_update' and row['status'] == 'returned' for row in outcomes)
    assert any(row['call_id'] == 'one' and row['operation'] == 'action' and row['status'] == 'rejected' for row in outcomes)
    assert brain.runtime.task_tree.revision == 1
    assert brain._propose.await_count == 1


def test_failed_tree_file_replace_preserves_last_committed_state(tmp_path, monkeypatch):
    from pathlib import Path
    from test_task_tree import tree, update, prepare
    t = tree(tmp_path)
    before, data = copy.deepcopy(t.state), t.path.read_bytes()
    original = Path.replace
    def fail(path, target):
        if target == t.path:
            raise OSError('explicit injected write failure')
        return original(path, target)
    monkeypatch.setattr(Path, 'replace', fail)
    with pytest.raises(OSError):
        update(t, prepare())
    assert t.state == before and t.path.read_bytes() == data
    assert not t.path.with_suffix('.tmp').exists()


@pytest.mark.asyncio
async def test_failed_working_set_does_not_change_controller_selection(tmp_path):
    from test_task_tree_runtime import setup_brain, envelope
    from test_task_tree import update, prepare
    brain = setup_brain(tmp_path)
    update(brain.runtime.task_tree, prepare())
    brain.working_set = {'phase': 'old', 'entity_ids': [], 'reason': 'previous'}
    before = copy.deepcopy(brain.working_set)
    brain.runtime.stmem.set_working_set = AsyncMock(side_effect=ValueError('explicit failure'))
    bad = envelope(binding={'node_id': 'task-0', 'revision': 1})
    bad['stmem_working_set'] = {'phase': 'new', 'entity_ids': [], 'reason': 'new selection'}
    good = envelope(binding={'node_id': 'task-0', 'revision': 1})
    brain._call = AsyncMock(side_effect=[{'call_id': 'failed-set', 'arguments': json.dumps(bad)},
                                         {'call_id': 'retry', 'arguments': json.dumps(good)}])
    await brain._decide(None, packet(), [])
    assert brain.working_set == before
    assert brain._propose.await_count == 1
