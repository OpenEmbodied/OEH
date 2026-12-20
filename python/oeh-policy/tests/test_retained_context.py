"""Thread-local definitions must remain resolvable through updates and real resets."""
import json
from types import SimpleNamespace

import pytest

from oeh_policy.context.retained_context import static_text, recent_interaction
from test_stage_reset_policy import setup, ready, control


def resolve(value, definitions):
    if isinstance(value, list):
        return [resolve(v, definitions) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {'context_static_ref'}:
        return definitions[value['context_static_ref']]['value']
    return {k: resolve(v, definitions) for k, v in value.items() if k != 'context_static_definitions'}


def test_fixed_task_once_changed_task_versioned_and_new_thread_self_contained():
    conversation = SimpleNamespace()
    first = {'state_context': {'framework_context': {'instruction': 'put red in tray',
             'task_spec': {'id': 'public-1'}, 'current_eef': [1, 2, 3]}}}
    a = json.loads(static_text(conversation, json.dumps(first)))
    b = json.loads(static_text(conversation, json.dumps(first)))
    assert 'context_static_definitions' in a and 'context_static_definitions' not in b
    assert resolve(a, conversation._context_static_definitions) == first
    assert resolve(b, conversation._context_static_definitions) == first
    changed = {'instruction': 'put blue in tray', 'task_spec': None}
    c = json.loads(static_text(conversation, json.dumps(changed)))
    assert resolve(c, conversation._context_static_definitions) == changed
    fresh = SimpleNamespace()
    d = json.loads(static_text(fresh, json.dumps(first)))
    assert resolve(d, d['context_static_definitions']) == first


def test_historical_decision_keeps_assessment_query_result_not_unexecuted_arrays():
    recent = {'call_id': 'c', 'records': [
        {'kind': 'model_output', 'sim_time_s': 2., 'payload': {'output': [
            {'type': 'function_call', 'arguments': json.dumps({
             'action': {'request_id': 'evaluated-request', 'assessment': {'execution_status': 'uncertain'},
                        'mode': 'eef', 'reason': 'observe contact', 'eef': {'never_execute': [9]}}})}]}},
        {'kind': 'visible_envelope', 'payload': {'envelope': {'duplicate': True}}},
        {'kind': 'operation_requested', 'payload': {'operation': 'action', 'inputs': {'proposed_rows': [9]}}},
        {'kind': 'operation_returned', 'payload': {'operation': 'memory_query', 'result': {'frame_id': 'f2'}}}]}
    projected = recent_interaction(recent)
    text = json.dumps(projected)
    assert 'uncertain' in text and 'observe contact' in text and 'f2' in text
    assert 'evaluated-request' in text
    assert 'never_execute' not in text and 'proposed_rows' not in text and 'duplicate' not in text
    assert len(recent['records']) == 4  # archive input is not modified


def test_invalid_historical_arguments_do_not_prevent_reset_projection():
    projected = recent_interaction({'records': [{'kind': 'model_output', 'payload_sha256': 'original',
        'payload': {'output': [{'type': 'function_call', 'call_id': 'invalid-old-call', 'arguments': '{bad'}]}}]})
    row = projected['records'][0]
    claim = row['payload']['public_decision_claims'][0]
    assert claim['historical_parse_error'] == 'invalid_function_arguments'
    assert claim['not_execution_evidence'] is True
    assert 'original archived' in row['payload_projection']['hash_scope']


@pytest.mark.asyncio
async def test_actual_initial_ordinary_and_reset_wire_definitions_and_retention(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    await brain._call(p)
    assert c.stage_context_retention['scope'].startswith('separate retained islands')
    assert 'pinned_initial_interactions' not in json.dumps(client.bodies)
    for body in [client.bodies[0], client.bodies[-1]]:
        definitions = {}
        for item in body['input']:
            if 'text' not in item:
                continue
            try:
                parsed = json.loads(item['text'])
            except ValueError:
                continue
            definitions.update(parsed.get('context_static_definitions', {}))
            resolve(parsed, definitions)  # no reference to an old thread is allowed
        assert any(d['field'] == 'instruction' for d in definitions.values())
    assert 'context_retention' in json.dumps(client.bodies[-1])
