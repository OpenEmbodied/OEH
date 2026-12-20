"""Display projections may omit request no-ops, never audit or returned evidence."""
import json

import pytest

from oeh_policy.context.retained_context import decision_projection, recent_interaction
from oeh_policy.context.interaction_records import encoded


def annotation(**changes):
    return {'entity_id': 'e1', 'observation_id': 'obs1', 'label': None,
            'description': None, 'completeness': None, **changes}


def test_pure_display_projection_preserves_clear_and_actual_action_without_touching_audit():
    decision = {'action': {'mode': 'eef', 'steps': 1, 'eef': {'position': [0, 0, 0]}},
                'stmem_working_set': {'phase': '', 'entity_ids': [], 'reason': 'clear'},
                'memory_update': {'update_id': 'u', 'annotations': [annotation(), annotation(label='red')]},
                'memory_query': [], 'semmem_update': None, 'task_binding': None}
    before = encoded(decision)
    projected = decision_projection(decision)
    assert projected['action'] == decision['action']
    assert projected['stmem_working_set']['entity_ids'] == []
    assert projected['memory_update'] == {'update_id': 'u', 'annotations': [
        {'entity_id': 'e1', 'observation_id': 'obs1', 'label': 'red'}]}
    assert all(k not in projected for k in ('memory_query', 'semmem_update', 'task_binding'))
    projected['action']['eef']['position'][0] = 999
    assert encoded(decision) == before


@pytest.mark.parametrize('update', [None, {}, {'update_id': 'u', 'annotations': []},
                                     {'update_id': 'u', 'annotations': [annotation()]}])
def test_empty_spatial_modifications_omitted(update):
    assert decision_projection({'action': None, 'memory_update': update}) == {}


def test_no_generic_empty_or_falsy_pruning_and_unknown_fields_are_conservative():
    decision = {'action': {'kind': 'motion', 'steps': 0, 'flag': False, 'assessment': {'evidence': None}},
                'semmem_update': {'update_id': 's', 'expected_revision': 0, 'operations': []},
                'memory_update': {'update_id': 'u', 'annotations': [annotation(label=0), annotation(extra=None)]},
                'evidence': {'query': [], 'success': False, 'step': 0, 'unknown': None}}
    projected = decision_projection(decision)
    assert 'semmem_update' not in projected
    assert projected['action'] == decision['action']
    assert projected['evidence'] == decision['evidence']
    assert projected['memory_update']['annotations'][0]['label'] == 0
    assert projected['memory_update']['annotations'][1]['extra'] is None
    assert decision_projection({'semmem_update': {'operations': [], 'unexpected': False}}) == {
        'semmem_update': {'operations': [], 'unexpected': False}}


@pytest.mark.parametrize('kind', ['memory_query', 'task_tree_query'])
def test_query_requests_only_omitted_when_explicitly_selected(kind):
    decision = {'action': {'kind': kind, 'operation': 'snapshot'},
                'memory_query': [{'query_id': 'q1', 'query': {'kind': kind, 'operation': 'snapshot'}}],
                'memory_update': None}
    assert decision_projection(decision) == {k: v for k, v in decision.items() if k != 'memory_update'}
    assert decision_projection(decision, omit_query_requests=True) == {}


def test_reset_projection_filters_each_request_path_keeps_returns_failures_and_source_identity():
    query = {'kind': 'memory_query', 'operation': 'resolve', 'label': 'REQUEST_ONLY'}
    decision = {'action': None, 'memory_query': [{'query_id': 'q1', 'query': query}],
                'memory_update': {'update_id': 'u', 'annotations': [annotation(description='observed red')]},
                'semmem_update': None}
    result = {'query': {'operation': 'RETURNED_QUERY_CONTEXT'}, 'items': [], 'verified': False,
              'time_s': 0, 'evidence': None, 'status': 'query_failed', 'error': 'not observed'}
    recent = {'records': [
        {'kind': 'model_output', 'payload_sha256': 'original-model-hash',
         'payload': {'output': [{'type': 'function_call', 'arguments': json.dumps(decision)}]}},
        {'kind': 'operation_requested', 'operation_id': 'op1', 'payload_sha256': 'original-query-hash',
         'payload': {'operation': 'memory_query', 'status': 'started',
                     'inputs': {'args': ['stmem', query], 'kwargs': {'now': 0}}}},
        {'kind': 'operation_requested', 'payload': {'operation': 'memory_update',
         'inputs': {'args': [decision['memory_update']], 'kwargs': {'now': 0}}}},
        {'kind': 'operation_returned', 'operation_id': 'op1',
         'payload': {'operation': 'memory_query', 'result': result}},
        {'kind': 'operation_returned', 'payload': {'operation': 'memory_update',
         'status': 'exception', 'error_type': 'OSError', 'commit_status': 'unknown'}}]}
    before = encoded(recent)
    projected = recent_interaction(recent)
    assert 'REQUEST_ONLY' not in json.dumps(projected)
    assert projected['records'][0]['payload']['public_decision_claims'][0] == {
        'memory_update': {'update_id': 'u', 'annotations': [
            {'entity_id': 'e1', 'observation_id': 'obs1', 'description': 'observed red'}]}}
    request = projected['records'][1]
    assert 'inputs' not in request['payload']
    assert request['operation_id'] == 'op1' and request['payload_sha256'] == 'original-query-hash'
    assert projected['records'][2]['payload']['inputs']['args'][0]['annotations'][0]['description'] == 'observed red'
    assert projected['records'][3]['payload']['result'] == result
    assert projected['records'][4]['payload']['commit_status'] == 'unknown'
    assert encoded(recent) == before


def test_visible_envelope_fallback_and_direct_semantic_request_have_same_noop_filter():
    recent = {'records': [
        {'kind': 'visible_envelope', 'payload': {'envelope': {
            'action': None, 'memory_query': [{'query_id': 'q', 'query': {'kind': 'memory_query'}}],
            'stmem_working_set': {'phase': 'p', 'entity_ids': [], 'reason': 'clear'},
            'semmem_update': {'update_id': 's', 'expected_revision': 0, 'operations': []}}}},
        {'kind': 'operation_requested', 'payload': {'operation': 'semmem_update', 'status': 'started',
            'inputs': {'update_id': 's', 'expected_revision': 0, 'operations': []}}},
        {'kind': 'operation_returned', 'payload': {'operation': 'semmem_update',
            'status': 'exception', 'error_type': 'ValueError'}}]}
    projected = recent_interaction(recent)['records']
    assert projected[0]['payload']['envelope'] == {
        'stmem_working_set': {'phase': 'p', 'entity_ids': [], 'reason': 'clear'}}
    assert 'inputs' not in projected[1]['payload']
    assert projected[2]['payload']['error_type'] == 'ValueError'


def test_nonempty_semantic_completion_and_binding_are_not_rewritten():
    decision = {'semmem_update': {'update_id': 's', 'expected_revision': 0,
                'operations': [{'operation': 'complete', 'node_id': 'n', 'evidence_refs': [], 'time_s': None}]},
                'task_binding': {'node_id': 'n', 'revision': 0}}
    assert decision_projection(decision) == decision


def test_exact_constraints_static_refs_change_and_fresh_thread_leave_dynamic_state_inline():
    from types import SimpleNamespace
    from oeh_policy.context.retained_context import static_text
    from test_retained_context import resolve

    conversation = SimpleNamespace()
    constraints = {'preconditions': ['observed'], 'final_home_steps': 4, 'token_allowance': None}
    def packet(epoch, slack, values=constraints):
        return {'state_context': {'constraints': values, 'machine_state': {'step': epoch},
                'response_timing': {'slack_s': slack}}, 'context_control_state': {'epoch': epoch}}
    first = json.loads(static_text(conversation, json.dumps(packet(0, 78))))
    repeated = json.loads(static_text(conversation, json.dumps(packet(1, 32))))
    assert first['state_context']['constraints'] == repeated['state_context']['constraints']
    assert 'context_static_definitions' in first and 'context_static_definitions' not in repeated
    assert resolve(repeated, conversation._context_static_definitions) == packet(1, 32)
    assert repeated['state_context']['machine_state'] == {'step': 1}
    assert repeated['state_context']['response_timing'] == {'slack_s': 32}
    assert repeated['context_control_state'] == {'epoch': 1}
    changed = {**constraints, 'preconditions': ['new evidence']}
    change = json.loads(static_text(conversation, json.dumps(packet(1, 30, changed))))
    assert change['state_context']['constraints'] != first['state_context']['constraints']
    assert resolve(change, change['context_static_definitions']) == packet(1, 30, changed)
    fresh = json.loads(static_text(SimpleNamespace(), json.dumps(packet(2, 78))))
    assert resolve(fresh, fresh['context_static_definitions']) == packet(2, 78)


def test_returned_failed_or_unknown_empty_structures_are_not_request_filtered():
    payload = {'operation': 'memory_update', 'status': 'exception', 'commit_status': 'unknown',
               'result': {'status': 'update_failed', 'annotations': [annotation()], 'operations': [],
                          'query': [], 'action': None, 'error': 'failed'}}
    recent = {'records': [{'kind': 'operation_returned', 'payload': payload}]}
    assert recent_interaction(recent)['records'][0]['payload'] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_real_reset_seed_wire_omits_query_request_retains_failed_result_and_fresh_constraints(
        tmp_path, bounded, budget):
    from test_stage_reset_policy import setup, ready, control
    from test_task_tree_runtime import envelope
    from test_retained_context import resolve

    runtime, p, client, brain = setup(tmp_path, bounded=bounded, budget=budget)
    query = {'query_id': 'q-source', 'query': {'kind': 'memory_query', 'operation': 'resolve',
             'label': 'UNIQUE_REQUEST_BODY_DO_NOT_REPLAY', 'offset': 0, 'limit': 1}}
    client.responses[0]['output'] = [{'type': 'function_call', 'name': 'robodojo_execute',
        'call_id': 'call-1', 'arguments': json.dumps(envelope(execute=False, query=[query]))}]
    result = {'status': 'query_failed', 'error': 'QUERY_RESULT_RETAINED', 'items': [],
              'known_at': 0, 'verified': False, 'unknown': None}
    runtime.stmem.query.return_value = result
    c, cid = await ready(brain, p)
    archived_before = encoded(c.stage_records.read(call_id='call-1'))
    assert b'UNIQUE_REQUEST_BODY_DO_NOT_REPLAY' in archived_before
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    # Inspect the real input submitted to the new thread, not only the helper.
    await brain._call(p)
    body = client.bodies[-1]
    wire = json.dumps(body)
    assert 'UNIQUE_REQUEST_BODY_DO_NOT_REPLAY' not in wire
    assert 'QUERY_RESULT_RETAINED' in wire
    assert encoded(c.stage_records.read(call_id='call-1')) == archived_before
    definitions = {}
    historical = None
    for item in body['input']:
        if item.get('type') != 'text':
            continue
        try:
            value = json.loads(item['text'])
        except (KeyError, ValueError):
            continue
        definitions.update(value.get('context_static_definitions', {}))
        resolve(value, definitions)  # all refs resolve from this fresh thread alone
        historical = value.get('historical_interaction', historical)
    assert any(d['field'] == 'constraints' for d in definitions.values())
    assert historical is not None
    returned = [r['payload']['result'] for r in historical['records']
                if r['kind'] == 'operation_returned' and 'result' in r['payload']]
    assert result in returned
