"""Evidence-bound historical context and per-thread invariant definitions."""
import copy
import hashlib
import json

from .interaction_records import encoded


STATIC_FIELDS = {'instruction', 'task_spec', 'task_context', 'module_description',
                 'module_descriptions', 'action_limits', 'mode_limits', 'constraints'}
PAST_PROPOSALS = {'student_proposal', 'raw_actions', 'valid_actions', 'proposed_rows'}


def static_text(conversation, text):
    """Publish each exact invariant value once in this conversation, with explicit refs.

    A changed value gets a new definition; never assert invariance from its name.
    Registry lifetime is the conversation, so a reset cannot refer to an old thread.
    """
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return text
    if not isinstance(value, dict):
        return text
    known = getattr(conversation, '_context_static_definitions', {})
    definitions = {}

    def visit(item):
        if isinstance(item, list):
            return [visit(v) for v in item]
        if not isinstance(item, dict):
            return item
        result = {}
        for key, v in item.items():
            if key in STATIC_FIELDS and v is not None:
                ident = 'static-' + hashlib.sha256(encoded({'field': key, 'value': v})).hexdigest()[:20]
                if ident not in known:
                    definitions[ident] = {'field': key, 'value': copy.deepcopy(v)}
                    known[ident] = copy.deepcopy(definitions[ident])
                result[key] = {'context_static_ref': ident}
            else:
                result[key] = visit(v)
        return result

    projected = visit(value)
    if definitions:
        projected['context_static_definitions'] = definitions
    conversation._context_static_definitions = known
    return json.dumps(projected, separators=(',', ':'), ensure_ascii=False)



def decision_projection(value, *, omit_query_requests=False):
    """Compact one public decision for display, never a live response or audit.

    Required live-schema null/[] fields may be absent here. Only known request
    slots are filtered: arbitrary results/evidence and meaningful empty working
    sets are not traversed. The default retains query requests for readable logs.
    """
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = copy.deepcopy(value)
    for key in ('action', 'stmem_working_set', 'memory_update',
                'semmem_update', 'task_binding'):
        if key in result and (result[key] is None or result[key] == {}):
            result.pop(key)
    if result.get('memory_query') == [] or omit_query_requests:
        result.pop('memory_query', None)
    if result.get('after_action') == [] or omit_query_requests:
        result.pop('after_action', None)  # Results/receipts remain; never replay scheduled requests.
    action = result.get('action')
    if omit_query_requests and isinstance(action, dict) and action.get('kind') in {
            'memory_query', 'task_tree_query'}:
        result.pop('action')
    update = result.get('memory_update')
    if isinstance(update, dict) and isinstance(update.get('annotations'), list):
        annotations = []
        for annotation in update['annotations']:
            if not isinstance(annotation, dict):
                annotations.append(annotation)
                continue
            # Null annotation fields mean no change. Identity/evidence is still
            # retained for every item with a change; false/0 are not null.
            fields = ('label', 'description', 'completeness')
            item = {k: v for k, v in annotation.items() if k not in fields or v is not None}
            known = {'entity_id', 'observation_id', *fields}
            if any(k in item for k in fields) or set(annotation) - known:
                annotations.append(item)
        update['annotations'] = annotations
        if not annotations and set(update) <= {'update_id', 'annotations'}:
            result.pop('memory_update')
    update = result.get('semmem_update')
    if (isinstance(update, dict) and update.get('operations') == []
            and set(update) <= {'update_id', 'expected_revision', 'operations'}):
        result.pop('semmem_update')
    return result


def historical_value(value):
    """Past observations/claims are not a second store of unexecuted trajectories."""
    if isinstance(value, list):
        return [historical_value(v) for v in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    result = {}
    for key, item in value.items():
        if key in PAST_PROPOSALS or key == 'context_static_definitions':
            continue
        if key == 'action' and isinstance(item, dict):
            result['historical_decision_claim'] = {k: copy.deepcopy(item[k])
                for k in ('kind', 'mode', 'reason', 'operation', 'request_id', 'candidate_id', 'assessment') if k in item}
        else:
            result[key] = historical_value(item)
    return result



def recent_interaction(recent, static_definitions=None, node_definitions=None, state_definitions=None):
    if not recent:
        return None
    def expand(value):
        if isinstance(value, list):
            return [expand(v) for v in value]
        if not isinstance(value, dict):
            return value
        if set(value) == {'context_static_ref'}:
            return expand(copy.deepcopy((static_definitions or {})[value['context_static_ref']]['value']))
        if set(value) == {'context_state_ref'}:
            return expand(copy.deepcopy((state_definitions or {})[value['context_state_ref']]))
        return {k: expand(v) for k, v in value.items() if k != 'context_state_id'}
    from .semantic_refs import expand as expand_nodes
    recent = expand_nodes(expand(recent), node_definitions or {})
    result = {k: copy.deepcopy(v) for k, v in recent.items() if k != 'records'}
    records = []
    has_output = any(row['kind'] == 'model_output' for row in recent['records'])
    for row in recent['records']:
        payload = row.get('payload', {})
        if row['kind'] == 'visible_envelope' and has_output:
            continue
        if row['kind'] == 'operation_requested' and payload.get('operation') == 'action':
            continue
        projected = historical_value(row)
        projected['payload_projection'] = {'scope': 'model_view_only',
            'hash_scope': 'payload_ref/payload_sha256/source_refs identify original archived records, not this projection'}
        if row['kind'] == 'model_output':
            decisions = []
            for item in payload.get('output', []):
                if item.get('type') != 'function_call':
                    continue
                try:
                    decisions.append(historical_value(decision_projection(
                        json.loads(item['arguments']), omit_query_requests=True)))
                except (ValueError, TypeError, KeyError):
                    decisions.append({'historical_parse_error': 'invalid_function_arguments',
                                      'call_id': item.get('call_id'), 'not_execution_evidence': True})
            projected['payload'] = {'public_decision_claims': decisions}
        elif row['kind'] == 'visible_envelope' and 'envelope' in payload:
            projected['payload']['envelope'] = historical_value(decision_projection(
                payload['envelope'], omit_query_requests=True))
        elif row['kind'] == 'operation_requested' and payload.get('operation') == 'memory_query':
            # run_aux archives query bodies in inputs.args, not just a query key.
            # The correlated return (including failures/empty results) is retained.
            projected['payload'].pop('inputs', None)
        elif row['kind'] == 'operation_requested' and payload.get('operation') in {
                'memory_update', 'semmem_update'}:
            operation = payload['operation']
            inputs = payload.get('inputs')
            if operation == 'semmem_update':
                compact = decision_projection({operation: inputs})
                if operation in compact:
                    projected['payload']['inputs'] = compact[operation]
                else:
                    projected['payload'].pop('inputs', None)
            elif (isinstance(inputs, dict) and isinstance(inputs.get('args'), list)
                  and len(inputs['args']) == 1):
                compact = decision_projection({operation: inputs['args'][0]})
                if operation in compact:
                    projected['payload']['inputs']['args'] = [compact[operation]]
                else:
                    projected['payload'].pop('inputs', None)
        records.append(projected)
    result['records'] = records
    return result


def coverage(recent, history, packet):
    times = [r['sim_time_s'] for r in (recent or {}).get('records', [])
             if type(r.get('sim_time_s')) in (int, float)]
    return {'time_domain': 'episode_simulation_seconds',
            'epoch_start_snapshot_time_s': packet.get('sim_time_s'),
            'recent_interaction_start_time_s': min(times) if times else None,
            'execution_evidence': copy.deepcopy(history['window']),
            'scope': 'separate retained islands, not every intervening context; no pinned initial rounds',
            'static_definitions': 'exact-value references within this thread; module protocol in developer prompt once'}
