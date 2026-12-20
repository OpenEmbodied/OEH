"""Repeat-only references to earlier state packets in the same observation/epoch."""
import copy
import hashlib
import json

from .interaction_records import encoded

FIELDS = {'current_eef', 'episode_start_eef', 'previous_result', 'finish_budget',
          'counters', 'home_offset', 'previous_eef_command_budget', 'executed_endpoint_feedback'}


def state_text(conversation, text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return text
    state = value.get('state_context') if isinstance(value, dict) else None
    if not isinstance(state, dict):
        return text
    framework = state.get('framework_context', {})
    observation = framework.get('observation_id')
    if not isinstance(observation, str) or not observation:
        return text
    known = getattr(conversation, '_context_state_definitions', {})
    identities = getattr(conversation, '_context_state_identities', {})
    sequence = getattr(conversation, '_context_state_sequence', 0) + 1
    anchor = 'state-' + str(sequence)
    anchored = False
    fields = [(framework, k, 'framework_context/' + k) for k in sorted(FIELDS)] + [(state, 'machine_state', 'machine_state')]
    for mapping, field, path in fields:
        content = mapping.get(field)
        # References should save space; don't replace small scalars or nulls.
        if content is None or len(encoded(content)) < 256:
            continue
        identity = hashlib.sha256(encoded({'observation_id': observation, 'path': path, 'value': content})).hexdigest()
        if identity in identities:
            mapping[field] = {'context_state_ref': identities[identity]}
        else:
            # Publish inline once with one packet anchor, not another value
            # dictionary for every unique field. Only repeats become references.
            ident = anchor + '/' + path
            known[ident] = copy.deepcopy(content)
            identities[identity] = ident
            anchored = True
    if anchored:
        state['context_state_id'] = anchor
    conversation._context_state_definitions = known
    conversation._context_state_identities = identities
    conversation._context_state_sequence = sequence
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False)
