"""LLM-first orchestration over the shared review execution/Memory machinery.

WAM is a read-only primitive query. Only a separate admitted LLM motion can
execute its rows. This module never owns spatial truth or task-tree mutations.
"""
import asyncio
import copy
import time
import uuid

from .contracts import digest, observation_digest, plain


class StaleWAMCandidate(ValueError):
    """Native observation progressed after a valid query; no motion is allowed."""


def validate_config(cfg):
    review = cfg['review']
    if cfg.get('benchmark', 'robodojo') != 'robodojo':
        raise ValueError('planner currently supports RoboDojo only')
    # These heuristics force control back to WAM and conflict with LLM ownership.
    guard = review.get('guard', {})
    incompatible = ('handback_failed', 'handback_still', 'handback_home', 'handback_after',
                    'after_home', 'full_chunk', 'min_student_steps', 'reason_note')
    if any(guard.get(key) for key in incompatible):
        raise ValueError('planner cannot enforce WAM handback/full-chunk/reason-note heuristics; '
                         'disable them explicitly, retain geometric/release guards')


def query_schema():
    return {'type': 'object', 'additionalProperties': False,
            'properties': {'kind': {'type': 'string', 'enum': ['query_wam']},
                           'request_id': {'type': 'string', 'minLength': 1},
                           'query_id': {'type': 'string', 'minLength': 1, 'maxLength': 128},
                           'subgoal': {'type': 'string', 'minLength': 1, 'maxLength': 2000},
                           'reason': {'type': 'string', 'minLength': 1, 'maxLength': 800}},
            'required': ['kind', 'request_id', 'query_id', 'subgoal', 'reason']}


def decorate_tool(tool):
    tool['description'] = ('Choose one planner action. query_wam only proposes a trajectory; '
                           'a later wam/edit decision executes its bound prefix. '
                           'eef/home/hold need no WAM query. Memory auxiliary operations run first.')
    action = tool['parameters']['properties']['action']['anyOf'][0]
    action['properties']['mode']['enum'].remove('student')
    action['properties']['mode']['enum'].append('wam')
    action['properties']['mode']['enum'].append('hold')
    action['properties']['steps']['description'] = action['properties']['steps']['description'].replace('student', 'wam')
    action['properties']['candidate_id'] = {'type': ['string', 'null'],
        'description': 'Exact query result ID for wam/edit; null for eef/home/hold.'}
    action['required'].append('candidate_id')
    for key in ('edit', 'target'):
        action['properties'][key] = {'anyOf': [action['properties'][key], {'type': 'null'}]}
    tool['parameters']['properties']['action']['anyOf'].append(query_schema())
    return tool


def stamp(runtime):
    return (runtime.gate.step, getattr(runtime, 'planner_observation_sequence', 0))


def begin_observation(runtime):
    state = runtime.review
    old = getattr(runtime, 'planner_candidate', None)
    if old:
        runtime.emit('planner_candidate_retired', {'candidate_id': state.candidate_id,
                     'reason': 'new decision or observation; execution receipts remain archived'})
    runtime.planner_candidate = None
    runtime.planner_packet_stamp = stamp(runtime)
    state.candidate = []
    # A routing token is still needed by the shared kernel for non-WAM actions.
    state.candidate_id = uuid.uuid4().hex
    state.observation_id = runtime.observation_id = uuid.uuid4().hex
    state.holds = 0


def check_candidate(runtime, candidate_id, binding):
    candidate = getattr(runtime, 'planner_candidate', None)
    if not candidate or candidate_id != runtime.review.candidate_id:
        raise ValueError('wam/edit requires the exact current query_wam candidate_id')
    ready = getattr(runtime, 'planner_observation_ready', None)
    if candidate['stamp'] != stamp(runtime) or ready is not None and not ready.is_set():
        raise StaleWAMCandidate('WAM candidate expired after a new observation/execution; query again or choose eef/home/hold')
    if candidate['binding'] != binding:
        raise ValueError('WAM candidate belongs to another task leaf/revision; query again')
    tree = getattr(runtime, 'task_tree', None)
    if tree is not None:
        tree.check_binding(binding)


def check_decision(runtime, action, binding):
    if getattr(runtime, 'planner_observation_error', False):
        raise ValueError('current native observation failed; no planner motion is available')
    if 'candidate_id' not in action:
        raise ValueError('planner motion requires candidate_id; use null for direct motion')
    if action.get('mode') == 'student':
        raise ValueError('planner names the OpenWAM primitive wam; use mode=wam')
    if action.get('mode') in ('wam', 'edit'):
        check_candidate(runtime, action.get('candidate_id'), binding)
    elif action.get('candidate_id') is not None:
        raise ValueError('direct planner motion uses candidate_id=null')


async def refresh(runtime, packet):
    """Refresh after native holds without restarting the LLM turn or replaying an action."""
    ready = getattr(runtime, 'planner_observation_ready', None)
    if ready is not None:
        await ready.wait()
    if getattr(runtime, 'planner_observation_error', False):
        raise ValueError('current native observation failed')
    if getattr(runtime, 'planner_packet_stamp', None) == stamp(runtime):
        return False
    begin_observation(runtime)
    await runtime._review_wake(packet['request_id'], None, refresh_packet=packet)
    return True


def proposal_state(runtime, packet, rows, observation, truncated=None):
    """Publish one table and its matching diagnostics, including an empty table.

    Replacing a query must not retain the preceding candidate's release guard.
    Start from this observation's guard snapshot so repeated queries do not
    advance execution/history accounting or inherit a replaced proposal.
    """
    packet.update(runtime.method.packet_state(rows, observation['state'], truncated),
                  candidate_id=runtime.review.candidate_id)
    if runtime.guard is not None:
        runtime.guard = copy.deepcopy(runtime.planner_guard_base)
        guard = runtime.guard.at_packet(packet)
        if runtime.guard.enforce:
            packet['review_guard'] = guard


async def query_wam(runtime, action, packet, binding):
    """One explicit request; bounded inference, no implicit retry, no motion side effect."""
    if runtime.cfg.get('mode') != 'planner':
        raise ValueError('query_wam is available only in planner mode')
    ready = getattr(runtime, 'planner_observation_ready', None)
    if ready is not None:
        await ready.wait()
    if getattr(runtime, 'planner_observation_error', False):
        raise ValueError('current native observation failed; no WAM query is available')
    if set(action) != set(query_schema()['required']) or action.get('kind') != 'query_wam':
        raise ValueError('invalid query_wam fields')
    for key, bound in (('query_id', 128), ('subgoal', 2000), ('reason', 800)):
        if not isinstance(action[key], str) or not 0 < len(action[key].strip()) <= bound:
            raise ValueError('invalid query_wam ' + key)
    if action['request_id'] != packet['request_id'] or runtime.review.closed(packet['request_id']):
        raise ValueError('query_wam request expired')
    if getattr(runtime, 'planner_packet_stamp', None) != stamp(runtime):
        return {'query_id': action['query_id'], 'status': 'stale', 'executed_steps': 0,
                'reason': 'observation advanced while the LLM answered; refresh before querying'}
    tree = getattr(runtime, 'task_tree', None)
    if tree is not None:
        tree.check_binding(binding)
    elif binding is not None:
        raise ValueError('task_binding requires hierarchical SemMem')
    queries = getattr(runtime, 'planner_queries', None)
    if queries is None:
        queries = runtime.planner_queries = {}
    key = (packet['request_id'], action['query_id'])
    signature = digest({'action': action, 'binding': binding})
    if key in queries:
        saved = queries[key]
        if saved['signature'] != signature:
            raise ValueError('query_id was already used with different inputs')
        reply = copy.deepcopy(saved['reply'])
        if reply.get('candidate_id'):
            try:
                check_candidate(runtime, reply['candidate_id'], binding)
            except ValueError:
                return {'query_id': action['query_id'], 'status': 'retired',
                        'reason': 'previous result is no longer executable; use a new query_id'}
        return reply
    pending = getattr(runtime, 'planner_wam_pending', None)
    if pending is not None and not pending.done():
        raise ValueError('previous WAM inference still settling; choose direct motion or wait')
    if getattr(runtime, 'planner_candidate', None):
        runtime.emit('planner_candidate_retired', {'candidate_id': runtime.review.candidate_id,
                     'reason': action['reason'], 'replacement_query_id': action['query_id']})
    runtime.planner_candidate = None
    runtime.review.candidate = []
    runtime.review.candidate_id = uuid.uuid4().hex
    proposal_state(runtime, packet, [], runtime.observation)
    packet['student_instruction'] = {'enabled': True, 'current_subgoal': action['subgoal'],
        'source': 'explicit query_wam', 'scope': 'primary model claim; not verified task state'}
    packet['planner']['wam_status'] = 'querying'
    runtime.memory.observe(packet, runtime.observation)
    # update_obs does not touch WAM in planner mode. One worker owns its update+infer
    # pair, so a native hold cannot replace the snapshot halfway through inference.
    observation = copy.deepcopy(runtime.observation)
    at = stamp(runtime)
    model_input = runtime.contract.model_observation(runtime, observation)
    model_input = copy.deepcopy(model_input)
    original = observation.get('instruction', observation.get('task_instruction', ''))
    model_input['instruction'] = str(original) + '\ncurrent subgoal: ' + action['subgoal'].strip()
    model_input.pop('task_instruction', None)
    input_sha = observation_digest(model_input)
    request_id = 'wam-query:' + uuid.uuid4().hex
    seconds = max(.001, runtime.cfg['review']['call_seconds'] - runtime.cfg['review']['hold_reserve_s'])
    timeout = getattr(runtime.backend, 'set_request_timeout', None)
    if timeout:
        timeout(seconds)

    def infer():
        runtime.backend.update_obs(copy.deepcopy(model_input))
        return runtime.contract.review_chunk(runtime.backend)

    start = time.monotonic()
    runtime.emit('model_call', {'model_id': runtime.cfg['model_id'], 'method': 'vla_inference',
                 'request_id': request_id, 'input_sha256': input_sha, 'trigger': 'llm_query_wam'})
    task = runtime.planner_wam_pending = asyncio.create_task(asyncio.to_thread(infer))
    # A timed-out local worker may still finish. Consume its exception, never its
    # late rows; no other query may touch that backend until this task settles.
    task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
    reply = {'query_id': action['query_id'], 'status': 'failed', 'executed_steps': 0}
    committing = False
    try:
        rows = await asyncio.wait_for(asyncio.shield(task), seconds)
        if not isinstance(rows, list) or not rows or len(rows) > runtime.cfg['max_chunk_steps']:
            raise ValueError('WAM chunk violates frozen horizon')
        valid, truncated = [], None
        for index, row in enumerate(rows):
            try:
                valid.append(runtime.contract.validate_action(row, runtime.cfg['action_limits']))
            except ValueError as exc:
                truncated = {'valid_rows': index, 'of': len(rows), 'reason': str(exc)}
                break
        candidate_id = uuid.uuid4().hex
        runtime._record_action_memory('candidate', request_id=packet['request_id'],
            candidate_id=candidate_id, observation_id=packet['observation_id'], expert_request_id=request_id,
            raw_actions=rows, valid_actions=valid, truncation=truncated, task_binding=binding,
            subgoal=action['subgoal'], validation_status='valid' if truncated is None else 'truncated')
        committing = True
        async with runtime.review.lock:
            if at != stamp(runtime) or runtime.review.closed(packet['request_id']):
                reply.update(status='stale', reason='observation/execution changed during query; no rows are executable')
            elif not valid:
                # A returned chunk with an invalid first row is not an executable
                # proposal. Keep its audit, but never install a zero-row capability.
                proposal_state(runtime, packet, [], observation, truncated)
                reply.update(status='no_admissible_rows', returned_steps=len(rows), proposed_steps=0,
                             reason='WAM returned no valid prefix; choose direct motion or a new query')
            else:
                old = getattr(runtime, 'planner_candidate', None)
                if old:
                    runtime.emit('planner_candidate_retired', {'candidate_id': runtime.review.candidate_id,
                                 'reason': 'explicit replacement query', 'replacement_id': candidate_id})
                runtime.review.candidate = valid
                runtime.review.candidate_id = candidate_id
                runtime.planner_candidate = {'stamp': at, 'binding': copy.deepcopy(binding)}
                proposal_state(runtime, packet, valid, observation, truncated)
                packet['planner']['wam_status'] = 'available'
                runtime.memory.observe(packet, observation)
                reply.update(status='proposed', candidate_id=candidate_id, task_binding=copy.deepcopy(binding),
                             observation_id=packet['observation_id'], native_step=at[0],
                             subgoal=action['subgoal'], returned_steps=len(rows), proposed_steps=len(valid),
                             proposal_ref='state_context.framework_context.student_proposal')
    except asyncio.CancelledError:
        runtime.emit('planner_wam_query_cancelled', {'request_id': request_id, 'executed_steps': 0})
        raise
    except (ValueError, RuntimeError, OSError, TimeoutError, TypeError) as exc:
        if committing:
            raise  # Context/Memory commit failures cannot masquerade as a WAM failure.
        reply.update(error_type=type(exc).__name__, reason='WAM query failed; no action executed')
        runtime.emit('model_failure', {'request_id': request_id, 'error': type(exc).__name__})
    finally:
        from .runtime import serving_timing
        runtime.emit('model_timing', {'request_id': request_id, 'duration_ms': (time.monotonic() - start) * 1000,
                     **(serving_timing(runtime.backend) if task.done() else {})})
    reply = plain(reply)
    if reply['status'] != 'proposed':
        packet['planner']['wam_status'] = reply['status']
        runtime.memory.observe(packet, observation)
    queries[key] = {'signature': signature, 'reply': copy.deepcopy(reply)}
    runtime.emit('planner_wam_query', {'request_id': packet['request_id'], 'expert_request_id': request_id,
                 'input_sha256': input_sha, 'result': reply})
    return reply
