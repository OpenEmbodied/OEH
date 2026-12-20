"""Explicit, single-use post-motion queries/reset requests; never authorizes motion."""
import copy


def schema(*, reset=False):
    from ..planner import query_schema
    query = copy.deepcopy(query_schema())
    query['properties'].pop('request_id')
    query['required'].remove('request_id')
    choices = [query]
    if reset:
        from .action_contract import control_schema
        control = control_schema()
        control['properties'].pop('request_id')
        control['required'].remove('request_id')
        choices.append(control)
    return {'type': 'array', 'maxItems': len(choices), 'items': {'anyOf': choices},
            'description': 'Optional work after confirmed complete motion: at most one query_wam, then one reset. [] disables. No automatic motion.'}


def validate(controller, envelope):
    """Validate before any memory mutation. Omission supports older callers."""
    operations = envelope.get('after_action', [])
    if not isinstance(operations, list) or len(operations) > 2:
        raise ValueError('after_action must be an array of at most two operations')
    if not operations:
        return
    runtime = controller.runtime
    action = envelope.get('action')
    if (runtime.cfg.get('mode') != 'planner' or not isinstance(action, dict)
            or action.get('mode') not in ({'eef', 'wam', 'edit', 'home', 'observe'} |
                ({'code'} if runtime.cfg.get('review',{}).get('planner_code') is True else set()))):
        raise ValueError('after_action requires a planner motion action')
    kinds = []
    for op in operations:
        if not isinstance(op, dict):
            raise ValueError('invalid after_action operation')
        kind = op.get('kind')
        if kind == 'query_wam':
            if set(op) != {'kind', 'query_id', 'subgoal', 'reason'}:
                raise ValueError('invalid after_action query_wam fields')
            bounds = {'query_id': 128, 'subgoal': 2000, 'reason': 800}
        elif kind == 'context_control':
            if (not getattr(controller, 'staged', False) or
                    set(op) != {'kind', 'operation', 'expected_epoch', 'reason', 'execution_history_start_time_s'} or
                    op.get('operation') != 'reset'):
                raise ValueError('after_action reset requires staged reset policy and reset fields')
            if type(op['expected_epoch']) is not int or op['expected_epoch'] != controller.generation:
                raise ValueError('after_action reset epoch mismatch')
            if not controller.stage_notice or not controller.stage_notice['delivered']:
                raise ValueError('after_action reset requires a delivered notice')
            from .reset_seed import _sim_time
            start = op['execution_history_start_time_s']
            if start is not None and _sim_time(start) is None:
                raise ValueError('invalid execution_history_start_time_s')
            bounds = {'reason': 800}
        else:
            raise ValueError('unknown after_action operation')
        for key, bound in bounds.items():
            if not isinstance(op[key], str) or not 0 < len(op[key].strip()) <= bound:
                raise ValueError('invalid after_action ' + key)
        kinds.append(kind)
    if len(kinds) != len(set(kinds)) or kinds == ['context_control', 'query_wam']:
        raise ValueError('after_action allows one query_wam followed by one reset')


def arm(brain, operations, packet, call_id, binding, decision):
    """Called only after the actual admitted proposal returned executed."""
    if not operations:
        return
    runtime = brain.runtime
    outcome = brain.task_proposal_result or {}
    receipt = outcome.get('result') or {}  # This exact proposal, never a later harness hold.
    if not isinstance(receipt, dict):
        receipt = {}
    count = receipt.get('executed_steps')
    if outcome.get('outcome') != 'executed' or type(count) is not int or count != decision['steps']:
        runtime.emit('planner_after_action_skipped', {'source_call_id': call_id,
            'reason': 'complete native receipt not confirmed', 'executed_steps': count})
        return
    if getattr(brain, '_after_action_pending', None) is not None:
        raise RuntimeError('unconsumed after_action request')
    brain._after_action_pending = {'operations': copy.deepcopy(operations),
        'source_request_id': packet['request_id'], 'source_call_id': call_id,
        'binding': copy.deepcopy(binding), 'native_step': runtime.gate.step}
    runtime.emit('planner_after_action_armed', copy.deepcopy(brain._after_action_pending))


async def consume(brain, packet):
    """Run at the next fresh decision boundary, before the next model submission.

    Claim once before awaiting: no implicit retries, even if inference fails.
    WAM remains bound to the original current leaf/revision. Reset may proceed
    independently using the newest committed snapshots and execution receipts.
    """
    pending = getattr(brain, '_after_action_pending', None)
    if pending is None:
        return
    runtime, controller = brain.runtime, brain.context_controller
    brain._after_action_pending = None
    if runtime.closed or runtime.review.closed(packet['request_id']):
        return
    if packet['request_id'] == pending['source_request_id']:
        raise ValueError('after_action must run in the next decision request')
    from .operation_records import run_aux
    for op in pending['operations']:
        if op['kind'] == 'query_wam':
            from ..planner import query_wam
            async def invoke():
                try:
                    return await query_wam(runtime, {**op, 'request_id': packet['request_id']},
                                           packet, pending['binding'])
                except ValueError as exc:
                    return {'query_id': op['query_id'], 'status': 'not_queried',
                            'executed_steps': 0, 'reason': str(exc)}
            reply = await run_aux(brain, packet, pending['source_call_id'], 'post_action_query_wam', invoke)
            brain._after_action_query_count = getattr(brain, '_after_action_query_count', 0) + 1
            controller.replies.append(({'wam_query_response': reply,
                'after_action_source': pending['source_call_id']}, []))
        else:
            from ..planner import refresh
            if await refresh(runtime, packet):
                controller.fetcher.bound_spatial = None
                await controller.add_observation(brain, packet, runtime.review.images)
            envelope = {key: None for key in brain.tool['parameters']['required']}
            envelope.update(action={**op, 'request_id': packet['request_id']}, memory_query=[], after_action=[])
            try:
                await controller.stage_control(brain, envelope, packet, pending['source_call_id'],
                                               carry_replies=True)
            except ValueError as exc:
                # A rejected preflight never changes threads. Keep normal input
                # and report the rejection; transport/unknown-delivery errors propagate.
                if controller.broken or controller.awaiting_delivery:
                    raise
                controller.add_feedback(brain, {'after_action_reset': 'deferred', 'reason': str(exc),
                    'source_call_id': pending['source_call_id']})
    runtime.emit('planner_after_action_consumed', {'source_call_id': pending['source_call_id'],
        'request_id': packet['request_id'], 'native_step': runtime.gate.step})
