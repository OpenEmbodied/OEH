"""Supplement existing action history with auxiliary/proposal outcomes."""
import asyncio


def record(brain, packet, call_id, operation, status, **details):
    runtime = brain.runtime
    if getattr(runtime, "cfg", {}).get("mode") == "review":
        return  # the gen72 Review records no task_operation
    controller = getattr(brain, "context_controller", None)
    if getattr(controller, "staged", False):
        controller.stage_operation_record(packet, call_id, operation, status, details)
    details.pop('inputs', None)  # Full operation inputs belong only to Context's staged journal.
    result = details.pop('result', None)
    if isinstance(result, dict):
        details['result_summary'] = {key: result[key] for key in
            ('status', 'update_id', 'revision', 'current_node_id', 'executed_steps', 'error_type') if key in result}
        if 'items' in result:
            details['result_summary']['items'] = [{key: item[key] for key in ('entity_id', 'status') if key in item}
                                                   for item in result['items'] if isinstance(item, dict)]
    value = {'request_id': packet.get('request_id'), 'call_id': call_id,
             'decision': packet.get('decision'), 'operation': operation,
             'status': status, **details}
    writer = getattr(runtime, '_record_action_memory', None)
    if writer is not None:
        writer('operation', **value)
    try:
        runtime.emit('task_operation', value)
    except OSError as exc:
        if not hasattr(runtime, 'context_record_errors'):
            runtime.context_record_errors = []
        runtime.context_record_errors.append({'operation': operation, 'status': status, 'error_type': type(exc).__name__})


async def run_aux(brain, packet, correlation_id, operation, function, *args, **kwargs):
    record(brain, packet, correlation_id, operation, 'started', inputs={'args': list(args), 'kwargs': kwargs})
    try:
        result = await function(*args, **kwargs)
    except asyncio.CancelledError:
        record(brain, packet, correlation_id, operation, 'cancelled_result_unknown')
        raise
    except Exception as exc:
        record(brain, packet, correlation_id, operation, 'exception', error_type=type(exc).__name__,
               commit_status='unknown' if isinstance(exc, (OSError, TimeoutError)) else 'not_confirmed')
        raise
    record(brain, packet, correlation_id, operation, 'returned', result=result)
    return result
