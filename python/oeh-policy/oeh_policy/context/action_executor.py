"""Context dispatch of the LLM action envelope to existing domain operations.

Auxiliary-first semantics remain unchanged. Native robot validation, admission,
execution and authoritative receipts stay with the existing runtime/kernel.
"""
from .memory_routes import memory_access, task_update, adjuncts
from .operation_records import record, run_aux
from .stmem_events import validate_working_set


async def dispatch(controller, brain, envelope, packet, call_id, query_state, query_limit, projection=None):
    from .after_action import validate as validate_after_action
    validate_after_action(controller, envelope)
    action = envelope.get("action")
    if isinstance(action, dict) and action.get("kind") == "context_control":
        raise ValueError("context control is unavailable in this policy")
    runtime = brain.runtime
    if isinstance(action, dict) and action.get("kind") == "python_cell":
        from ..planner_python_cells import validate_action
        validate_action(runtime, action, envelope)  # Validate before any auxiliary write.
    result = {"action": envelope, "task_binding": None, "attempt_id": None, "continue_turn": False,
              "after_action": envelope.get('after_action', [])}
    if getattr(runtime, "stmem", None) is None:
        if set(envelope) & {"action", "memory_update", "memory_query", "stmem_working_set", "semmem_update", "task_binding"}:
            raise ValueError("memory auxiliary operations are disabled in zero-policy; use the original execution tool")
        return result
    auxiliary_only = envelope.get("action") is None
    legacy_query = isinstance(action, dict) and action.get("kind") == "memory_query"
    wam_query = isinstance(action, dict) and action.get('kind') == 'query_wam'
    view_query = isinstance(action, dict) and action.get('kind') == 'query_view'
    geometry_query = isinstance(action, dict) and action.get('kind') == 'query_geometry'
    python_cell = isinstance(action, dict) and action.get('kind') == 'python_cell'
    if (wam_query or view_query or geometry_query) and runtime.cfg.get('mode') != 'planner':
        raise ValueError('primitive queries are available only in planner mode')
    if auxiliary_only or legacy_query or wam_query or view_query or geometry_query or python_cell:
        if query_state["count"] >= query_limit:
            raise ValueError("auxiliary-only budget exhausted; choose an execution action")
    if auxiliary_only and envelope.get("memory_update") is None and not envelope.get("memory_query") and envelope.get("stmem_working_set") is None and envelope.get("semmem_update") is None:
        raise ValueError("action=null requires at least one auxiliary operation")
    if envelope.get("stmem_working_set") is not None:
        raw = await controller.spatial_context(packet)
        selected = validate_working_set(envelope["stmem_working_set"], raw)
        writer = memory_access(runtime).set_working_set
        try:
            response = await run_aux(brain, packet, call_id, 'stmem_working_set', writer,
                                     selected, now=packet["sim_time_s"], observation_id=packet.get("observation_id"))
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, TimeoutError) as exc:
            from ..teacher import TeacherFatal
            if isinstance(exc, TeacherFatal):
                raise
            # Report persistence failure without claiming a stored working set.
            brain.memory_replies = [*brain.memory_replies,
                ({"stmem_working_set_response": {"status": "update_failed", "error_type": type(exc).__name__,
                    "commit_status": "unknown" if isinstance(exc, (OSError, TimeoutError)) else "not_confirmed"}}, [])]
            raise ValueError("working-set update failed; dependent action not executed: " + str(exc)) from exc
        brain.working_set = selected
        runtime.emit("stmem_working_set", {"observation_id": packet.get("observation_id"),
                     "request_id": packet["request_id"], **selected})
        brain.memory_replies = [*brain.memory_replies, ({"stmem_working_set_response": response}, [])]
    task_update(brain, envelope, packet, call_id)
    binding = envelope.get("task_binding")
    tree = getattr(runtime, "task_tree", None)
    if isinstance(binding, dict) and binding.get("node_id") == "current" and tree is not None:
        # Resolve only the explicit alias after atomic updates. Revision, readiness
        # and admission validation still run; never repair a stale explicit ID.
        binding = {**binding, "node_id": tree.current_id}
    result.update(task_binding=binding, attempt_id=call_id)
    await adjuncts(brain, envelope, packet, call_id)
    action = envelope["action"]
    result["action"] = action
    if action is None:
        query_state["count"] += 1
        record(brain, packet, call_id, 'action', 'not_requested')
        result["continue_turn"] = True
        return result
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    if python_cell:
        # A new computation option spends one existing auxiliary slot even if
        # it returns without motion. Otherwise zero-row cells could create an
        # unbounded sequence of primary calls inside one decision request.
        query_state['count'] += 1
        return result
    if geometry_query:
        # The query of scene.geometry_query's Provider, through the host; it refuses by itself when the query is off.
        from .. import plugins
        from ..perception import geometry_query_definition as geometry
        query_geometry = geometry.default(plugins.HOST).query_geometry
        async def invoke_geometry(value, task_binding):
            return await query_geometry(runtime, value, packet, task_binding)
        reply = await run_aux(brain, packet, call_id, "query_geometry", invoke_geometry, action, binding)
        query_state["count"] += 1
        brain.memory_replies = [*brain.memory_replies, ({"geometry_query_response": reply}, [])]
        result["continue_turn"] = True
        return result
    if wam_query or view_query:
        from ..planner import query_wam
        from ..active_view import query_view
        kind = 'query_view' if view_query else 'query_wam'
        async def invoke(value, task_binding):
            return await (query_view if view_query else query_wam)(runtime, value, packet, task_binding)
        reply = await run_aux(brain, packet, call_id, kind, invoke, action, binding)
        # Invalid grammar/binding never spent a query; a settled failure did.
        query_state['count'] += 1
        brain.memory_replies = [*brain.memory_replies, ({'view_query_response' if view_query else 'wam_query_response': reply}, [])]
        result['continue_turn'] = True
        return result
    if action.get("kind") == "memory_query":
        if getattr(controller, "staged", False):
            reply = await run_aux(brain, packet, call_id, "memory_query", memory_access(runtime).query,
                                  "stmem", action, now=packet["sim_time_s"])
        else:
            reply = await memory_access(runtime).query("stmem", action, now=packet["sim_time_s"])
        query_state["count"] += 1
        images = reply.pop("_image_items", [])
        # Existing explicit query projection stays distinct from committed fetch.
        if "spatial_context" in reply:
            packet["spatial_context"] = reply["spatial_context"]
        runtime.emit("stmem_query", {"query": action, "result": reply})
        controller.add_legacy_query_reply(brain, packet, reply, images, projection)
        result["continue_turn"] = True
    return result
