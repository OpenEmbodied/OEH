"""Small deterministic correction state; no mutation, inference or fallback action."""

def correction_state(runtime, packet, query_state, query_limit):
    value = {"auxiliary_rounds_remaining": max(0, query_limit - query_state["count"]),
             "failed_action_executed": False}
    tree = getattr(runtime, "task_tree", None)
    if tree is None:
        return value
    last = tree.state.get("last_departure_time")
    now = packet.get("sim_time_s")
    value.update(current_node_id=tree.current_id, revision=tree.revision,
                 last_departure_time=last, packet_sim_time_s=now,
                 binding_hint="Use the final exact node ID or current, with the final revision. Accepted updates persist even if motion was rejected.")
    if last is not None and now is not None and now <= last:
        value["departure_hint"] = "No later evidence exists in this packet: do not complete/replan another leaf at this time. Keep it active; use an allowed hold to obtain a later observation, or a valid action for the prepared leaf. Never invent a later timestamp."
    return value
