"""TaskTree schemas and runtime binding; model reply delivery belongs to Context."""
from .task_tree import TaskTree, policy_name


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def update_schema():
    text = {"type": "string", "minLength": 1}
    strings = {"type": "array", "items": text}
    task = _object({"subgoal": text, "is_leaf": {"type": ["boolean", "null"]},
        "achievement_condition": {"type": ["string", "null"]}, "required_evidence": strings, "spec_refs": strings})
    children = {"type": "array", "items": task}
    operation = lambda name, fields: _object({"operation": {"type": "string", "enum": [name]}, **fields})
    time = {"type": ["number", "null"], "minimum": 0,
            "description": "Optional episode simulation time for this history claim; null uses supplied observation time."}
    return _object({"update_id": text, "expected_revision": {"type": "integer", "minimum": 0},
        "operations": {"type": "array", "minItems": 1, "items": {"anyOf": [
            operation("record_event", {"node_id": text, "summary": text,
                "evidence_refs": {**strings, "maxItems": 1}}),
            operation("record_event", {"node_id": text, "summary": text,
                "evidence_refs": {**strings, "maxItems": 1}, "time_s": time}),
            operation("counterevidence", {"node_id": text, "completed_node_id": text,
                "condition_status": {"type": "string", "enum": ["contradicted", "no_longer_supported"]},
                "summary": text, "evidence_refs": {**strings, "maxItems": 1}, "repair": task, "resume": task}),
            operation("decompose", {"node_id": text, "children": {**children, "minItems": 1}}),
            operation("prepare", {"node_id": text, "achievement_condition": text,
                                  "required_evidence": strings}),
            operation("complete", {"node_id": text, "reason": text, "evidence_refs": {**strings, "maxItems": 1}}),
            operation("complete", {"node_id": text, "reason": text, "evidence_refs": {**strings, "maxItems": 1}, "time_s": time}),
            operation("replan", {"node_id": text, "levels": {"type": "integer", "minimum": 1},
                "histories": {"type": "array", "minItems": 1, "items": _object({
                    "history": text, "reason": {"type": ["string", "null"]}})}, "children": children})]}}})


def query_schema():
    return _object({"kind": {"type": "string", "enum": ["task_tree_query"]},
        "operation": {"type": "string", "enum": ["subtree", "chain", "chain-span", "children", "full_tree", "all_queues", "queue", "event_queue"]},
        "node_id": {"type": ["string", "null"]}})


def history_query_schema():
    number = {"type": "number", "minimum": 0, "description": "Episode-relative simulation seconds"}
    return _object({"kind": {"type": "string", "enum": ["task_tree_query"]},
        "operation": {"type": "string", "enum": ["leaf_history"]}, "node_id": {"type": "null"},
        "tl": number, "tr": number, "offset": {"type": "integer", "minimum": 0},
        "limit": {"type": "integer", "minimum": 1, "maximum": 32}})


def binding_schema():
    return _object({"node_id": {"type": "string", "minLength": 1,
        "description": "Exact final leaf ID, or current resolved after this envelope updates. Revision must match the final tree."},
        "revision": {"type": "integer", "minimum": 0}})


def ensure_tree(runtime, packet):
    """Root is the supplied instruction, not a task-native automatic decomposition."""
    if policy_name(runtime.cfg.get("semmem")) != "hierarchical-policy":
        return None
    if getattr(runtime, "task_tree", None) is None:
        runtime.task_tree = TaskTree(runtime.output / "semmem", episode_id=runtime.episode_id,
            instruction=packet["instruction"], task_spec=packet.get("task_spec"),
            max_depth=runtime.cfg["semmem"].get("max_depth", 5), start_time_s=packet.get("sim_time_s"),
            start_native_step=packet.get('native_step'))
    api = getattr(runtime, "memory_api", None)
    if api is not None:
        api.semantic = runtime.task_tree
    return runtime.task_tree


def source(packet, call_id, runtime=None, evidence=None):
    """The provenance of a task-tree update or attempt. With a runtime, its evidence fields come from the evidence slot
    given (the one the controller delivered with the call), else from the context.views view `observation-evidence`
    (oeh_policy.context.views_service), resolved through the host wherever a runtime is given."""
    result = {"call_id": call_id, "observation_id": packet.get("observation_id"),
            "request_id": packet["request_id"], "sim_time_s": packet["sim_time_s"]}
    if type(packet.get('native_step')) is int and packet['native_step'] >= 0:
        result['native_step'] = packet['native_step']
    if runtime is not None:
        from .. import plugins
        from ..context import views_service
        evidence_slot = views_service.view(plugins.HOST, runtime, "observation-evidence")
        evidence = evidence if evidence is not None else evidence_slot(runtime, packet, fetched={
            "semantic": runtime.task_tree.read_snapshot()["snapshot"] if getattr(runtime, "task_tree", None) else None,
            "spatial": packet.get("spatial_context", {})})
        result.update(evidence_time=evidence["provided_at"], available_evidence_refs=evidence["available_refs"],
                      evidence_reference_times=evidence.get("reference_times_s", {}),
                      evidence_owner=evidence["owner_node_id"], observation_time_s=evidence.get("observation_time_s"))
    return result


def query(runtime, value):
    from .facade import query_tree
    return query_tree(getattr(runtime, "task_tree", None), value)


def validate_binding(runtime, binding, decision):
    decision.pop('_leaf_boundary_validated', None)
    tree = getattr(runtime, "task_tree", None)
    if tree is not None and decision["mode"] != "hold":
        tree.check_binding(binding)
    elif binding is not None and tree is None:
        raise ValueError("task_binding requires task-tree policy")
    validate_leaf_boundary(runtime, decision)


def validate_leaf_boundary(runtime, decision):
    """Attest only current prepared-leaf identity, never the claimed semantics."""
    decision.pop('_leaf_boundary_validated', None)
    boundary = decision.get('leaf_boundary')
    if boundary is None:
        return
    tree = getattr(runtime, 'task_tree', None)
    node = tree.state['nodes'].get(tree.current_id) if tree is not None else None
    if not node or node.get('is_leaf') is not True or boundary['node_id'] != tree.current_id:
        raise ValueError('leaf_boundary must name the current prepared task-tree leaf')
    decision['_leaf_boundary_validated'] = True
