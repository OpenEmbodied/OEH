"""Context-owned enabled action schema and canonical interaction composition.

Domain modules retain their validation/schema primitives; Context selects and
combines them for the task LLM. Legacy tool names and envelopes remain stable.
"""
import copy


def policy_prompt(policy="stmem"):
    if policy == "zero-policy":
        from ..memory.memory_prompt import fixed_description
        return fixed_description(policy)
    if policy not in {"stmem", "base-policy", "hierarchical-policy"}:
        raise ValueError("unknown memory prompt policy")
    from ..llm_contract import interaction_contract
    return interaction_contract(task_tree=policy == "hierarchical-policy")


def memory_tool(original, *, task_tree=False):
    result = copy.deepcopy(original)
    if task_tree:
        from ..review import _assessment_schema
        result['parameters']['properties']['assessment'] = _assessment_schema(leaf_boundary=True)
    from ..memory.stmem_queries import query_schemas
    result["parameters"] = {"type":"object", "properties":{"action":{"anyOf":[result["parameters"], *query_schemas()]}},
        "required":["action","stmem_working_set"],"additionalProperties":False}
    result["parameters"]["properties"]["stmem_working_set"]={"type":"object","additionalProperties":False,
        "properties":{"phase":{"type":"string"},"entity_ids":{"type":"array","items":{"type":"string"},"maxItems":32},"reason":{"type":"string"}},
        "required":["phase","entity_ids","reason"]}
    from ..memory.stmem_updates import update_schema
    props=result["parameters"]["properties"]
    props["action"]["anyOf"].append({"type":"null"})
    props["stmem_working_set"]={"anyOf":[props["stmem_working_set"],{"type":"null"}]}
    props["memory_update"]={"anyOf":[update_schema(),{"type":"null"}]}
    props["memory_query"]={"type":"array","maxItems":4,"items":{"type":"object","additionalProperties":False,
        "properties":{"query_id":{"type":"string"},"query":{"anyOf":query_schemas()}},"required":["query_id","query"]}}
    result["parameters"]["required"] += ["memory_update","memory_query"]
    if task_tree:
        from ..memory.task_tree_runtime import update_schema as task_update_schema, query_schema, history_query_schema, binding_schema
        props["semmem_update"] = {"anyOf": [task_update_schema(), {"type": "null"}]}
        props["task_binding"] = {"anyOf": [binding_schema(), {"type": "null"}]}
        props["memory_query"]["items"]["properties"]["query"]["anyOf"].extend([query_schema(), history_query_schema()])
        result["parameters"]["required"] += ["semmem_update", "task_binding"]
    result["description"] += " In review-stmem wrap the action in action. A memory_query reads spatial history without executing motion."
    return result


def runtime_tool(runtime) -> dict:
    """The tool of a runtime's teacher, for its review method's arms (and whether they have a gripper): the steps of
    `tool.schema` (oeh_policy.decision.tool_service) in the order its step table declares, each filled by the step row
    active for this configuration (E7)."""
    from .. import plugins
    from ..decision.tool_service import run
    return run(plugins.HOST, runtime.cfg, runtime)


# The configuration mode's tool: tool.schema's first step (oeh_policy.decision.tool_review). It branches on the
# configuration mode, which stays core until lane G (docs/plugin-protocol.md R9.2).
def _runtime_tool(runtime) -> dict:
    from ..review import tool_spec
    from ..teacher import runtime_limits
    from ..memory.task_tree import policy_name
    original = tool_spec(runtime.method.arms, getattr(runtime.method, "gripper", True))
    if runtime.cfg["mode"] not in {"review-stmem", "planner"}:
        return original  # the gen72 Review's tool: steps keep their own description, out-of-range is refused
    limits=runtime_limits(runtime)
    steps=original["parameters"]["properties"]["steps"]
    steps.update(minimum=1,
        description=f"student 1..{limits['student_max_steps']}; edit/eef 1..{limits['correction_max_steps']}; home 1..{limits['home_max_steps']}. Student/edit are also capped by candidate rows. Excess positive steps are truncated to the bound; fewer steps execute as requested, never padded.")
    if runtime.cfg["mode"] in {"review-stmem", "planner"}:
        is_tree = policy_name(runtime.cfg.get("semmem")) == "hierarchical-policy"
        result = memory_tool(original, task_tree=is_tree)
        from .config import reset_settings
        settings = reset_settings(runtime.cfg.get('review', {}).get('teacher', {}))
        if settings and settings.get('strategy') == 'stage-reset-v1':
            result['parameters']['properties']['action']['anyOf'].append(control_schema())
        if runtime.cfg['mode'] == 'planner':
            from ..planner import decorate_tool
            result = decorate_tool(result)
            from .after_action import schema as after_schema
            result['parameters']['properties']['after_action'] = after_schema(
                reset=bool(settings and settings.get('strategy') == 'stage-reset-v1'))
            result['parameters']['required'].append('after_action')
            from ..active_view import enabled, query_schema, motion_schema
            if enabled(runtime.cfg):
                actions = result['parameters']['properties']['action']['anyOf']
                actions.extend([query_schema(), motion_schema(actions[0]['properties']['assessment'])])
        from ..planner_code import enabled as code_enabled, action_schema as code_schema
        if code_enabled(runtime.cfg):
            result['parameters']['properties']['action']['anyOf'].append(
                code_schema(limits,result['parameters']['properties']['action']['anyOf'][0]['properties']['assessment']))
        from ..planner_python_cells import enabled as cells_enabled, action_schema as cells_schema
        if cells_enabled(runtime.cfg):
            result["parameters"]["properties"]["action"]["anyOf"].append(cells_schema(runtime.cfg))
        # The geometry query's action (scene.geometry_query): its Provider through the host, when the query is offered.
        from .. import plugins
        from ..perception import geometry_query_definition as geometry
        provider = geometry.offered(plugins.HOST, runtime.cfg)
        if provider is not None:
            result["parameters"]["properties"]["action"]["anyOf"].append(provider.query_schema())
        return result
    return original



def control_schema():
    return {'type': 'object', 'additionalProperties': False,
            'properties': {'kind': {'type': 'string', 'enum': ['context_control']},
                           'operation': {'type': 'string', 'enum': ['reset']},
                           'request_id': {'type': 'string', 'minLength': 1},
                           'expected_epoch': {'type': 'integer', 'minimum': 0},
                           'execution_history_start_time_s': {'type': ['number', 'null'], 'minimum': 0,
                               'description': 'Episode simulation seconds; null defaults to current node start. You may request earlier, never later than that start.'},
                           'reason': {'type': 'string', 'minLength': 1, 'maxLength': 800}},
            'required': ['kind', 'operation', 'request_id', 'expected_epoch', 'execution_history_start_time_s', 'reason']}
