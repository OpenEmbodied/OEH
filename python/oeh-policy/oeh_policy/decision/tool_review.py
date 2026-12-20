"""Provider of the Service Definition `tool.schema` (oeh_policy.decision.tool_service): its first step, `review`, the review
teacher's tool of the configuration mode. Row `tool.schema.review`.

Function form (docs/plugin-protocol.md R1.8). The tool is built where it was: oeh_policy.context.action_contract._runtime_tool,
unchanged (review.tool_spec for the method's arms and gripper; under review-stmem and planner the bounded steps, the memory
tool, the context control and, under planner, planner.decorate_tool, the after-action choice and the active view; then the
planner code, the python cells and the geometry query). It branches on the configuration mode, which stays core until lane G
(R9.2), so the mode's own additions stay inside this step. This module answers the waterfall's first step with it.

Active for every configuration: the step is required and this row is its Provider, so a configuration without its row is
unchanged. It provides SERVICE (one active Provider per key, R3.2); the decorator steps' rows listen without providing it.
The row lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition
check (tool_service.check), so an ambiguous tool composition is refused before start whether or not this row is composed.
"""
from .tool_service import ROW_PREFIX

NAME = "review"
ROW = ROW_PREFIX + NAME
STEP = "review"


def enabled(cfg) -> bool:
    """Always: the configuration mode's tool is the first step of every configuration."""
    return True


def validate_config(cfg):
    """The definition's composition check (tool_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .tool_service import check
    check(plugins.HOST, cfg)


def tool(value, runtime):
    """The configuration mode's tool for this runtime. The first step receives no tool (None) and makes it."""
    from ..context.action_contract import _runtime_tool
    return _runtime_tool(runtime)
