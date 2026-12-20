"""Provider of the Service Definition `tool.schema` (oeh_policy.decision.tool_service): the step `review-rescue`, the review
rescue cell. Row `tool.schema.review_rescue_cell`.

Function form (docs/plugin-protocol.md R1.8). A thin row over oeh_policy.review_rescue_cell, which this lane does not edit (it
is decision.cell's, lane G / L4): under its switch (`review.rescue_cell: true`, review_rescue_cell.enabled) the step is
review_rescue_cell.decorate_tool(tool, cfg) as it is, which reads the rescue cell's own keys (rescue_cell_rows,
takeover_program and its observed_only, rescue_auto.model, the model-callable rescue_skills) and itself calls
review_progress.decorate_tool under review.rescue_progress. That inner call is where this seam stops: the rescue progress
watch is no step of its own. Without the switch the step passes the tool on unchanged, as the hard-coded chain did.

Active for every configuration (the step is required; the switch decides inside it). It listens on the waterfall event
without providing SERVICE (R3.2). The row lowers to no key; its validator runs the definition's composition check.
"""
from .tool_service import ROW_PREFIX

NAME = "review_rescue_cell"
ROW = ROW_PREFIX + NAME
STEP = "review-rescue"


def enabled(cfg) -> bool:
    """Always: the step is in every composition; review.rescue_cell decides whether it changes the tool."""
    return True


def validate_config(cfg):
    """The definition's composition check (tool_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .tool_service import check
    check(plugins.HOST, cfg)


def tool(value, runtime):
    """The tool with the rescue cell (and, inside its decorator, the rescue progress watch) when review.rescue_cell is on,
    else the tool as given."""
    from ..review_rescue_cell import enabled as rescue_enabled, decorate_tool
    return decorate_tool(value, runtime.cfg) if rescue_enabled(runtime.cfg) else value
