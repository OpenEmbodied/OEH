"""Provider of the Service Definition `tool.schema` (oeh_policy.decision.tool_service): the step `decision-refs`, the flywheel's
decision references. Row `tool.schema.decision_refs`.

Function form (docs/plugin-protocol.md R1.8). A thin row over oeh_policy.flywheel_refs, unchanged: under its switch
(`review.decision_refs: true`, flywheel_refs.enabled) the step is flywheel_refs.decorate_tool (the required `decision_refs`
parameter); otherwise it passes the tool on unchanged, as the hard-coded chain did.

Active for every configuration (the step is required; the switch decides inside it). It listens on the waterfall event
without providing SERVICE (R3.2). The row lowers to no key; its validator runs the definition's composition check.
"""
from .tool_service import ROW_PREFIX

NAME = "decision_refs"
ROW = ROW_PREFIX + NAME
STEP = "decision-refs"


def enabled(cfg) -> bool:
    """Always: the step is in every composition; review.decision_refs decides whether it changes the tool."""
    return True


def validate_config(cfg):
    """The definition's composition check (tool_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .tool_service import check
    check(plugins.HOST, cfg)


def tool(value, runtime):
    """The tool with the decision references when review.decision_refs is on, else the tool as given."""
    from ..flywheel_refs import enabled as refs_enabled, decorate_tool
    return decorate_tool(value) if refs_enabled(runtime.cfg) else value
