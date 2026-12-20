"""Provider of the Service Definition `tool.schema` (oeh_policy.decision.tool_service): the step `review-judgement`, the review
teacher's judgement of the fresh proposal. Row `tool.schema.review_judgement`.

Function form (docs/plugin-protocol.md R1.8). A thin row over oeh_policy.review_judgement, unchanged: under its switch
(`review.judgement: true`, review_judgement.enabled) the step is review_judgement.decorate_tool (the required `judgement`
parameter); otherwise it passes the tool on unchanged, as the hard-coded chain did.

Active for every configuration (the step is required; the switch decides inside it). It listens on the waterfall event
without providing SERVICE (R3.2). The row lowers to no key; its validator runs the definition's composition check.
"""
from .tool_service import ROW_PREFIX

NAME = "review_judgement"
ROW = ROW_PREFIX + NAME
STEP = "review-judgement"


def enabled(cfg) -> bool:
    """Always: the step is in every composition; review.judgement decides whether it changes the tool."""
    return True


def validate_config(cfg):
    """The definition's composition check (tool_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .tool_service import check
    check(plugins.HOST, cfg)


def tool(value, runtime):
    """The tool with the judgement when review.judgement is on, else the tool as given."""
    from ..review_judgement import enabled as judgement_enabled, decorate_tool
    return decorate_tool(value) if judgement_enabled(runtime.cfg) else value
