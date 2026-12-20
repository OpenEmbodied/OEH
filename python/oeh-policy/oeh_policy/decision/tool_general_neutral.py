"""Provider of the Service Definition `tool.schema` (oeh_policy.decision.tool_service): the step `general-neutral`, the
general profile's neutral tool texts. Row `tool.schema.general_neutral`.

Function form (docs/plugin-protocol.md R1.8). A thin row over oeh_policy.general.profile, unchanged: under its switch
(`review.profile: general`, general.profile.enabled) the step is general.profile.neutral (the tool's texts name the base
policy, not an earlier base model); otherwise it passes the tool on unchanged. It is the last step, where v0.1 called
neutral() at the end of the hard-coded chain, so the bytes of the tool are the same as v0.1's.

Active for every configuration (the step is required; the switch decides inside it). It listens on the waterfall event
without providing SERVICE (R3.2). The row lowers to no key; its validator runs the definition's composition check.
"""
from .tool_service import ROW_PREFIX

NAME = "general_neutral"
ROW = ROW_PREFIX + NAME
STEP = "general-neutral"


def enabled(cfg) -> bool:
    """Always: the step is in every composition; review.profile decides whether it changes the tool."""
    return True


def validate_config(cfg):
    """The definition's composition check (tool_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .tool_service import check
    check(plugins.HOST, cfg)


def tool(value, runtime):
    """The tool with neutral texts under the general profile, else the tool as given."""
    from ..general.profile import enabled as general_enabled, neutral
    return neutral(value) if general_enabled(runtime.cfg) else value
