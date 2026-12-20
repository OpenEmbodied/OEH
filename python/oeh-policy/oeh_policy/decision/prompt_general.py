"""Provider of the Service Definition `decision.prompt` (oeh_policy.decision.prompt_service) under the general profile:
every slot, with no section. Row `decision.prompt.general`.

Function form (docs/plugin-protocol.md R1.8). Under `review.profile: general` the base prompt is the general profile's
one prompt for every task (oeh_policy.general.prompt, through context_controller._initial_prompt), which carries its own
judgement and program text; v0.1 (282b8341a) appended nothing to it. This row is active exactly then, in place of
decision.prompt.llm_contract (whose switch is off then), and answers no section, so the prompt is v0.1's bytes.
"""
from .prompt_service import ROW_PREFIX, SLOT_NAMES

NAME = "general"
ROW = ROW_PREFIX + NAME
SLOTS = tuple(SLOT_NAMES)


def enabled(cfg) -> bool:
    """Exactly under review.profile general."""
    from ..general.profile import enabled as general_enabled
    return general_enabled(cfg)


def validate_config(cfg):
    """The definition's composition check (prompt_service.check). It changes nothing in the configuration."""
    from .. import plugins
    from .prompt_service import check
    check(plugins.HOST, cfg)


def sections(runtime):
    """No section: the general prompt is whole."""
    return ()
