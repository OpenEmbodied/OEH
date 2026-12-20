"""Provider of the Service Definition `decision.prompt` (oeh_policy.decision.prompt_service): the frozen interaction contract's
sections. Row `decision.prompt.llm_contract`.

Function form (docs/plugin-protocol.md R1.8). The text stays where it is: oeh_policy/llm_interaction_contract.md, cut by
oeh_policy.llm_contract's functions, both unchanged (llm_contract.py is in the runtime's source_sha256). This module
answers the collect event with the sections a runtime's prompt carries: the chain context_controller.initial_prompt spelled
out on the trunk before E6 (ac10d2d83), each section under the same switch, read by the same function, in the same order of
evaluation. The slot table (place and separators) is the definition's.

Active for every configuration: it is the default Provider of every slot, so a configuration without its row is unchanged.
The row lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition
check (prompt_service.check), so an ambiguous section composition is refused before start whether or not this row is
composed.
"""
from .prompt_service import ROW_PREFIX

NAME = "llm_contract"
ROW = ROW_PREFIX + NAME
SLOTS = ("response-timing", "context-reset", "token-controlled-turn", "q2-experience", "decision-refs", "review-judgement",
         "review-rescue", "review-rescue-progress")


def enabled(cfg) -> bool:
    """Every configuration but the general profile's, whose slots the row decision.prompt.general fills (with nothing)."""
    from ..general.profile import enabled as general_enabled
    return not general_enabled(cfg)


def validate_config(cfg):
    """The definition's composition check (prompt_service.check): no slot claimed twice, no required slot unfilled, no
    listener that is no section Provider. It changes nothing in the configuration."""
    from .. import plugins
    from .prompt_service import check
    check(plugins.HOST, cfg)


def sections(runtime):
    """The contract's sections this runtime's prompt carries, as ((slot, text), ...). Each switch and each text are the ones
    context_controller.initial_prompt used, evaluated in its order."""
    found = []
    from ..context.response_timing import enabled as timing_enabled
    if timing_enabled(runtime):
        from ..llm_contract import response_timing_contract
        found.append(("response-timing", response_timing_contract()))
    selected = runtime.cfg.get('review', {}).get('teacher', {}).get('context_policy')
    if selected == 'reset-policy' or isinstance(selected, dict):
        from ..llm_contract import reset_contract
        found.append(("context-reset", reset_contract(staged=isinstance(selected, dict),
            enforce_budget=selected.get('enforce_budget', True) if isinstance(selected, dict) else True)))
    teacher = runtime.cfg.get('review', {}).get('teacher', {})
    if 'request_timeout_s' in teacher and teacher['request_timeout_s'] is None:
        from ..llm_contract import token_controlled_turn_contract
        found.append(("token-controlled-turn", token_controlled_turn_contract()))
    # G7 (review.notes_store with v2 experience): the q2-experience section. Without v2 notes it is absent.
    from ..llm_contract import has_v2_experience, reference_section
    if has_v2_experience(runtime):
        found.append(("q2-experience", reference_section('q2-experience')))
    from ..flywheel_refs import enabled as refs_enabled
    if refs_enabled(runtime.cfg):
        found.append(("decision-refs", reference_section('decision-refs')))
    from ..review_judgement import enabled as judgement_enabled
    if judgement_enabled(runtime.cfg):
        found.append(("review-judgement", reference_section('review-judgement')))
    from ..review_rescue_cell import enabled as rescue_enabled
    if rescue_enabled(runtime.cfg):
        found.append(("review-rescue", reference_section('review-rescue')))
    from ..review_progress import enabled as progress_enabled
    if progress_enabled(runtime.cfg):
        found.append(("review-rescue-progress", reference_section('review-rescue-progress')))
    return tuple(found)
