"""One packaged, human-reviewable source for the initial module/LLM protocol."""
from importlib.resources import files
import re

# Opt-in sections of the contract, sent only with their runtime feature (exp/gen-experience 9d994f45: the G7 read
# path of exp/ruoshui-agent-icl, ported alone). interaction_contract() strips them, so the shared contract is unchanged.
REFERENCE_SECTIONS = ("q2-experience", "decision-refs", "review-judgement", "review-rescue", "review-rescue-progress")


def reference_section(name):
    """Extract one opt-in contract without introducing a second prompt source."""
    if name not in REFERENCE_SECTIONS:
        raise ValueError("unknown reference contract section")
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    start, end = f'<!-- {name}:start -->', f'<!-- {name}:end -->'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"canonical {name} section missing or ambiguous")
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def has_v2_experience(runtime):
    store = getattr(runtime, "notes", None) or {}
    return any(note.get("schema") == "oeh.task_note.v2" for note in store.get("notes", []))


def interaction_contract(*, task_tree=False, planner=False):
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    text = re.sub(r'<!-- (?:reset-policy|stage-reset|stage-capacity-optout|token-controlled-turn|response-timing|planner|planner-wait|active-view|endpoint-feedback|configured-execution-limits|provider-delivery|active-view-acquisition|geometry-query|planner-code|planner-python-cell-long|planner-python-cell-locate|planner-python-cell|planner-wam-default|q2-experience|decision-refs|review-judgement|review-rescue|review-rescue-progress):start -->.*?<!-- (?:reset-policy|stage-reset|stage-capacity-optout|token-controlled-turn|response-timing|planner|planner-wait|active-view|endpoint-feedback|configured-execution-limits|provider-delivery|active-view-acquisition|geometry-query|planner-code|planner-python-cell-long|planner-python-cell-locate|planner-python-cell|planner-wam-default|q2-experience|decision-refs|review-judgement|review-rescue|review-rescue-progress):end -->\s*', '', text, flags=re.S)
    text = re.sub(r'<!-- review-only:start -->(.*?)<!-- review-only:end -->',
                  lambda match: '' if planner else match.group(1), text, flags=re.S)
    start, end = '<!-- task-tree:start -->', '<!-- task-tree:end -->'
    before, rest = text.split(start, 1)
    task_section, after = rest.split(end, 1)
    return re.sub(r'<!-- module-description:(?:start|end) -->\n?', '',
                  before + (task_section if task_tree else '') + after).strip()


def reset_contract(*, staged=False, enforce_budget=True):
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    name = 'stage-reset' if staged else 'reset-policy'
    contract = text.split(f'<!-- {name}:start -->', 1)[1].split(f'<!-- {name}:end -->', 1)[0].strip()
    if staged and enforce_budget is False:
        contract += '\n\n' + text.split('<!-- stage-capacity-optout:start -->', 1)[1].split('<!-- stage-capacity-optout:end -->', 1)[0].strip()
    return contract


def token_controlled_turn_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- token-controlled-turn:start -->', 1)[1].split('<!-- token-controlled-turn:end -->', 1)[0].strip()


def response_timing_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- response-timing:start -->', 1)[1].split('<!-- response-timing:end -->', 1)[0].strip()


def planner_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- planner:start -->', 1)[1].split('<!-- planner:end -->', 1)[0].strip()


def active_view_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- active-view:start -->', 1)[1].split('<!-- active-view:end -->', 1)[0].strip()


def planner_wait_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- planner-wait:start -->', 1)[1].split('<!-- planner-wait:end -->', 1)[0].strip()


def endpoint_feedback_contract():
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    return text.split('<!-- endpoint-feedback:start -->', 1)[1].split('<!-- endpoint-feedback:end -->', 1)[0].strip()


def module_description(*, task_tree=False):
    """Purpose/ownership only; interactive actions are composed by Context."""
    text = files('oeh_policy').joinpath('llm_interaction_contract.md').read_text(encoding='utf-8')
    start, end = '<!-- task-tree:start -->', '<!-- task-tree:end -->'
    before, rest = text.split(start, 1)
    section, after = rest.split(end, 1)
    text = before + (section if task_tree else '') + after
    return "\n\n".join(part.strip() for part in re.findall(
        r'<!-- module-description:start -->(.*?)<!-- module-description:end -->', text, flags=re.S))


def geometry_query_contract():
    text = files("oeh_policy").joinpath("llm_interaction_contract.md").read_text(encoding="utf-8")
    return text.split("<!-- geometry-query:start -->", 1)[1].split("<!-- geometry-query:end -->", 1)[0].strip()


def planner_code_contract():
    text = files("oeh_policy").joinpath("llm_interaction_contract.md").read_text(encoding="utf-8")
    return text.split("<!-- planner-code:start -->", 1)[1].split("<!-- planner-code:end -->", 1)[0].strip()


def planner_wam_default_contract():
    text = files("oeh_policy").joinpath("llm_interaction_contract.md").read_text(encoding="utf-8")
    return text.split("<!-- planner-wam-default:start -->", 1)[1].split("<!-- planner-wam-default:end -->", 1)[0].strip()


def planner_python_cells_contract(cfg=None):
    text = files("oeh_policy").joinpath("llm_interaction_contract.md").read_text(encoding="utf-8")
    cells = text.split("<!-- planner-python-cell:start -->", 1)[1].split("<!-- planner-python-cell:end -->", 1)[0].strip()
    from .planner_python_cells import max_rows
    from .perception.public_locate import enabled as locate_enabled
    if cfg is not None and locate_enabled(cfg):
        cells += "\n" + text.split("<!-- planner-python-cell-locate:start -->", 1)[1].split(
            "<!-- planner-python-cell-locate:end -->", 1)[0].strip()
    rows = 4 if cfg is None else max_rows(cfg)
    if rows == 4:
        return cells
    # Long cells: the cap4 text with its total and v1 limit replaced, plus the long-cell section.
    cap4_total, cap4_limit = "total0..4 Native rows", " This v1 is limited to four total rows and supplies no longer-horizon efficiency guarantee."
    if cells.count(cap4_total) != 1 or cells.count(cap4_limit) != 1:
        raise ValueError("canonical cap4 Python-cell contract changed")
    long = text.split("<!-- planner-python-cell-long:start -->", 1)[1].split("<!-- planner-python-cell-long:end -->", 1)[0].strip()
    return (cells.replace(cap4_total, "total0..{} Native rows".format(rows)).replace(cap4_limit, "")
            + "\n" + long.replace("{rows}", str(rows)))
