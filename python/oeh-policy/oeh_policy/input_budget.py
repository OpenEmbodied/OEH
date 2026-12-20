"""Cross-process input reservation ledger, including unreported/failed requests.

Provider of the Service Definition `context.budget` (oeh_policy.context.budget_service), row `context.budget.input`.
Function form (docs/plugin-protocol.md R1.8): `enabled`, `validate_config`, NAME, CAPABILITIES, `ledger` (an InputBudget)
and `validate_block`, the check of review.teacher.input_context that oeh_policy.contracts.validate_review ran itself before;
it still runs there, at the same place, with the same texts. The module stays at the package's top level, so this code stays
inside source_sha256 and the frozen identity_files (R7.6 rule 5).

The flat key turns the ledger on, as before: review.teacher.input_context given, its enforce_budget not false, and no
review.llm_token_budget (which, when set, is the episode's budget instead). The row lowers to no key; it records the budget in
`plugins.composed`, and a row the flat keys do not turn on is refused before start.
"""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import uuid

from .context.budget_service import BudgetExhausted, ROW_PREFIX

NAME = "input"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "config_key": "review.teacher.input_context",
    "ledger_file": "input-budget.json",
    "wraps_client": False,  # the teacher reserves an estimate before each call and settles the reported usage after it
}


class InputBudgetExceeded(BudgetExhausted, RuntimeError):pass


class InputBudget:
    def __init__(self,path,cfg):self.path,self.cfg=Path(path),cfg

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a+', encoding="utf-8") as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
            raw=f.read();state=json.loads(raw) if raw else {'schema':'oeh.input-budget.v1','requests':{},'blocked':False}
            try:yield state
            finally:
                f.seek(0);f.truncate();json.dump(state,f);f.flush();fcntl.flock(f,fcntl.LOCK_UN)

    def reserve(self,channel,estimate):
        cap=self.cfg[channel+'_call_input_limit'];call_limit=self.cfg[channel+'_call_limit']
        with self.transaction() as state:
            rows=list(state['requests'].values())
            if state['blocked'] or estimate>cap or sum(x['channel']==channel for x in rows)>=call_limit or sum(x['charged'] for x in rows)+cap>self.cfg['episode_input_limit']:
                raise InputBudgetExceeded('input budget exhausted or per-call estimate exceeds cap')
            rid=uuid.uuid4().hex
            state['requests'][rid]={'channel':channel,'reserved':cap,'charged':cap,'estimate':estimate,'status':'reserved_or_usage_unreported'}
        return rid

    def settle(self,rid,usage):
        reported=usage.get('input_tokens') if isinstance(usage,dict) else None
        if type(reported) is not int or reported<0:return
        with self.transaction() as state:
            row=state['requests'][rid];row.update(charged=max(reported,row['reserved']),reported_input=reported,reported_output=usage.get('output_tokens') or 0,status='reported')
            # Keep the whole reservation; never spend expected savings on extra calls.
            if (reported>row['reserved'] or sum(r['charged'] for r in state['requests'].values())>self.cfg['episode_input_limit']
                    or sum(r['charged']+r.get('reported_output',0) for r in state['requests'].values())>self.cfg['episode_input_limit']+self.cfg.get('output_allowance',0)):state['blocked']=True


# --- the Provider (context.budget)

def _blocks(cfg):
    """(review block, its teacher's input_context block): either None when absent or not a mapping."""
    review = cfg.get("review") if isinstance(cfg, dict) else None
    if not isinstance(review, dict):
        return None, None
    teacher = review.get("teacher")
    bounded = teacher.get("input_context") if isinstance(teacher, dict) else None
    return review, bounded if isinstance(bounded, dict) else None


def enabled(cfg) -> bool:
    """The ledger runs: review.teacher.input_context is given, its enforce_budget is not false, and no
    review.llm_token_budget is set. The predicate TeacherBrain built its ledger by, unchanged."""
    review, bounded = _blocks(cfg)
    return bool(bounded) and bool(bounded.get("enforce_budget", True)) and not review.get("llm_token_budget")


def validate_config(cfg):
    """A composed row records the episode's input ledger: refused when the flat keys do not turn the ledger on, so a row never
    reads as a switch that did nothing. Before validate_review normalizes the blocks a given block counts, an empty one
    included (validation fills it); after it, this is enabled(cfg). No row, nothing checked."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    review, _ = _blocks(cfg)
    teacher = review.get("teacher") if review is not None else None
    given = teacher.get("input_context") if isinstance(teacher, dict) else None
    if not isinstance(teacher, dict) or "input_context" not in teacher:
        why = "review.teacher.input_context is not given"
    elif isinstance(given, dict) and given.get("enforce_budget", True) is False:
        why = "review.teacher.input_context.enforce_budget is false (projection only)"
    elif review.get("llm_token_budget") is not None:
        why = "review.llm_token_budget is set, and the LLM cutoff is the episode's budget then"
    else:
        return
    raise ValueError(f"plugin {ROW} records the episode's input ledger, but {why}: give review.teacher.input_context "
                     f"(enforce_budget not false) without review.llm_token_budget, or drop the row")


def ledger(path, cfg):
    """The episode's ledger in the file `path`, configured by review.teacher.input_context of the validated `cfg`."""
    return InputBudget(path, cfg["review"]["teacher"]["input_context"])


def validate_block(review, teacher, capable):
    """review.teacher.input_context (the `validate` of the default estimate, context.estimate: the block's settings are the
    estimate's), the transport that can bound its input, and the periodic context reset it turns off. Moved from
    oeh_policy.contracts.validate_review, which calls it at the same place: `teacher` is updated in place; `review` is not
    read."""
    from . import plugins
    from .context import estimate_service as estimation
    teacher["input_context"] = estimation.default(plugins.HOST).validate(teacher["input_context"])
    if not capable["bounded_input"] or (
            teacher["max_attempts"] != 1 and not capable["exact_replay_retry"]):
        raise ValueError("bounded input requires Codex/Responses; only Codex retries (exact replay)")
    teacher["context_reset_every"] = 0
