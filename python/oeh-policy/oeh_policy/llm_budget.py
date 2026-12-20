"""One episode's LLM input+output cutoff, scaled by its configured native-step allowance.

Provider of the Service Definition `context.budget` (oeh_policy.context.budget_service), row `context.budget.llm`, the second
budget after the input ledger. Function form (docs/plugin-protocol.md R1.8): `enabled`, `validate_config`, NAME, CAPABILITIES,
`ledger` (an EpisodeLLMBudget), `wrap` (a BudgetedClient: this budget wraps the transport client and charges every attempt
itself) and `validate_block`, the check of review.llm_token_budget against the teacher's transport that
oeh_policy.contracts.validate_review ran itself before; it still runs there, at the same place, with the same text. The module
stays at the package's top level, so this code stays inside source_sha256 and the frozen identity_files (R7.6 rule 5).

BudgetedClient estimates every attempt through the Service Definition `context.estimate` (oeh_policy.context.estimate_service,
F5): the default estimate, and the transport capability thread_history of the request body's `transport` field, where it
imported oeh_policy.context.input_context and tested the name `codex_app_server` before.

The flat key turns the cutoff on, as before: review.llm_token_budget set. The row lowers to no key; it records the budget in
`plugins.composed`, and a row the flat key does not turn on is refused before start. LLMTokenBudgetExceeded keeps its name
(oeh_policy.runtime catches it by that name) and derives from the definition's BudgetExhausted, which the teacher catches.
"""
from contextlib import contextmanager
import copy
import fcntl
import json
from pathlib import Path
import threading
import uuid

from .context.budget_service import BudgetExhausted, ROW_PREFIX

NAME = "llm"
ROW = ROW_PREFIX + NAME

CAPABILITIES = {
    "config_key": "review.llm_token_budget",
    "ledger_file": "llm-token-budget.json",
    "wraps_client": True,  # wrap() returns the BudgetedClient the teacher calls instead of the transport client
}


class LLMTokenBudgetExceeded(BudgetExhausted):
    pass


def validate(value):
    allowed={'limit','reference_steps','on_exceed','output_reserve','unknown_input_reserve','scaling'}
    if not isinstance(value,dict) or set(value)-allowed:
        raise ValueError('unknown review.llm_token_budget settings')
    result={'limit':7000000,'reference_steps':700,'on_exceed':'stop',
            'output_reserve':8192,'unknown_input_reserve':25000,**copy.deepcopy(value)}
    if result['on_exceed']!='stop':raise ValueError('LLM token cutoff currently supports explicit episode stop')
    for key in ('limit','reference_steps','output_reserve','unknown_input_reserve'):
        if type(result[key]) is not int or result[key]<1:
            raise ValueError('positive integer llm_token_budget.'+key+' required')
    scaling=result.get('scaling')
    if 'scaling' in result:
        if (not isinstance(scaling,dict) or set(scaling)!={'base_limit','reference_steps','native_step_limit'}
                or any(type(v) is not int or v<1 for v in scaling.values())
                or scaling['reference_steps']!=result['reference_steps']
                or result['limit']!=scaling['base_limit']*scaling['native_step_limit']//scaling['reference_steps']):
            raise ValueError('inconsistent LLM token budget scaling provenance')
    return result


def resolve(value,native_step_limit):
    """Freeze a total episode limit proportional to its configured native-step allowance.

    Revalidation/refreezing uses the original base, never scales the resolved limit twice.
    The allowance is fixed before the episode, not unlocked by executing more steps.
    """
    cfg=validate(value)
    if type(native_step_limit) is not int or native_step_limit<1:
        raise ValueError('positive integer native_step_limit required for LLM token scaling')
    base=cfg.get('scaling',{}).get('base_limit',cfg['limit'])
    cfg['limit']=base*native_step_limit//cfg['reference_steps']
    cfg['scaling']={'base_limit':base,'reference_steps':cfg['reference_steps'],'native_step_limit':native_step_limit}
    return validate(cfg)


class EpisodeLLMBudget:
    def __init__(self,path,cfg):self.path,self.cfg=Path(path),validate(cfg)

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a+', encoding="utf-8") as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
            state=json.loads(f.read() or '{}') or {'schema':'oeh.llm-token-budget.v1','limit':self.cfg['limit'],'blocked':False,'requests':{}}
            if state['limit']!=self.cfg['limit']:raise ValueError('episode LLM token limit mismatch')
            basis=self.cfg.get('scaling')
            if state.get('scaling') is not None and state['scaling']!=basis:
                raise ValueError('episode LLM token scaling basis mismatch')
            if basis is not None:state['scaling']=copy.deepcopy(basis)
            try:yield state
            finally:
                f.seek(0);f.truncate();json.dump(state,f);f.flush();fcntl.flock(f,fcntl.LOCK_UN)

    @staticmethod
    def totals(state):
        rows=state['requests'].values()
        actual=sum(r.get('input_tokens',0)+r.get('output_tokens',0) for r in rows)
        charged=sum(r['charged'] for r in rows)
        return {'reported_input_output':actual,'charged_including_unreported_and_inflight':charged}

    def status(self):
        with self.transaction() as state:
            return {k:copy.deepcopy(v) for k,v in state.items() if k!='requests'} | self.totals(state)

    def check(self):
        state=self.status()
        if state['blocked']:raise LLMTokenBudgetExceeded('episode LLM token budget stopped: '+state.get('reason','limit'))

    def reserve(self,channel,estimated_input):
        reserve=max(int(estimated_input),self.cfg['unknown_input_reserve'])+self.cfg['output_reserve']
        with self.transaction() as state:
            if state['blocked']:raise LLMTokenBudgetExceeded('episode LLM token budget already stopped')
            if self.totals(state)['charged_including_unreported_and_inflight']+reserve>state['limit']:
                state.update(blocked=True,reason='insufficient_request_reserve')
                raise LLMTokenBudgetExceeded('episode LLM token budget lacks request reserve')
            rid=uuid.uuid4().hex
            state['requests'][rid]={'channel':channel,'reserved':reserve,'charged':reserve,'status':'inflight'}
            return rid

    def update(self,rid,usage,*,finished=False):
        with self.transaction() as state:
            row=state['requests'][rid]
            if isinstance(usage,dict):
                for key in ('input_tokens','output_tokens'):
                    if type(usage.get(key)) is int and usage[key]>=0:row[key]=max(row.get(key,0),usage[key])
                cached=(usage.get('input_tokens_details') or {}).get('cached_tokens')
                if type(cached) is int:row['cached_input_subset']=max(row.get('cached_input_subset',0),cached)
            actual=row.get('input_tokens',0)+row.get('output_tokens',0)
            known='input_tokens' in row and 'output_tokens' in row
            row['charged']=actual if finished and known else max(row['reserved'],actual)
            row['status']='reported' if finished and known else 'usage_unreported' if finished else 'inflight'
            if self.totals(state)['reported_input_output']>=state['limit']:
                state.update(blocked=True,reason='reported_input_output_limit')
            elif self.totals(state)['charged_including_unreported_and_inflight']>=state['limit']:
                state.update(blocked=True,reason='charged_input_output_limit')
            return state['blocked']


class BudgetedClient:
    """Wrap the authenticated transport; Codex additionally checks every retry/usage event.

    Failed operations without usage retain their reserve. A shared stop signals all
    in-flight clients and prohibits every new model request. No policy fallback runs.
    """
    def __init__(self,client,budget,channel,prompt,tool=None):
        self.client,self.budget,self.channel=client,budget,channel
        self.prompt,self.tool=prompt,tool
        self.history_proxy=0

    def __getattr__(self,key):return getattr(self.client,key)

    def reset_context(self):
        self.client.reset_context();self.history_proxy=0

    def create(self,body):
        # The attempt's estimate (context.estimate): the default estimate with its default settings, through the definition.
        # A transport that keeps the thread (decision.transport capability thread_history, read from the body's `transport`
        # field) was sent only the new input: add the history's proxy.
        from oeh_policy import plugins
        from oeh_policy.context import estimate_service as estimation
        estimator=estimation.default(plugins.HOST);thread=estimation.keeps_thread(plugins.HOST,body)
        cfg=estimator.validate({});schema=self.tool or (body.get('tools') or [{'parameters':body.get('output_schema',{})}])[0]
        estimate=estimator.input_estimate(body,self.prompt,schema,cfg)
        if thread:estimate['estimated_input']+=int(self.history_proxy*cfg['tokenizer_multiplier'])
        current=[None];last_usage=[None];attempts=[0];native_turns=[0]
        stop=threading.Event()
        def begin():
            if current[0] is not None:self.budget.update(current[0],last_usage[0],finished=True)
            current[0]=self.budget.reserve(self.channel,estimate['estimated_input']);last_usage[0]=None;attempts[0]+=1
        def progress(usage):
            last_usage[0]=usage
            if self.budget.update(current[0],usage):raise LLMTokenBudgetExceeded('episode LLM input+output cutoff reached')
        def monitor():
            while not stop.wait(.1):
                if self.budget.status()['blocked']:
                    closed=getattr(self.client,'closed',None)
                    if closed is not None:closed.set()
                    return
        def before_turn():
            if native_turns[0]:begin()
            else:self.budget.check()
            native_turns[0]+=1
        # The transport that keeps the thread is the Codex app-server, which runs the model turns of one create() itself and
        # reports each turn's usage: charge every turn (thread_history has the truth values of the name test it replaces).
        codex=thread
        self.budget.check();begin()
        if codex:
            self.client.before_model_turn=before_turn
            self.client.model_usage_observer=progress
        watcher=threading.Thread(target=monitor,name='oeh-llm-token-cutoff',daemon=True);watcher.start()
        try:
            data,errors=self.client.create(body)
            # Stand-in clients can implement Codex's body without native hooks.
            if current[0] is None:begin()
            usage=data.get('usage') or {};last_usage[0]=usage
            blocked=self.budget.update(current[0],usage,finished=True);current[0]=None
            output=data.get('output',[])
            raw='\n'.join(i.get('arguments','') for i in output if i.get('type')=='function_call') if codex else output
            self.history_proxy+=estimate['parts']['current_input']+estimate['parts']['images_estimate']+estimator.text_tokens(raw)
            if blocked:raise LLMTokenBudgetExceeded('episode LLM input+output cutoff reached')
            return data,errors
        except BaseException:
            if current[0] is not None:self.budget.update(current[0],last_usage[0],finished=True)
            raise
        finally:
            stop.set();watcher.join(.2)
            if codex:
                self.client.before_model_turn=None;self.client.model_usage_observer=None


# --- the Provider (context.budget)

def _review(cfg):
    """The review block, or None when absent or not a mapping."""
    review = cfg.get("review") if isinstance(cfg, dict) else None
    return review if isinstance(review, dict) else None


def enabled(cfg) -> bool:
    """The cutoff runs: review.llm_token_budget is set. The predicate TeacherBrain wrapped its client by (and the runtime and
    the stmem semantic channel build their EpisodeLLMBudget by), unchanged. The input ledger's `enabled` is false whenever this
    is true, so the two are never active together (R3.2)."""
    review = _review(cfg)
    return review is not None and bool(review.get("llm_token_budget"))


def validate_config(cfg):
    """A composed row records the episode's LLM cutoff: refused when the flat key does not turn the cutoff on, so a row never
    reads as a switch that did nothing. Before validate_review normalizes the block a given block counts, an empty one included
    (validation fills it); after it, this is enabled(cfg). No row, nothing checked."""
    spec = cfg.get("plugins")
    if not (isinstance(spec, dict) and ROW in spec.get("composed", ())):
        return
    review = _review(cfg)
    if review is not None and review.get("llm_token_budget") is not None:
        return
    raise ValueError(f"plugin {ROW} records the episode's LLM token cutoff, but review.llm_token_budget is not given: give "
                     f"review.llm_token_budget, or drop the row")


def ledger(path, cfg):
    """The episode's cutoff in the file `path`, configured by review.llm_token_budget of the validated `cfg`."""
    return EpisodeLLMBudget(path, cfg["review"]["llm_token_budget"])


def wrap(client, ledger, channel, prompt, tool=None):
    """The client the teacher calls instead of the transport client: every attempt is charged to `ledger`."""
    return BudgetedClient(client, ledger, channel, prompt, tool)


def validate_block(review, teacher, capable):
    """review.llm_token_budget needs a transport that reports its token use per attempt (capability token_budget), one attempt
    per call and the Python channel. Moved from oeh_policy.contracts.validate_review, which calls it at the same place, with
    the same text; `review` and `teacher` are not changed. The block itself is normalized earlier in validate_review (validate)
    and scaled to the native-step allowance in contracts.validate_config (resolve), where they ran before: moving either here
    would change which error a configuration with two faults reports first."""
    if not capable["token_budget"] or teacher["max_attempts"]!=1 or teacher.get("channel","python")!="python":
        raise ValueError("episode LLM token monitor requires Python Codex/Responses with max_attempts=1")
