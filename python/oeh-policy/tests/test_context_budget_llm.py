"""Plugin `context.budget.llm` (L6, F4): the episode's LLM input+output cutoff (oeh_policy.llm_budget), the second Provider of
the Service Definition `context.budget` (oeh_policy.context.budget_service), the first that wraps the transport client. The
teacher builds and wraps through the registry and catches the definition's BudgetExhausted; the check of review.llm_token_budget
against the teacher's transport moved from contracts.validate_review into the Provider's validate_block. Gates G1 (local, the
validation texts), G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md, and R3.2."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import input_budget, llm_budget, plugins, teacher
from oeh_policy.context import budget_service as budget
from oeh_policy.contracts import encoded, validate_config, validate_review
from oeh_policy.llm_budget import BudgetedClient, EpisodeLLMBudget, LLMTokenBudgetExceeded
from oeh_policy.plugins import registry
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'context.budget.llm'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
LLM = {'limit': 7000000}
TEXT = '^episode LLM token monitor requires Python Codex/Responses with max_attempts=1$'


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def llm_cfg(review_cfg):
    """A review configuration (Responses, max_attempts 1) whose episode runs the LLM cutoff."""
    cfg = copy.deepcopy(review_cfg)
    cfg['review']['llm_token_budget'] = dict(LLM)
    return cfg


# --- the row, the definition and the registry

def test_the_row_is_appended_last_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == (budget.SERVICE,) and row.kind == 'method' and row.inject == ()
    assert row.module == 'llm_budget' and row.package is None  # the top-level module: inside the identity (R7.6 rule 5)
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('perception.locate.fasten') > ids.index('context.budget.input')  # append-only
    assert budget.check_provider(plugins.HOST.module(row), 'llm') is llm_budget
    assert list(budget.registered(plugins.HOST)) == ['input', 'llm'] and budget.registered(plugins.HOST)['llm'] is row
    assert budget.provider(plugins.HOST, 'llm') is llm_budget and budget.provider(plugins.HOST, 'input') is input_budget


def test_the_capabilities_are_the_locked_set_and_name_the_block():
    assert list(llm_budget.CAPABILITIES) == list(budget.CAPABILITY_KEYS)
    assert llm_budget.CAPABILITIES == {'config_key': 'review.llm_token_budget', 'ledger_file': 'llm-token-budget.json',
                                       'wraps_client': True}
    assert callable(getattr(llm_budget, budget.WRAP))
    assert budget.owner(plugins.HOST, 'review.llm_token_budget') is llm_budget
    assert budget.owner(plugins.HOST, 'review.teacher.input_context') is input_budget


def test_the_exhaustion_keeps_its_name_and_derives_from_the_definitions_class(tmp_path):
    # runtime.py (frozen in phase one) imports and catches LLMTokenBudgetExceeded by this name
    assert LLMTokenBudgetExceeded.__name__ == 'LLMTokenBudgetExceeded'
    assert LLMTokenBudgetExceeded.__module__ == 'oeh_policy.llm_budget'
    assert issubclass(LLMTokenBudgetExceeded, budget.BudgetExhausted) and issubclass(LLMTokenBudgetExceeded, Exception)
    assert not issubclass(LLMTokenBudgetExceeded, RuntimeError)  # as before: a RuntimeError handler never took it
    ledger = EpisodeLLMBudget(tmp_path / 'b.json', {'limit': 10, 'output_reserve': 5, 'unknown_input_reserve': 10})
    with pytest.raises(budget.BudgetExhausted, match='^episode LLM token budget lacks request reserve$'):
        ledger.reserve('main', 1)


def test_ledger_and_wrap_are_the_classes_the_teacher_built(tmp_path, llm_cfg):
    cfg = validate_config(copy.deepcopy(llm_cfg))
    ledger = llm_budget.ledger(tmp_path / 'llm-token-budget.json', cfg)
    assert type(ledger) is EpisodeLLMBudget and ledger.path == tmp_path / 'llm-token-budget.json'
    assert ledger.cfg == cfg['review']['llm_token_budget'] and ledger.cfg['limit'] == 7000000 * 50 // 700
    client, tool = RecordingClient(), {'name': 'tool'}
    wrapped = llm_budget.wrap(client, ledger, 'main', 'the prompt', tool)
    assert type(wrapped) is BudgetedClient
    assert (wrapped.client, wrapped.budget, wrapped.channel, wrapped.prompt, wrapped.tool) == (client, ledger, 'main',
                                                                                             'the prompt', tool)
    assert llm_budget.wrap(client, ledger, 'main', 'p').tool is None


def _trunk_predicate(cfg):
    """TeacherBrain.__init__ on the trunk 8cd71ab39, verbatim: when it wrapped its client in a BudgetedClient (runtime.py:589
    and perception/stmem_perception.py:45 build their EpisodeLLMBudget by the same truth value)."""
    return bool(cfg["review"].get("llm_token_budget"))


@pytest.mark.parametrize('llm', ['absent', None, {}, LLM, {'limit': 1}, False, 0, [1], 'x'])
@pytest.mark.parametrize('block', [None, {}, {'enforce_budget': False}, {'main_call_limit': 3}])
def test_enabled_is_the_predicate_the_teacher_wrapped_its_client_by(llm, block):
    review = {'teacher': {} if block is None else {'input_context': copy.deepcopy(block)}}
    if llm != 'absent':
        review['llm_token_budget'] = copy.deepcopy(llm)
    cfg = {'review': review}
    assert llm_budget.enabled(cfg) is _trunk_predicate(cfg)
    # never both (R3.2): the input ledger is off whenever the cutoff runs
    assert not (llm_budget.enabled(cfg) and input_budget.enabled(cfg))
    chosen = budget.active(plugins.HOST, cfg)
    assert (chosen is llm_budget) is _trunk_predicate(cfg)
    assert chosen is (llm_budget if _trunk_predicate(cfg) else input_budget if input_budget.enabled(cfg) else None)


@pytest.mark.parametrize('cfg', [{}, {'review': None}, {'review': []}, {'review': {'teacher': None}}, {'mode': 'fast'}, None])
def test_enabled_never_raises_on_a_configuration_as_given(cfg):
    assert llm_budget.enabled(cfg) is False


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_what_contracts_made_it(llm_cfg, review_cfg):
    before = json.dumps(llm_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(llm_cfg))
    assert json.dumps(llm_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert cfg['review']['llm_token_budget'] == {
        'limit': 500000, 'reference_steps': 700, 'on_exceed': 'stop', 'output_reserve': 8192, 'unknown_input_reserve': 25000,
        'scaling': {'base_limit': 7000000, 'reference_steps': 700, 'native_step_limit': 50}}
    # the flat key runs the cutoff, row or not, as the transport rows are active by review.teacher.api
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, budget.SERVICE) is llm_budget
    plain = validate_config(copy.deepcopy(review_cfg))
    assert 'llm_token_budget' not in plain['review'] and plugins.service(plain, budget.SERVICE) is None


def _teacher(api='openai_responses', **extra):
    key = {'codex_app_server': 'codex_accounts_file', 'claude_code': 'claude_accounts_file'}.get(api, 'api_key_file')
    block = {'api': api, 'model': 'm', 'reasoning_effort': 'high', key: '/k', 'max_attempts': 1,
             'prices_usd_per_million': {'input': 1, 'cached_input': 1, 'output': 1}}
    if api == 'openai_chat':
        block['base_url'] = 'http://127.0.0.1:9/v1'
    return {**block, **extra}


@pytest.mark.parametrize('api, accepted', [('openai_responses', True), ('codex_app_server', True),
                                           ('anthropic_messages', False), ('claude_code', False), ('openai_chat', False)])
def test_validation_refuses_what_it_refused_with_the_same_text(api, accepted):
    for attempts, channel in ((1, 'python'), (2, 'python'), (1, 'brain')):
        given = {'llm_token_budget': {}, 'teacher': _teacher(api, max_attempts=attempts, channel=channel)}
        if accepted and attempts == 1 and channel == 'python':
            assert validate_review(given)['llm_token_budget']['limit'] == 7000000
        else:
            with pytest.raises(ValueError, match=TEXT):
                validate_review(given)


def test_the_order_of_the_checks_around_the_block_is_kept():
    """The block's normalization stays where it ran, before the teacher block exists; the transport check, now the Provider's
    validate_block, runs where it ran, after the unknown teacher settings and before the input_context block."""
    bad = {'bogus': 1}
    for review in ({'llm_token_budget': bad, 'task_protocol': 'nope', 'teacher': _teacher()},
                   {'llm_token_budget': bad, 'teacher': _teacher(nope=1)},
                   {'llm_token_budget': bad, 'teacher': 5}):
        with pytest.raises(ValueError, match='^unknown review.llm_token_budget settings$'):
            validate_review(review)
    with pytest.raises(ValueError, match=r"^unknown teacher settings: \['nope'\]$"):
        validate_review({'llm_token_budget': {}, 'teacher': _teacher(max_attempts=2, nope=1)})
    with pytest.raises(ValueError, match=TEXT):
        validate_review({'llm_token_budget': {}, 'teacher': _teacher(max_attempts=2, input_context={'x': 1})})
    with pytest.raises(ValueError, match='^unknown teacher.input_context settings$'):
        validate_review({'llm_token_budget': {}, 'teacher': _teacher(input_context={'x': 1})})
    with pytest.raises(ValueError, match='^null review.teacher.request_timeout_s does not support an episode llm_token_budget$'):
        validate_review({'llm_token_budget': {}, 'teacher': _teacher('codex_app_server', request_timeout_s=None)})


def test_validate_block_changes_nothing_it_is_given():
    review, teacher_block = {'llm_token_budget': {'limit': 5}}, _teacher()
    capable = {'token_budget': True}
    before = copy.deepcopy((review, teacher_block, capable))
    assert llm_budget.validate_block(review, teacher_block, capable) is None
    assert (review, teacher_block, capable) == before
    with pytest.raises(ValueError, match=TEXT):
        llm_budget.validate_block(review, teacher_block, {'token_budget': False})


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(llm_cfg):
    plain = validate_config(copy.deepcopy(llm_cfg))
    rowed = validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, budget.SERVICE) is llm_budget
    # an empty block is given (validation fills it), so the row is accepted on the first validation too
    empty = copy.deepcopy(llm_cfg)
    empty['review']['llm_token_budget'] = {}
    empty = validate_config({**empty, 'plugins': {'rows': [ROW]}})
    assert empty['plugins']['composed'] == [ROW_ID] and plugins.service(empty, budget.SERVICE) is llm_budget


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(llm_cfg):
    frozen = validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    assert again['review']['llm_token_budget']['limit'] == 500000  # the frozen limit is not scaled twice
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.llm_budget'
DEFINITION = 'oeh_policy.context.budget_service'
# file relative to the package -> why it still imports the Provider module, and which PR removes it
PROVIDER_IMPORTERS = {
    'contracts.py':
        'validate_review normalizes the block (llm_budget.validate) before the teacher block exists, and validate_config '
        'scales it to native_step_limit (llm_budget.resolve); the definition has one validate_block hook, called where the '
        'transport check ran, and moving either there changes which of two faults is reported first. Needs a definition '
        'change (a normalize hook and a resolve hook), coordinator\'s decision',
    'codex_teacher.py':
        'CodexClient interrupts the turn when the model_usage_observer the BudgetedClient installs raises '
        'LLMTokenBudgetExceeded (codex_teacher.py:944-948); codex_teacher.py is a lane E lock file F4 does not hold. A later '
        'E PR catches budget.BudgetExhausted there instead',
    'runtime.py':
        'Runtime builds its own EpisodeLLMBudget (runtime.py:588-591) and catches LLMTokenBudgetExceeded by name '
        '(runtime.py:1077-1086); runtime.py is frozen until the L4/L7 stage (lane G)',
}
# F7 (memory.spatial + scene.memory_evidence): the stmem semantic channel (memory/stmem_semantic_client.py since F7b) wraps its
# client through the Provider the host names for review.llm_token_budget (budget_service.owner(...).wrap/.ledger), no longer
# through this module


def _importers(module):
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel[:-3].replace('/', '.') == module[len('oeh_policy.'):]:
            continue
        if module in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')):
            found.add(rel)
    return found


def test_the_teacher_reaches_the_budget_through_the_definition_only():
    found = _imports(PACKAGE / 'teacher.py', 'oeh_policy.teacher')
    assert not {m for m in found if m in (PROVIDER, 'oeh_policy.input_budget') or m.startswith(PROVIDER + '.')}
    assert DEFINITION in found


def test_importers_of_the_provider_are_the_listed_ones():
    assert _importers(PROVIDER) == set(PROVIDER_IMPORTERS) and all(PROVIDER_IMPORTERS.values())


def test_contracts_imports_the_provider_only_for_the_two_checks_that_stay():
    tree = ast.parse((PACKAGE / 'contracts.py').read_text(encoding='utf-8'))
    found = sorted((fn.name, tuple(a.name for a in n.names)) for fn in tree.body if isinstance(fn, ast.FunctionDef)
                   for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module == 'llm_budget')
    assert found == [('validate_config', ('resolve',)), ('validate_review', ('validate',))]
    assert not [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'llm_budget']


def test_the_provider_imports_the_definition_and_lazily_the_estimates_definition():
    tree = ast.parse((PACKAGE / 'llm_budget.py').read_text(encoding='utf-8'))
    top = [(n.level, n.module) for n in tree.body if isinstance(n, ast.ImportFrom) and n.level]
    assert top == [(1, 'context.budget_service')]
    lazy = sorted((n.module, tuple(a.name for a in n.names)) for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                  for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    # F5: BudgetedClient.create reaches the input estimate through context.estimate's definition and the host, no longer by
    # importing oeh_policy.context.input_context (a Provider module since F5: R1.3)
    assert lazy == [('oeh_policy', ('plugins',)), ('oeh_policy.context', ('estimate_service',))]


# --- G5

def test_an_unknown_row_is_refused_before_start(llm_cfg):
    with pytest.raises(ValueError, match='unknown plugin context.budget.llms'):
        validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [{'id': 'context.budget.llms'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(llm_cfg):
    with pytest.raises(ValueError, match=r'plugin context\.budget\.llm: config/limit: unknown key'):
        validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [{**ROW, 'config': {'limit': 3}}]}})
    off = validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == [] and plugins.service(off, budget.SERVICE) is llm_budget  # the flat key still runs it


def test_a_row_the_flat_key_does_not_turn_on_is_refused(review_cfg, llm_cfg):
    message = (r"^plugin context.budget.llm records the episode's LLM token cutoff, but review.llm_token_budget is not given: "
               r"give review.llm_token_budget, or drop the row$")
    with pytest.raises(ValueError, match=message):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    nulled = copy.deepcopy(llm_cfg)
    nulled['review']['llm_token_budget'] = None
    validate_config(copy.deepcopy(nulled))  # null is no cutoff, as before
    with pytest.raises(ValueError, match=message):
        validate_config({**nulled, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(llm_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match=message):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})
    # both budget rows: the input row is refused, since the cutoff is the episode's budget then
    both = copy.deepcopy(llm_cfg)
    both['review']['teacher']['input_context'] = {'main_call_input_limit': 50000, 'main_call_limit': 40}
    with pytest.raises(ValueError, match="review.llm_token_budget is set, and the LLM cutoff is the episode's budget then"):
        validate_config({**both, 'plugins': {'rows': [ROW, {'id': 'context.budget.input'}]}})
    assert validate_config({**both, 'plugins': {'rows': [ROW]}})['plugins']['composed'] == [ROW_ID]


# --- R3.2 (A3): one active provider of the service

def test_the_input_ledger_and_the_cutoff_are_never_both_active(llm_cfg, monkeypatch):
    cfg = validate_config(copy.deepcopy(llm_cfg))
    assert budget.active(plugins.HOST, cfg) is llm_budget
    monkeypatch.setattr(input_budget, 'enabled', lambda cfg: True)  # a ledger that ignored the cutoff
    with pytest.raises(ValueError, match=r"service context.budget has 2 active providers \['context.budget.input', "
                                         r"'context.budget.llm'\]; a service takes one active provider \(R3.2\)"):
        budget.active(plugins.HOST, cfg)
    with pytest.raises(ValueError, match=r"service context.budget has 2 active providers"):
        plugins.check(cfg)


# --- the Consumer: built through the registry, one catch per kind of budget

async def test_the_teacher_wraps_its_client_through_the_registry(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(llm_budget, 'ledger', lambda path, cfg: built.append(('ledger', path, cfg)) or 'the ledger')
    monkeypatch.setattr(llm_budget, 'wrap', lambda *args: built.append(('wrap',) + args) or 'the wrapped client')
    runtime = make_runtime(tmp_path, budget=True)
    raw = RecordingClient()
    brain = teacher.TeacherBrain(runtime, client=raw)
    assert brain.client == 'the wrapped client' and brain.input_ledger is None
    assert built == [('ledger', tmp_path / 'llm-token-budget.json', runtime.cfg),
                     ('wrap', raw, 'the ledger', 'main', brain.prompt, brain.tool)]
    built.clear()
    brain = teacher.TeacherBrain(make_runtime(tmp_path / 'off'), client=raw)
    assert brain.client is raw and built == []


class _Exhausting(RecordingClient):
    """A wrapped client whose budget refuses the call: what a wraps_client Provider raises inside create."""
    def __init__(self, error):
        super().__init__()
        self.error = error

    def create(self, body):
        raise self.error


@pytest.mark.parametrize('error', [LLMTokenBudgetExceeded('episode LLM input+output cutoff reached'),
                                   budget.BudgetExhausted('a third budget stops the episode')])
async def test_the_wrapped_call_turns_any_budget_exhaustion_into_the_cutoff_stop(tmp_path, error):
    runtime = make_runtime(tmp_path)
    brain = teacher.TeacherBrain(runtime, client=_Exhausting(error))
    with pytest.raises(teacher.TeacherFatal) as caught:
        await brain._call(packet())
    assert str(caught.value) == str(error) and caught.value.__cause__ is error
    assert caught.value.errors == [{'code': 'llm_token_budget_exceeded', 'fatal': True}]
    assert [p for k, p in runtime.events if k == 'llm_token_budget_stop'] == [{'channel': 'main', 'reason': str(error)}]
    assert brain.failed_calls == 0  # as before: the cutoff is not a failed call


# --- G6: the host loads a frozen configuration; the ledger and the model-visible bytes are the trunk's

def _sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _ledger(path):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data['requests'] = list(data['requests'].values())
    return data


async def _budget_bytes(review_block, directory, calls, responses):
    """The same as the scratch helper g6_budget.py the trunk values below come from: a TeacherBrain built from the frozen
    review block, `calls` decisions sent to a recording client, then the client it calls, the LLM ledger file (request ids
    replaced by their order) and its reserves, every request body and its transport field, the prompt, the attribution
    events, the llm_token_budget_stop events and each call's outcome."""
    runtime = make_runtime(directory, bounded=True)
    runtime.cfg['review']['teacher'] = copy.deepcopy(review_block['teacher'])
    runtime.cfg['review']['llm_token_budget'] = copy.deepcopy(review_block['llm_token_budget'])
    client = RecordingClient(copy.deepcopy(responses))
    brain = teacher.TeacherBrain(runtime, client=client)
    outcome = []
    for _ in range(calls):
        try:
            await brain._call(packet())
            outcome.append('sent')
        except teacher.TeacherFatal as exc:
            outcome.append([type(exc).__name__, str(exc), exc.errors, type(exc.__cause__).__name__])
    ledger = _ledger(runtime.output / 'llm-token-budget.json')
    assert not (runtime.output / 'input-budget.json').exists()
    return {'client_type': type(brain.client).__name__, 'ledger_type': type(brain.input_ledger).__name__,
            'llm_ledger': _sha(ledger), 'reserved': [r['reserved'] for r in ledger['requests']],
            'bodies': [_sha(body) for body in client.bodies], 'transport_field': [b.get('transport') for b in client.bodies],
            'prompt': hashlib.sha256(brain.prompt.encode()).hexdigest(),
            'attribution': _sha([p for k, p in runtime.events if k == 'teacher_input_attribution']),
            'stops': [p for k, p in runtime.events if k == 'llm_token_budget_stop'], 'outcome': outcome}


BOUNDED = {'main_call_input_limit': 50000, 'main_call_limit': 40}
SMALL = {'limit': 7000000, 'output_reserve': 100, 'unknown_input_reserve': 100}
# name -> (teacher input_context or None, review.llm_token_budget, calls, recording-client responses, teacher api)
CASES = {
    'llm_roomy': (None, {'limit': 7000000}, 2, [], 'openai_responses'),
    'llm_no_reserve': (None, {'limit': 14000, 'unknown_input_reserve': 1000, 'output_reserve': 100}, 2, [], 'openai_responses'),
    'llm_cut_by_usage': (None, {'limit': 7000000}, 2, [{'usage': {'input_tokens': 600000, 'output_tokens': 5}}],
                         'openai_responses'),
    'llm_with_input_context': (BOUNDED, SMALL, 2, [], 'openai_responses'),
    'llm_with_projection': ({'enforce_budget': False}, {'limit': 7000000}, 1, [], 'openai_responses'),
    'llm_codex': (None, SMALL, 3, [], 'codex_app_server'),
}


# On the trunk 8cd71ab39 (TeacherBrain wrapped its client itself; contracts.validate_review checked the transport), from the
# scratch helper g6_budget.py on the same inputs: case -> the values _budget_bytes returns.
TRUNK = {'llm_codex': {'client_type': 'BudgetedClient',
               'ledger_type': 'NoneType',
               'llm_ledger': 'f501d1e973a7d74ca8265d7cda65a381f00163b7f3acb9bef1436146de7fa2e4',
               'reserved': [24568, 25085, 25603],
               'bodies': ['023318ae8002e3d129f1eda31663ce56a6c31044bafd79333ae6603bca5ef194',
                          '023318ae8002e3d129f1eda31663ce56a6c31044bafd79333ae6603bca5ef194',
                          '023318ae8002e3d129f1eda31663ce56a6c31044bafd79333ae6603bca5ef194'],
               'transport_field': ['codex_app_server', 'codex_app_server', 'codex_app_server'],
               'prompt': 'd60956c9880701bfc9df7cd037ca87cda91cde60b909e67d024bc1ac7f4144b6',
               'attribution': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570',
               'stops': [],
               'outcome': ['sent', 'sent', 'sent']},
 'llm_cut_by_usage': {'client_type': 'BudgetedClient',
                      'ledger_type': 'NoneType',
                      'llm_ledger': '1181248d999307543db710572faf7f7db5638251619d9eb928132dea63189338',
                      'reserved': [42646],
                      'bodies': ['a0e672109d3af0d770e2e203cc5bf6c2033799e9ffb1b575fb00e2aa1197a751'],
                      'transport_field': [None],
                      'prompt': 'd60956c9880701bfc9df7cd037ca87cda91cde60b909e67d024bc1ac7f4144b6',
                      'attribution': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570',
                      'stops': [{'channel': 'main', 'reason': 'episode LLM input+output cutoff reached'},
                                {'channel': 'main',
                                 'reason': 'episode LLM token budget stopped: reported_input_output_limit'}],
                      'outcome': [['TeacherFatal',
                                   'episode LLM input+output cutoff reached',
                                   [{'code': 'llm_token_budget_exceeded', 'fatal': True}],
                                   'LLMTokenBudgetExceeded'],
                                  ['TeacherFatal',
                                   'episode LLM token budget stopped: reported_input_output_limit',
                                   [{'code': 'llm_token_budget_exceeded', 'fatal': True}],
                                   'LLMTokenBudgetExceeded']]},
 'llm_no_reserve': {'client_type': 'BudgetedClient',
                    'ledger_type': 'NoneType',
                    'llm_ledger': 'be7c13cdbfe986a076fa7e9dc0abd88d370de42747255d212aecdd456a891061',
                    'reserved': [],
                    'bodies': [],
                    'transport_field': [],
                    'prompt': '0e624b1fa966460ef2c354c80f84dea1e940cfbd9eb05ef2ef6f27275df01588',
                    'attribution': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570',
                    'stops': [{'channel': 'main', 'reason': 'episode LLM token budget lacks request reserve'},
                              {'channel': 'main',
                               'reason': 'episode LLM token budget stopped: insufficient_request_reserve'}],
                    'outcome': [['TeacherFatal',
                                 'episode LLM token budget lacks request reserve',
                                 [{'code': 'llm_token_budget_exceeded', 'fatal': True}],
                                 'LLMTokenBudgetExceeded'],
                                ['TeacherFatal',
                                 'episode LLM token budget stopped: insufficient_request_reserve',
                                 [{'code': 'llm_token_budget_exceeded', 'fatal': True}],
                                 'LLMTokenBudgetExceeded']]},
 'llm_roomy': {'client_type': 'BudgetedClient',
               'ledger_type': 'NoneType',
               'llm_ledger': 'ffac003e922f6a02cd2b47273f6d50d2572ae2fa0fb1916c77d0888c4cb97f92',
               'reserved': [42646, 43213],
               'bodies': ['a0e672109d3af0d770e2e203cc5bf6c2033799e9ffb1b575fb00e2aa1197a751',
                          'bf9c02b66688f6456ce5a1ab29e099187d5fd62ab0258d715d796ae48b1fec6d'],
               'transport_field': [None, None],
               'prompt': 'd60956c9880701bfc9df7cd037ca87cda91cde60b909e67d024bc1ac7f4144b6',
               'attribution': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570',
               'stops': [],
               'outcome': ['sent', 'sent']},
 'llm_with_input_context': {'client_type': 'BudgetedClient',
                            'ledger_type': 'NoneType',
                            'llm_ledger': '3295961b5eb8c836a67e8ee4696801d04368a4c9e26079535ad3ee302da6fe0e',
                            'reserved': [34552, 35117],
                            'bodies': ['24267692540ce2b4ce8a5fd02ea2be7e60c9d5dc417e2f183e75e580b3adbea7',
                                       '4a742f1f2c35e223b9f83f6aede558089133f97736461b1f488a4353c537b70a'],
                            'transport_field': [None, None],
                            'prompt': 'd60956c9880701bfc9df7cd037ca87cda91cde60b909e67d024bc1ac7f4144b6',
                            'attribution': '4a0019dc3a54fc795bfbd68dfff17f10dec222fa06ea514509264c445002fcfe',
                            'stops': [],
                            'outcome': ['sent', 'sent']},
 'llm_with_projection': {'client_type': 'BudgetedClient',
                         'ledger_type': 'NoneType',
                         'llm_ledger': 'd0941bbf149f0c3a44a75d98d232f1a470c3705ec0f52578ac280183039bc07e',
                         'reserved': [42646],
                         'bodies': ['a0e672109d3af0d770e2e203cc5bf6c2033799e9ffb1b575fb00e2aa1197a751'],
                         'transport_field': [None],
                         'prompt': 'd60956c9880701bfc9df7cd037ca87cda91cde60b909e67d024bc1ac7f4144b6',
                         'attribution': '23a9794cfa8837d07134713a151a06be79e7bb63173994c1f2198c78a014bd85',
                         'stops': [],
                         'outcome': ['sent']}}


@pytest.mark.parametrize('rowed', [True, False])
@pytest.mark.parametrize('case', sorted(CASES))
async def test_the_ledger_and_the_model_visible_bytes_through_the_host_are_the_trunks(case, rowed, review_cfg, tmp_path):
    block, llm, calls, responses, api = CASES[case]
    given = copy.deepcopy(review_cfg)
    if api != 'openai_responses':
        teacher_block = given['review']['teacher']
        teacher_block.update(api=api, codex_accounts_file=teacher_block.pop('api_key_file'))
        teacher_block.pop('base_url'), teacher_block.pop('prices_usd_per_million')
    if block is not None:
        given['review']['teacher']['input_context'] = dict(block)
    given['review']['llm_token_budget'] = dict(llm)
    if rowed:
        given['plugins'] = {'rows': [ROW]}
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, budget.SERVICE) is llm_budget
    assert await _budget_bytes(cfg['review'], tmp_path / 'run', calls, responses) == TRUNK[case]


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(llm_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(llm_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service(budget.SERVICE) is llm_budget
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services'][budget.SERVICE]
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(budget.SERVICE)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID, 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
