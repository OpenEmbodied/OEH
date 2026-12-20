"""Plugin `context.estimate.o200k` (L6, F5): the estimate of a review-teacher call's input, made before the call is sent
(oeh_policy.context.input_context), the first Provider of the new Service Definition `context.estimate`
(oeh_policy.context.estimate_service). It is a service of its own because it is active together with whichever episode budget
(context.budget) runs (R3.2; coordinator ruling 2026-11-12). Its two Consumers, TeacherBrain and the LLM cutoff's
BudgetedClient, reach it through the definition, and read the transport capability thread_history of the request body where
they tested the name `codex_app_server`. Gates G1 (local), G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md,
and R3.2."""
import ast
import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import input_budget, llm_budget, plugins, teacher
from oeh_policy.context import budget_service as budget
from oeh_policy.context import estimate_service as estimation
from oeh_policy.context import input_context
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import transport_service as transport
from oeh_policy.llm_budget import BudgetedClient, EpisodeLLMBudget
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'context.estimate.o200k'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
BOUNDED = {'main_call_input_limit': 50000, 'main_call_limit': 40}
LLM = {'limit': 7000000}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def bounded_cfg(review_cfg):
    """A review configuration (Responses, max_attempts 1) whose teacher estimates its calls (and runs the input ledger)."""
    cfg = copy.deepcopy(review_cfg)
    cfg['review']['teacher']['input_context'] = dict(BOUNDED)
    return cfg


# --- the row, the definition and the registry

def test_the_row_is_appended_last_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == (estimation.SERVICE,) and row.kind == 'method' and row.inject == ()
    assert row.module == 'context.input_context' and row.package is None
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index(ROW_ID) > ids.index('context.budget.llm')  # append-only: last when F5 merged,
    # rows appended later (D10's perception.locate.arrange) follow it
    assert estimation.check_provider(plugins.HOST.module(row), 'o200k') is input_context
    assert list(estimation.registered(plugins.HOST)) == ['o200k'] and estimation.registered(plugins.HOST)['o200k'] is row
    assert estimation.provider(plugins.HOST, 'o200k') is input_context and estimation.provider(plugins.HOST, 'x') is None
    assert estimation.DEFAULT == 'o200k' and estimation.default(plugins.HOST) is input_context


def test_the_api_is_the_modules_own_functions_and_the_alias_is_the_same_module():
    import oeh_policy.input_context as alias
    assert alias is input_context  # oeh_policy/input_context.py replaces itself in sys.modules, unchanged
    assert input_context.NAME == 'o200k' and input_context.ROW == ROW_ID
    for name in estimation.PROVIDER_API[1:]:
        assert callable(getattr(input_context, name)) and getattr(input_context, name).__module__ == input_context.__name__
    assert input_context.validate({}) == input_context.DEFAULTS and input_context.validate({}) is not input_context.DEFAULTS


def _trunk_estimates(cfg):
    """On the trunk a109a6810, verbatim: TeacherBrain._call estimated a call when `self.cfg.get("input_context")`
    (teacher.py:871), and TeacherBrain wrapped its client in the estimating BudgetedClient when
    `runtime.cfg["review"].get("llm_token_budget")` (llm_budget.enabled, teacher.py:528-532)."""
    review = cfg['review']
    return bool(review['teacher'].get('input_context')) or bool(review.get('llm_token_budget'))


@pytest.mark.parametrize('llm', ['absent', None, {}, LLM, 0, 'x'])
@pytest.mark.parametrize('block', [None, {}, {'enforce_budget': False}, BOUNDED, 'absent'])
def test_enabled_is_the_truth_value_the_consumers_estimated_by(llm, block):
    review = {'teacher': {} if block == 'absent' else {'input_context': copy.deepcopy(block)}}
    if llm != 'absent':
        review['llm_token_budget'] = copy.deepcopy(llm)
    cfg = {'review': review}
    assert input_context.enabled(cfg) is _trunk_estimates(cfg)
    # the reason it is a service of its own: whichever budget runs, the estimate runs too (R3.2 forbids two budgets)
    if budget.active(plugins.HOST, cfg) is not None:
        assert input_context.enabled(cfg)


@pytest.mark.parametrize('cfg', [{}, {'review': None}, {'review': []}, {'review': {'teacher': None}},
                                 {'review': {'teacher': []}}, {'mode': 'fast'}, None])
def test_enabled_never_raises_on_a_configuration_as_given(cfg):
    assert input_context.enabled(cfg) is False


# --- keeps_thread: the capability where the name test was

@pytest.mark.parametrize('field', ['codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code',
                                   'openai_chat', 'absent', None, '', 'codex', 'CODEX_APP_SERVER', 5, ('codex_app_server',),
                                   ['codex_app_server'], {'a': 1}])
def test_keeps_thread_has_the_truth_values_of_the_name_test(field):
    body = {'input': []} if field == 'absent' else {'input': [], 'transport': copy.deepcopy(field)}
    assert estimation.keeps_thread(plugins.HOST, body) is (body.get('transport') == 'codex_app_server')


def test_keeps_thread_reads_the_capability_not_the_name(monkeypatch):
    from oeh_policy.decision import codex_app_server, openai_responses
    assert all(estimation.keeps_thread(plugins.HOST, {'transport': name}) is transport.capabilities(plugins.HOST, name)[
        'thread_history'] for name in transport.names(plugins.HOST))
    monkeypatch.setattr(codex_app_server, 'CAPABILITIES', {**codex_app_server.CAPABILITIES, 'thread_history': False})
    monkeypatch.setattr(openai_responses, 'CAPABILITIES', {**openai_responses.CAPABILITIES, 'thread_history': True})
    assert not estimation.keeps_thread(plugins.HOST, {'transport': 'codex_app_server'})
    assert estimation.keeps_thread(plugins.HOST, {'transport': 'openai_responses'})
    assert not estimation.keeps_thread(plugins.HOST, {})  # a body without the field: nothing is looked up by it


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_what_contracts_made_it(bounded_cfg, review_cfg):
    before = json.dumps(bounded_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(bounded_cfg))
    assert json.dumps(bounded_cfg, sort_keys=True) == before and 'plugins' not in cfg
    # the flat keys run the estimate, row or not, as the budget rows are active by theirs
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, estimation.SERVICE) is input_context
    assert plugins.service(cfg, budget.SERVICE) is input_budget  # both active: two services, one Provider each (R3.2)
    plugins.check(cfg)
    plain = validate_config(copy.deepcopy(review_cfg))
    assert 'input_context' not in plain['review']['teacher'] and plugins.service(plain, estimation.SERVICE) is None


# --- G2 (local half): the row lowers to no flat key

@pytest.mark.parametrize('blocks', [{'input_context': dict(BOUNDED)}, {'input_context': {'enforce_budget': False}},
                                    {'llm_token_budget': dict(LLM)}, {'input_context': {}, 'llm_token_budget': {}}])
def test_the_row_adds_only_its_record_to_the_configuration(review_cfg, blocks):
    given = copy.deepcopy(review_cfg)
    if 'input_context' in blocks:
        given['review']['teacher']['input_context'] = blocks['input_context']
    if 'llm_token_budget' in blocks:
        given['review']['llm_token_budget'] = blocks['llm_token_budget']
    plain = validate_config(copy.deepcopy(given))
    rowed = validate_config({**copy.deepcopy(given), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, estimation.SERVICE) is input_context


def test_the_row_composes_with_a_budget_row(bounded_cfg):
    cfg = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{'id': 'context.budget.input'}, ROW]}})
    assert cfg['plugins']['composed'] == ['context.budget.input', ROW_ID]
    assert plugins.service(cfg, budget.SERVICE) is input_budget and plugins.service(cfg, estimation.SERVICE) is input_context


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(bounded_cfg):
    frozen = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.context.input_context'
ALIAS = 'oeh_policy.input_context'
DEFINITION = 'oeh_policy.context.estimate_service'
CONSUMERS = ('teacher.py', 'llm_budget.py', 'input_budget.py', 'context/reset_capacity.py', 'memory/stmem_semantic_client.py')  # F7, F7b: the last
# file relative to the package -> why it still imports the Provider module, and which PR removes it
PROVIDER_IMPORTERS = {
    'input_context.py':
        'the compatibility alias oeh_policy.input_context: it replaces itself in sys.modules with this module, so both names '
        'are one module object (tests and experiments/ scripts import the alias, and patch text_tokens through it); it goes '
        'when they import the definition (R7.6 rule 4)',
    'context/context_controller.py':
        'bounded_prompt (the bounded prompt, in the review-stmem base prompt that E6 left to the configuration mode: lane G) '
        'and packet (the packet projection: context.views, F8+); neither is the estimate',
    'context/state_context.py':
        'packet and rounded, the packet projection, not the estimate (context.views provider state_context, F8+)',
    'context/stmem_events.py':
        'rounded, the projection\'s number rounding, not the estimate (context.views, F8+: an L6 context module, not part of '
        'the L3<->L6 stmem ring F7 cut)',
    'context/reset_policy.py':
        'input_estimate in the rebuild preflight against main_call_input_limit (the staged reset: context.compaction, F13)',
    'context/token_attribution.py':
        'text_tokens for the context attribution\'s diagnostic counts (TokenAttribution), behind its local tokenizer-cache '
        'guard: the same tokenizer, not a call\'s estimate (the attribution work, F8+ / L7)',
}
# F7 took perception/stmem_perception.py (its estimate is now estimation.default(host)) and perception/stmem_confirmation.py
# (its rounding is memory.spatial's definition's) off this list; F7b moved both into memory (memory/stmem_semantic_client.py,
# memory/stmem_confirmation.py).


def _importers(module):
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel[:-3].replace('/', '.') == module[len('oeh_policy.'):]:
            continue
        if module in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')):
            found.add(rel)
    return found


def test_the_consumers_reach_the_estimate_through_the_definition_only():
    for name in CONSUMERS:
        found = _imports(PACKAGE / name, 'oeh_policy.' + name[:-3].replace('/', '.'))
        assert not {m for m in found if m in (PROVIDER, ALIAS) or m.startswith((PROVIDER + '.', ALIAS + '.'))}, name
        assert DEFINITION in found, name


def test_no_consumer_tests_the_transport_name_any_more():
    for name in ('teacher.py', 'llm_budget.py'):
        tree = ast.parse((PACKAGE / name).read_text(encoding='utf-8'))
        literals = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == 'codex_app_server']
        assert not literals, name


def test_importers_of_the_provider_are_the_listed_ones():
    assert _importers(PROVIDER) == set(PROVIDER_IMPORTERS) and all(PROVIDER_IMPORTERS.values())
    assert _importers(ALIAS) == set()  # no package module imports the alias


def test_the_definition_imports_only_the_transport_definition_and_the_provider_only_its_definition_at_top():
    tree = ast.parse((PACKAGE / 'context' / 'estimate_service.py').read_text(encoding='utf-8'))
    imported = {(n.level, n.module, tuple(a.name for a in n.names)) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import)]
    assert imported == {(0, '__future__', ('annotations',)), (2, 'decision', ('transport_service',))}
    tree = ast.parse((PACKAGE / 'context' / 'input_context.py').read_text(encoding='utf-8'))
    top = sorted((n.level, n.module or '') for n in tree.body if isinstance(n, ast.ImportFrom))
    assert top == [(1, 'estimate_service')]
    assert sorted(a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names) == ['copy', 'json', 'math', 're']


# --- G5

def test_an_unknown_row_is_refused_before_start(bounded_cfg):
    with pytest.raises(ValueError, match='unknown plugin context.estimate.o200ks'):
        validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{'id': 'context.estimate.o200ks'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(bounded_cfg):
    with pytest.raises(ValueError, match=r'plugin context\.estimate\.o200k: config/tokenizer_multiplier: unknown key'):
        validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{**ROW, 'config': {'tokenizer_multiplier': 2}}]}})
    off = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == [] and plugins.service(off, estimation.SERVICE) is input_context  # flat key runs it


def test_a_row_the_flat_keys_do_not_turn_on_is_refused(review_cfg):
    message = (r"^plugin context.estimate.o200k records the estimate of the review teacher's calls, but none of "
               r"review.teacher.input_context, review.llm_token_budget or a staged review.teacher.context_policy is given: "
               r"give one of them, or drop the row$")
    with pytest.raises(ValueError, match=message):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    nulled = copy.deepcopy(review_cfg)
    nulled['review']['llm_token_budget'] = None  # null is no cutoff, so no estimate
    with pytest.raises(ValueError, match=message):
        validate_config({**nulled, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(review_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match=message):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})


def _module(**names):
    module = types.ModuleType('oeh_policy._stub_estimate')
    module.NAME = 'stub'
    module.enabled = lambda cfg: True
    module.validate_config = lambda cfg: None
    module.validate = input_context.validate
    module.input_estimate = input_context.input_estimate
    module.text_tokens = input_context.text_tokens
    for key, value in names.items():
        if value is None:
            delattr(module, key)
        else:
            setattr(module, key, value)
    return module


@pytest.mark.parametrize('names, message', [
    ({'input_estimate': None}, r"does not provide context.estimate: missing \['input_estimate'\]"),
    ({'text_tokens': None, 'validate': None}, r"missing \['validate', 'text_tokens'\]"),
    ({'enabled': None}, r"missing \['enabled'\]"),
    ({'ESTIMATOR': object}, 'exports both an estimator class'),
    ({'NAME': 'other'}, r"is the estimate 'other', but its row is context.estimate.stub"),
])
def test_a_provider_outside_the_contract_is_refused(names, message):
    estimation.check_provider(_module(), 'stub')
    with pytest.raises(ValueError, match=message):
        estimation.check_provider(_module(**names), 'stub')


def test_a_row_id_outside_the_service_is_refused(monkeypatch):
    row = Manifest('context.estimate.a.b', 'context.input_context', provide=(estimation.SERVICE,), enabled='enabled',
                   validate='validate_config', phase='backend', config_schema=registry.NO_CONFIG)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    with pytest.raises(ValueError, match=r'context.estimate.a.b provides context.estimate: its row id must be'):
        estimation.registered(plugins.HOST)


def test_a_registry_without_the_default_row_says_so(monkeypatch):
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id != ROW_ID))
    with pytest.raises(LookupError, match=r'^no context.estimate provider context.estimate.o200k: the registry has no row '
                                          r'for the default estimate$'):
        estimation.default(plugins.HOST)


# --- R3.2 (A3): one active provider of the service

def test_a_second_active_estimate_is_refused(bounded_cfg, monkeypatch):
    cfg = validate_config(copy.deepcopy(bounded_cfg))
    stub = _module()
    monkeypatch.setitem(sys.modules, 'oeh_policy._stub_estimate', stub)
    row = Manifest('context.estimate.stub', '_stub_estimate', provide=(estimation.SERVICE,), enabled='enabled',
                   validate='validate_config', phase='backend', config_schema=registry.NO_CONFIG)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    with pytest.raises(ValueError, match=r"service context.estimate has 2 active providers \['context.estimate.o200k', "
                                         r"'context.estimate.stub'\]; a service takes one active provider \(R3.2\)"):
        plugins.check(cfg)
    assert estimation.default(plugins.HOST) is input_context  # the default is named, not the first active one


# --- the Consumers: through the registry

class _Estimator:
    """A stand-in estimate Provider that records what it is asked."""
    def __init__(self):
        self.asked = []

    def validate(self, block):
        self.asked.append(('validate', copy.deepcopy(block)))
        return input_context.validate(block)

    def input_estimate(self, body, prompt, tool, settings):
        self.asked.append(('input_estimate', settings['tokenizer_multiplier']))
        return {'estimated_input': 1234, 'parts': {'prompt': 1, 'tool_schema': 2, 'current_input': 30, 'images_estimate': 4},
                'method': 'stand-in'}

    def text_tokens(self, value):
        self.asked.append(('text_tokens', type(value).__name__))
        return 500


async def test_the_teacher_estimates_through_the_registry(tmp_path, monkeypatch):
    stand_in = _Estimator()
    hosts = []
    monkeypatch.setattr(estimation, 'default', lambda host: hosts.append(host) or stand_in)
    runtime = make_runtime(tmp_path, bounded=True, api='codex_app_server')
    brain = teacher.TeacherBrain(runtime, client=RecordingClient())
    for _ in range(2):
        await brain._call(packet())
    assert hosts and set(map(id, hosts)) == {id(plugins.HOST)}
    assert [k for k, _ in stand_in.asked] == ['input_estimate', 'text_tokens'] * 2
    # the Codex body keeps the thread: its estimate adds the history proxy, and the raw agent JSON (a str) is counted
    assert [p['estimated_input'] for k, p in runtime.events if k == 'teacher_input_attribution'] == [1234, 1234 + int(534 * 1.15)]
    assert stand_in.asked[1] == ('text_tokens', 'str') and brain._input_history_tokens == 2 * 534
    assert brain.input_ledger is not None and [r['estimate'] for r in
                                               json.loads((tmp_path / 'input-budget.json').read_text())['requests'].values()] == \
        [1234, 1234 + int(534 * 1.15)]


async def test_without_the_thread_the_teacher_adds_no_history(tmp_path, monkeypatch):
    stand_in = _Estimator()
    monkeypatch.setattr(estimation, 'default', lambda host: stand_in)
    runtime = make_runtime(tmp_path, bounded=True)  # Responses: the body carries no transport field
    brain = teacher.TeacherBrain(runtime, client=RecordingClient())
    for _ in range(2):
        await brain._call(packet())
    assert [p['estimated_input'] for k, p in runtime.events if k == 'teacher_input_attribution'] == [1234, 1234]
    assert stand_in.asked[1] == ('text_tokens', 'list')  # the Responses output list, not the raw arguments


async def test_without_the_block_the_teacher_does_not_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(estimation, 'default', lambda host: pytest.fail('asked for an estimate without input_context'))
    runtime = make_runtime(tmp_path)
    brain = teacher.TeacherBrain(runtime, client=RecordingClient())
    await brain._call(packet())
    assert not [k for k, _ in runtime.events if k == 'teacher_input_attribution']


@pytest.mark.parametrize('field, thread', [('codex_app_server', True), (None, False), ('openai_chat', False)])
def test_the_cutoffs_client_estimates_through_the_registry_with_the_default_settings(tmp_path, monkeypatch, field, thread):
    stand_in = _Estimator()
    monkeypatch.setattr(estimation, 'default', lambda host: stand_in)
    ledger = EpisodeLLMBudget(tmp_path / 'b.json', {'limit': 10 ** 7, 'output_reserve': 100, 'unknown_input_reserve': 100})
    client = llm_budget.wrap(RecordingClient(), ledger, 'main', 'prompt', {'name': 'tool'})
    body = {'input': []} if field is None else {'input': [], 'transport': field}
    for _ in range(2):
        client.create(copy.deepcopy(body))
    assert stand_in.asked[0] == ('validate', {})  # the default settings, whatever the configuration gives
    reserved = [r['reserved'] for r in json.loads((tmp_path / 'b.json').read_text())['requests'].values()]
    history = 30 + 4 + 500
    assert reserved == [1234 + 100, 1234 + (int(history * 1.15) if thread else 0) + 100]
    assert client.history_proxy == 2 * history
    assert ('text_tokens', 'str' if thread else 'list') in stand_in.asked


# --- G6: the host loads a frozen configuration; the estimates and the model-visible bytes are the trunk's

def _sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def _ledger(path):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data['requests'] = list(data['requests'].values())
    return data


async def _estimate_bytes(review_block, directory, calls):
    """The same as the scratch helper g6_estimate.py the trunk values below come from (F4's g6_budget.py, extended): a
    TeacherBrain built from the frozen review block, `calls` decisions sent to a recording client, then every attribution's
    estimated_input, the teacher's history count and the BudgetedClient's history proxy, the input ledger file and the LLM
    ledger's reserves (request ids replaced by their order), every request body and its transport field, the attribution events
    and each call's outcome."""
    runtime = make_runtime(directory, bounded=True)
    runtime.cfg['review']['teacher'] = copy.deepcopy(review_block['teacher'])
    if 'llm_token_budget' in review_block:
        runtime.cfg['review']['llm_token_budget'] = copy.deepcopy(review_block['llm_token_budget'])
    client = RecordingClient()
    brain = teacher.TeacherBrain(runtime, client=client)
    outcome = []
    for _ in range(calls):
        try:
            await brain._call(packet())
            outcome.append('sent')
        except teacher.TeacherFatal as exc:
            outcome.append([type(exc).__name__, str(exc), exc.errors, type(exc.__cause__).__name__])
    input_ledger = _ledger(runtime.output / 'input-budget.json')
    llm_ledger = _ledger(runtime.output / 'llm-token-budget.json')
    attribution = [payload for kind, payload in runtime.events if kind == 'teacher_input_attribution']
    return {'estimates': [payload['estimated_input'] for payload in attribution],
            'teacher_history': brain._input_history_tokens, 'client_history': getattr(brain.client, 'history_proxy', None),
            'client_type': type(brain.client).__name__, 'ledger_type': type(brain.input_ledger).__name__,
            'ledger': _sha(input_ledger) if input_ledger is not None else None,
            'reserved': [r['reserved'] for r in llm_ledger['requests']] if llm_ledger is not None else None,
            'transport_field': [body.get('transport') for body in client.bodies],
            'bodies': [_sha(body) for body in client.bodies], 'attribution': _sha(attribution), 'outcome': outcome}


SMALL = {'limit': 7000000, 'output_reserve': 100, 'unknown_input_reserve': 100}
REFUSED = ['TeacherFatal', 'input budget exhausted or per-call estimate exceeds cap',
           [{'code': 'input_budget_exhausted', 'fatal': True}], 'InputBudgetExceeded']
# name -> (teacher input_context, review.llm_token_budget or None, calls, teacher api)
CASES = {
    'roomy': (BOUNDED, None, 2, 'openai_responses'),
    'ic_codex': (BOUNDED, None, 3, 'codex_app_server'),
    'ic_codex_projection': ({'enforce_budget': False}, None, 3, 'codex_app_server'),
    # the cap lets the first call through; the second call's history proxy pushes its estimate over it
    'ic_codex_tight': ({'main_call_input_limit': 23000, 'main_call_limit': 40}, None, 3, 'codex_app_server'),
    'ic_llm_codex': (BOUNDED, SMALL, 3, 'codex_app_server'),
    'llm_codex': (None, SMALL, 3, 'codex_app_server'),
}
CODEX_BODY = 'e00e2796745898ee60596e1c93baecd4b5f2333bfb6952f53a8c4382ddab74c9'
CODEX_LLM_BODY = '023318ae8002e3d129f1eda31663ce56a6c31044bafd79333ae6603bca5ef194'
CODEX = 'codex_app_server'
# On the trunk a109a6810 (TeacherBrain and BudgetedClient imported context.input_context and tested the transport name), from
# the scratch helper g6_estimate.py on the same inputs: case -> the values _estimate_bytes returns.
TRUNK = {
    'roomy': {'estimates': [30699, 31208], 'teacher_history': 15370, 'client_history': None, 'client_type': 'RecordingClient',
              'ledger_type': 'InputBudget', 'ledger': '30b6255c8b473e4014d5085d0b39db5ed9c916db04ab719d817b1f1eda328e30',
              'reserved': None, 'transport_field': [None, None],
              'bodies': ['2af5c2858e276d9701884eadc8caf5bebdf90eb828344799ff5e6c8425cdde92',
                         'd3cce58987419fc97b7c369f9865ecbfd7431b3a31b418d674ead8a06ccf71a2'],
              'attribution': 'f92ad30b8df08b05a91d14bbe594dc692d197e003d3830e7e95bfc9bf14bdbf0', 'outcome': ['sent', 'sent']},
    'ic_codex': {'estimates': [22609, 23070, 23531], 'teacher_history': 1203, 'client_history': None,
                 'client_type': 'RecordingClient', 'ledger_type': 'InputBudget',
                 'ledger': '67ae26e41f9b529f4ee8d119bbd49505889d806a169e87ba4e12f22f59b593c8', 'reserved': None,
                 'transport_field': [CODEX] * 3, 'bodies': [CODEX_BODY] * 3,
                 'attribution': 'abb58a0799b53096b0ca9337120861821e892e5bbce3f4be82c0cecb0b9e683e', 'outcome': ['sent'] * 3},
    'ic_codex_projection': {'estimates': [24378, 24839, 25300], 'teacher_history': 1203, 'client_history': None,
                            'client_type': 'RecordingClient', 'ledger_type': 'NoneType', 'ledger': None, 'reserved': None,
                            'transport_field': [CODEX] * 3, 'bodies': [CODEX_BODY] * 3,
                            'attribution': '0ac3394e37a7eb2f5183fbe9f352c6690632ac00b69bbc2558c12fb4ff97acbe',
                            'outcome': ['sent'] * 3},
    'ic_codex_tight': {'estimates': [22609, 23070, 23444], 'teacher_history': 401, 'client_history': None,
                       'client_type': 'RecordingClient', 'ledger_type': 'InputBudget',
                       'ledger': '315b4a55402793b8d4415b3652361283379babdb573c2c30c6359a4a15d38008', 'reserved': None,
                       'transport_field': [CODEX], 'bodies': [CODEX_BODY],
                       'attribution': 'a7baf13fa371a39660fa5d26de137b7dbe8e2fd98ee71a2546ff16859ce60ad0',
                       'outcome': ['sent', REFUSED, REFUSED]},
    'ic_llm_codex': {'estimates': [24468, 24985, 25503], 'teacher_history': 1350, 'client_history': 1350,
                     'client_type': 'BudgetedClient', 'ledger_type': 'NoneType', 'ledger': None,
                     'reserved': [24568, 25085, 25603], 'transport_field': [CODEX] * 3, 'bodies': [CODEX_LLM_BODY] * 3,
                     'attribution': '432211a8b587706c3e765e6e6013a349794832b2d06886773e2d15d69d151a4b',
                     'outcome': ['sent'] * 3},
    # F4's pin (test_context_budget_llm.py, llm_codex): the cutoff's reserves on the Codex path, history proxy included
    'llm_codex': {'estimates': [], 'teacher_history': 0, 'client_history': 1350, 'client_type': 'BudgetedClient',
                  'ledger_type': 'NoneType', 'ledger': None, 'reserved': [24568, 25085, 25603],
                  'transport_field': [CODEX] * 3, 'bodies': [CODEX_LLM_BODY] * 3,
                  'attribution': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570',
                  'outcome': ['sent'] * 3},
}


@pytest.mark.parametrize('rowed', [True, False])
@pytest.mark.parametrize('case', sorted(CASES))
async def test_the_estimates_and_the_model_visible_bytes_through_the_host_are_the_trunks(case, rowed, review_cfg, tmp_path):
    block, llm, calls, api = CASES[case]
    given = copy.deepcopy(review_cfg)
    if api != 'openai_responses':
        teacher_block = given['review']['teacher']
        teacher_block.update(api=api, codex_accounts_file=teacher_block.pop('api_key_file'))
        teacher_block.pop('base_url'), teacher_block.pop('prices_usd_per_million')
    if block is not None:
        given['review']['teacher']['input_context'] = dict(block)
    if llm is not None:
        given['review']['llm_token_budget'] = dict(llm)
    if rowed:
        given['plugins'] = {'rows': [ROW]}
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, estimation.SERVICE) is input_context
    assert await _estimate_bytes(cfg['review'], tmp_path / 'run', calls) == TRUNK[case]


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(bounded_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service(estimation.SERVICE) is input_context
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services'][estimation.SERVICE]
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(estimation.SERVICE)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'context' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID, 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# --- F6: the staged reset (context.reset_capacity) is a Consumer of the estimate

def _staged_cfg(review_cfg, **policy):
    cfg = copy.deepcopy(review_cfg)
    cfg['review']['teacher'].update(api='codex_app_server', max_attempts=1, codex_accounts_file='/fixture/unused-noauth',
                                    context_policy={'policy': 'reset-policy', 'input_limit': 50000, **policy})
    for key in ('api_key_file', 'base_url', 'prices_usd_per_million'):
        cfg['review']['teacher'].pop(key, None)
    return cfg


def test_a_staged_reset_alone_turns_the_estimate_on_and_composes_the_row(review_cfg):
    cfg = _staged_cfg(review_cfg)
    plain = validate_config(copy.deepcopy(cfg))
    assert 'plugins' not in plain and 'input_context' not in plain['review']['teacher']
    rowed = validate_config({**copy.deepcopy(cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain  # the row lowers to no key
    assert plugins.service(rowed, estimation.SERVICE) is input_context
    assert encoded(validate_config(json.loads(json.dumps(rowed)))) == encoded(rowed)  # frozen, reloaded: unchanged


@pytest.mark.parametrize('policy', ['reset-policy', 'base-policy', None, {'policy': 'base-policy'}, {}])
def test_only_the_staged_object_form_counts(review_cfg, policy):
    cfg = {'review': {'teacher': {'api': 'codex_app_server'}}}
    if policy is not None:
        cfg['review']['teacher']['context_policy'] = policy
    assert input_context.enabled(cfg) is False  # the legacy string estimates nothing by itself; the others are no staged reset
    cfg['review']['teacher']['context_policy'] = {'policy': 'reset-policy'}
    assert input_context.enabled(cfg) is True


def test_a_reset_policy_row_is_still_refused_without_a_staged_reset(review_cfg):
    legacy = copy.deepcopy(review_cfg)
    legacy['review']['teacher'].update(api='codex_app_server', max_attempts=1, codex_accounts_file='/fixture/unused-noauth',
                                       context_policy='reset-policy')
    for key in ('api_key_file', 'base_url', 'prices_usd_per_million'):
        legacy['review']['teacher'].pop(key, None)
    with pytest.raises(ValueError, match=r'^plugin context.estimate.o200k records the estimate'):
        validate_config({**legacy, 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match=r'^plugin context.estimate.o200k records the estimate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})


def test_reset_capacity_estimates_through_the_service(monkeypatch):
    """The stage reset's estimate is the default estimate's input_estimate with its own settings, found through the registry."""
    from oeh_policy.context import reset_capacity
    seen = []
    stub = types.SimpleNamespace(input_estimate=lambda body, prompt, tool, cfg: seen.append((body, prompt, tool, cfg)) or
                                 {'estimated_input': 7, 'parts': {}, 'method': 'stub'})
    monkeypatch.setattr(estimation, 'default', lambda host: stub if host is plugins.HOST else None)
    settings = {'hard_limit': 100, 'soft_limit': 50, 'reserve_tokens': 9, 'tokenizer_multiplier': 1.15, 'provider_reserve': 7500}
    controller = types.SimpleNamespace(settings=settings, generation=3, materialize=lambda body: {'echo': body})
    brain = types.SimpleNamespace(prompt='P', tool='T')
    got = reset_capacity.estimate(controller, brain, [{'type': 'text', 'text': 'x'}, {'type': 'function_call', 'arguments': 'a'}],
                                  seed=True)
    assert seen == [({'echo': {'input': [{'type': 'text', 'text': 'x'}, {'type': 'text', 'text': 'a'}]}}, 'P', 'T', settings)]
    assert got['estimated_input'] == 7 and got['reserve_tokens'] == 9 and got['epoch'] == 3 and got['hard_limit'] == 100
