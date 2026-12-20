"""Plugin `context.budget.input` (L6, F3): the episode's input reservation ledger (oeh_policy.input_budget), the first Provider
of the Service Definition `context.budget` (oeh_policy.context.budget_service). The check of review.teacher.input_context moved
from contracts.validate_review into the Provider's validate_block. Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of
docs/plugin-gates.md, and R3.2."""
import ast
import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import input_budget, plugins, teacher
from oeh_policy.context import budget_service as budget
from oeh_policy.context.input_context import validate as validate_input_context
from oeh_policy.contracts import encoded, validate_config, validate_review
from oeh_policy.input_budget import InputBudget, InputBudgetExceeded
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'context.budget.input'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
BOUNDED = {'main_call_input_limit': 50000, 'main_call_limit': 40}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def bounded_cfg(review_cfg):
    """A review configuration whose teacher (Responses, max_attempts 1) runs the input ledger."""
    return _with(review_cfg, input_context=dict(BOUNDED))


def _with(cfg, **teacher_keys):
    cfg = copy.deepcopy(cfg)
    cfg['review']['teacher'].update(teacher_keys)
    return cfg


# --- the row, the definition and the registry

def test_the_row_is_appended_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == (budget.SERVICE,) and row.kind == 'method' and row.inject == ()
    assert row.module == 'input_budget' and row.package is None  # the top-level module: inside the identity (R7.6 rule 5)
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('perception.locate.store')  # appended after D6's row (append-only)
    assert budget.check_provider(plugins.HOST.module(row), 'input') is input_budget
    assert list(budget.registered(plugins.HOST))[0] == 'input' and budget.registered(plugins.HOST)['input'] is row
    assert budget.provider(plugins.HOST, 'input') is input_budget and budget.provider(plugins.HOST, 'none') is None


def test_the_capabilities_are_the_locked_set_and_name_the_block():
    assert list(input_budget.CAPABILITIES) == list(budget.CAPABILITY_KEYS)
    assert input_budget.CAPABILITIES == {'config_key': 'review.teacher.input_context', 'ledger_file': 'input-budget.json',
                                         'wraps_client': False}
    assert not hasattr(input_budget, budget.WRAP)
    assert budget.owner(plugins.HOST, 'review.teacher.input_context') is input_budget
    with pytest.raises(LookupError, match='no context.budget provider owns review.teacher.max_input_chars'):
        budget.owner(plugins.HOST, 'review.teacher.max_input_chars')  # a key no budget row owns


def test_the_exhaustion_is_the_definitions_class_and_still_a_runtime_error(tmp_path):
    assert issubclass(InputBudgetExceeded, budget.BudgetExhausted) and issubclass(InputBudgetExceeded, RuntimeError)
    ledger = InputBudget(tmp_path / 'b.json', {**validate_input_context({}), 'main_call_input_limit': 10})
    with pytest.raises(budget.BudgetExhausted, match='^input budget exhausted or per-call estimate exceeds cap$'):
        ledger.reserve('main', 11)


def _trunk_predicate(cfg):
    """TeacherBrain.__init__ on the trunk 93b2f1a18, verbatim: when it built an InputBudget."""
    teacher_cfg = cfg['review']['teacher']
    return bool(teacher_cfg.get("input_context") and teacher_cfg["input_context"].get("enforce_budget", True)
                and not cfg["review"].get("llm_token_budget"))


LLM = {'limit': 7000000, 'reference_steps': 700, 'output_reserve': 100, 'unknown_input_reserve': 100}


@pytest.mark.parametrize('block', [None, {}, BOUNDED, {'enforce_budget': True}, {'enforce_budget': False},
                                   validate_input_context({}), validate_input_context({'enforce_budget': False})])
@pytest.mark.parametrize('llm', [None, {}, LLM, 'absent'])
def test_enabled_is_the_predicate_the_teacher_built_its_ledger_by(block, llm):
    review = {'teacher': {} if block is None else {'input_context': copy.deepcopy(block)}}
    if llm != 'absent':
        review['llm_token_budget'] = copy.deepcopy(llm)
    cfg = {'review': review}
    assert input_budget.enabled(cfg) is _trunk_predicate(cfg)
    assert (budget.active(plugins.HOST, cfg) is input_budget) is _trunk_predicate(cfg)


@pytest.mark.parametrize('cfg', [{}, {'review': None}, {'review': {'teacher': None}}, {'review': {'teacher': {'input_context': [1]}}},
                                 {'mode': 'fast'}, None])
def test_enabled_never_raises_on_a_configuration_as_given(cfg):
    assert input_budget.enabled(cfg) is False


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_what_the_check_in_contracts_made_it(bounded_cfg, review_cfg):
    before = json.dumps(bounded_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(bounded_cfg))
    assert json.dumps(bounded_cfg, sort_keys=True) == before and 'plugins' not in cfg
    teacher_cfg = cfg['review']['teacher']
    assert teacher_cfg['input_context'] == validate_input_context(BOUNDED) and teacher_cfg['context_reset_every'] == 0
    # the flat keys run the ledger, row or not, as the transport rows are active by review.teacher.api
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, budget.SERVICE) is input_budget
    plain = validate_config(copy.deepcopy(review_cfg))
    assert 'input_context' not in plain['review']['teacher'] and plugins.service(plain, budget.SERVICE) is None
    off = validate_config(_with(review_cfg, input_context={'enforce_budget': False}))
    assert plugins.service(off, budget.SERVICE) is None


def test_validation_refuses_what_it_refused_with_the_same_texts():
    block = {'model': 'm', 'reasoning_effort': 'high', 'api_key_file': '/k', 'max_attempts': 1,
             'prices_usd_per_million': {'input': 1, 'cached_input': 1, 'output': 1}}
    for value, message in (({'x': 1}, '^unknown teacher.input_context settings$'),
                           (None, '^unknown teacher.input_context settings$'),
                           ({'enforce_budget': 1}, '^input_context.enforce_budget must be boolean$'),
                           ({'profile': 'v2'}, '^unknown input context profile$'),
                           ({'episode_input_limit': 1000}, '^input reservation envelope exceeds episode limit$'),
                           ({'provider_reserve': 0, 'episode_input_limit': 1000}, '^invalid input context provider_reserve$')):
        with pytest.raises(ValueError, match=message):
            validate_review({'teacher': {**block, 'input_context': value}})
    with pytest.raises(ValueError, match=r'^bounded input requires Codex/Responses; only Codex retries \(exact replay\)$'):
        validate_review({'teacher': {**block, 'max_attempts': 2, 'input_context': {}}})
    with pytest.raises(ValueError, match=r'^bounded input requires Codex/Responses; only Codex retries \(exact replay\)$'):
        validate_review({'teacher': {**block, 'api': 'anthropic_messages', 'input_context': {}}})
    # the order of the checks around it is kept: the LLM monitor's check comes first, the unknown-settings check before both
    with pytest.raises(ValueError, match='episode LLM token monitor requires'):
        validate_review({'llm_token_budget': {}, 'teacher': {**block, 'max_attempts': 2, 'input_context': {'x': 1}}})
    with pytest.raises(ValueError, match=r"unknown teacher settings: \['nope'\]"):
        validate_review({'teacher': {**block, 'nope': 1, 'input_context': {'x': 1}}})
    accepted = validate_review({'teacher': {**block, 'context_reset_every': 5, 'input_context': {}}})
    assert accepted['teacher']['context_reset_every'] == 0 and accepted['teacher']['input_context'] == validate_input_context({})


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(bounded_cfg):
    plain = validate_config(copy.deepcopy(bounded_cfg))
    rowed = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, budget.SERVICE) is input_budget
    # an empty block is given (validation fills it), so the row is accepted on the first validation too
    empty = validate_config({**_with(bounded_cfg, input_context={}), 'plugins': {'rows': [ROW]}})
    assert empty['plugins']['composed'] == [ROW_ID] and plugins.service(empty, budget.SERVICE) is input_budget


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(bounded_cfg):
    frozen = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.input_budget'
DEFINITION = 'oeh_policy.context.budget_service'
# file relative to the package -> why it still imports the Provider module, and which PR removes it
PROVIDER_IMPORTERS = {}
# F7 (memory.spatial + scene.memory_evidence): the stmem semantic channel (memory/stmem_semantic_client.py since F7b) takes its
# InputBudget from the Provider the host names for review.teacher.input_context (budget_service.owner), no longer from this module


def _importers(module):
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel[:-3].replace('/', '.') == module[len('oeh_policy.'):]:
            continue
        if module in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')):
            found.add(rel)
    return found


def test_the_consumers_reach_the_budget_through_the_definition_only():
    for name in ('teacher.py', 'contracts.py'):
        found = _imports(PACKAGE / name, 'oeh_policy.' + name[:-3])
        assert not {m for m in found if m == PROVIDER or m.startswith(PROVIDER + '.')}, name
        assert DEFINITION in found, name


def test_importers_of_the_provider_are_the_listed_ones():
    assert _importers(PROVIDER) == set(PROVIDER_IMPORTERS) and all(PROVIDER_IMPORTERS.values())


def test_the_definition_imports_nothing_of_the_package_and_the_provider_the_definition_and_lazily_the_block_check():
    tree = ast.parse((PACKAGE / 'context' / 'budget_service.py').read_text(encoding='utf-8'))
    imported = {(n.level, n.module) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {(0, a.name) for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported == {(0, '__future__'), (0, 'collections.abc')}
    tree = ast.parse((PACKAGE / 'input_budget.py').read_text(encoding='utf-8'))
    top = [(n.level, n.module) for n in tree.body if isinstance(n, ast.ImportFrom) and n.level]
    assert top == [(1, 'context.budget_service')]
    lazy = sorted((fn.name, n.level, n.module or '', tuple(a.name for a in n.names))
                  for fn in tree.body if isinstance(fn, ast.FunctionDef) for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    # the block's validator is the default estimate's (context.estimate, F5), reached through its definition and the host
    assert lazy == [('validate_block', 1, '', ('plugins',)), ('validate_block', 1, 'context', ('estimate_service',))]


# --- G5

def test_an_unknown_row_is_refused_before_start(bounded_cfg):
    with pytest.raises(ValueError, match='unknown plugin context.budget.inputs'):
        validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{'id': 'context.budget.inputs'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(bounded_cfg):
    with pytest.raises(ValueError, match=r'plugin context\.budget\.input: config/main_call_limit: unknown key'):
        validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{**ROW, 'config': {'main_call_limit': 3}}]}})
    off = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == [] and plugins.service(off, budget.SERVICE) is input_budget  # the flat key still runs it


def test_a_row_the_flat_keys_do_not_turn_on_is_refused(review_cfg, bounded_cfg):
    tail = r': give review.teacher.input_context \(enforce_budget not false\) without review.llm_token_budget, or drop the row'
    with pytest.raises(ValueError, match=r'plugin context.budget.input records .*, but review.teacher.input_context is not '
                                         r'given' + tail):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match=r'enforce_budget is false \(projection only\)' + tail):
        validate_config({**_with(review_cfg, input_context={'enforce_budget': False}), 'plugins': {'rows': [ROW]}})
    llm = copy.deepcopy(bounded_cfg)
    llm['review']['llm_token_budget'] = dict(LLM)
    validate_config(copy.deepcopy(llm))  # the flat keys alone are valid: the cutoff is the budget
    with pytest.raises(ValueError, match=r'review.llm_token_budget is set, and the LLM cutoff is the episode\'s budget then'
                                         + tail):
        validate_config({**llm, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(bounded_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='is not given'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})


def _module(**names):
    module = types.SimpleNamespace(__name__='stub_budget', enabled=lambda cfg: True, validate_config=lambda cfg: None,
                                   NAME='stub', ledger=None, validate_block=None,
                                   CAPABILITIES={'config_key': 'review.stub', 'ledger_file': 'stub.json', 'wraps_client': False})
    for key, value in names.items():
        if value is None:
            delattr(module, key)
        else:
            setattr(module, key, value)
    return module


@pytest.mark.parametrize('names, message', [
    ({'validate_block': None}, r"does not provide context.budget: missing \['validate_block'\]"),
    ({'enabled': None}, r"missing \['enabled'\]"),
    ({'BUDGET': object}, 'exports both a budget class'),
    ({'NAME': 'other'}, r"is the budget 'other', but its row is context.budget.stub"),
    ({'CAPABILITIES': {'config_key': 'review.stub', 'ledger_file': 'stub.json'}}, r"missing \['wraps_client'\]"),
    ({'CAPABILITIES': {'config_key': 'review.stub', 'ledger_file': 'stub.json', 'wraps_client': 0}}, 'must be booleans'),
    ({'CAPABILITIES': {'config_key': '', 'ledger_file': 'stub.json', 'wraps_client': False}}, 'config_key must name'),
    ({'CAPABILITIES': {'config_key': 'review.stub', 'ledger_file': 'stub.json', 'wraps_client': True}},
     'exports wrap exactly when its capability wraps_client is true'),
    ({'wrap': lambda *a: None}, 'exports wrap exactly when'),
])
def test_a_provider_outside_the_contract_is_refused(names, message):
    budget.check_provider(_module(), 'stub')
    with pytest.raises(ValueError, match=message):
        budget.check_provider(_module(**names), 'stub')


# --- R3.2 (A3): one active provider of the service

def test_a_second_active_budget_is_refused(bounded_cfg, monkeypatch):
    cfg = validate_config(copy.deepcopy(bounded_cfg))
    stub = types.ModuleType('oeh_policy._stub_budget')
    for key, value in vars(_module()).items():
        if key != '__name__':
            setattr(stub, key, value)
    monkeypatch.setitem(sys.modules, 'oeh_policy._stub_budget', stub)
    row = Manifest('context.budget.stub', '_stub_budget', provide=(budget.SERVICE,), enabled='enabled',
                   validate='validate_config', phase='backend', config_schema=registry.NO_CONFIG)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    with pytest.raises(ValueError, match=r"service context.budget has 2 active providers \['context.budget.input', "
                                         r"'context.budget.stub'\]; a service takes one active provider \(R3.2\)"):
        budget.active(plugins.HOST, cfg)
    with pytest.raises(ValueError, match=r"service context.budget has 2 active providers"):
        plugins.check(cfg)
    with pytest.raises(ValueError, match=r'review.teacher.input_context is owned by 2'):
        stub.CAPABILITIES = dict(input_budget.CAPABILITIES)
        budget.owner(plugins.HOST, 'review.teacher.input_context')


# --- G6: the host loads a frozen configuration; the ledger and the model-visible bytes are the trunk's

def _sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


async def _budget_bytes(teacher_block, directory, calls):
    """The same as the scratch helper g6_budget.py the trunk values below come from: a TeacherBrain built without a ledger
    of its own, `calls` decisions sent to a recording client, then the ledger file (request ids replaced by their order),
    every request body, the attribution events and each call's outcome, as sha256."""
    runtime = make_runtime(directory, bounded=True)
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(runtime, client=client)
    outcome = []
    for _ in range(calls):
        try:
            await brain._call(packet())
            outcome.append('sent')
        except teacher.TeacherFatal as exc:
            outcome.append([type(exc).__name__, str(exc), exc.errors, type(exc.__cause__).__name__])
    path = runtime.output / 'input-budget.json'
    ledger = json.loads(path.read_text()) if path.exists() else None
    if ledger is not None:
        ledger['requests'] = list(ledger['requests'].values())
    attribution = [payload for kind, payload in runtime.events if kind == 'teacher_input_attribution']
    return {'ledger_type': type(brain.input_ledger).__name__, 'ledger': _sha(ledger) if ledger is not None else None,
            'bodies': [_sha(body) for body in client.bodies], 'attribution': _sha(attribution), 'outcome': outcome}


REFUSED = ['TeacherFatal', 'input budget exhausted or per-call estimate exceeds cap',
           [{'code': 'input_budget_exhausted', 'fatal': True}], 'InputBudgetExceeded']
# On the trunk 93b2f1a18 (TeacherBrain built the InputBudget itself; contracts.validate_review checked the block), from the
# scratch helper g6_budget.py on the same inputs: block -> (calls, the values _budget_bytes returns).
TRUNK = {
    'roomy': ({'main_call_input_limit': 50000, 'main_call_limit': 40}, 2, {
        'ledger_type': 'InputBudget', 'ledger': '30b6255c8b473e4014d5085d0b39db5ed9c916db04ab719d817b1f1eda328e30',
        'bodies': ['2af5c2858e276d9701884eadc8caf5bebdf90eb828344799ff5e6c8425cdde92',
                   'd3cce58987419fc97b7c369f9865ecbfd7431b3a31b418d674ead8a06ccf71a2'],
        'attribution': 'f92ad30b8df08b05a91d14bbe594dc692d197e003d3830e7e95bfc9bf14bdbf0', 'outcome': ['sent', 'sent']}),
    'one_call': ({'main_call_input_limit': 50000, 'main_call_limit': 1}, 2, {
        'ledger_type': 'InputBudget', 'ledger': 'a8d501bd5d2cbe3ca68c79233f2ed96f26c19f0ac5785462cd1d4b4cc491ee0c',
        'bodies': ['2af5c2858e276d9701884eadc8caf5bebdf90eb828344799ff5e6c8425cdde92'],
        'attribution': 'f92ad30b8df08b05a91d14bbe594dc692d197e003d3830e7e95bfc9bf14bdbf0', 'outcome': ['sent', REFUSED]}),
    'too_small': ({'main_call_input_limit': 1000}, 1, {
        'ledger_type': 'InputBudget', 'ledger': '9d98e313b7b1592f752703701c04b89de71f5bfb8394d5550f7e6797ff2792ca',
        'bodies': [], 'attribution': '2d67d45f6b2568604ea257755fad805d16285c12d3e85fe5f81b56cb3d3bf9fd', 'outcome': [REFUSED]}),
    'projection_only': ({'enforce_budget': False}, 1, {
        'ledger_type': 'NoneType', 'ledger': None,
        'bodies': ['3199ac87224ce8128caf2727891fe96d779dccc74cff21b4039d127362fe7dc1'],
        'attribution': 'd0fa3767e580cee23dbe4bbe6b5c66eebc439104ff1300559be488a239b49572', 'outcome': ['sent']}),
}


@pytest.mark.parametrize('rowed', [True, False])
@pytest.mark.parametrize('case', sorted(TRUNK))
async def test_the_ledger_and_the_model_visible_bytes_through_the_host_are_the_trunks(case, rowed, review_cfg, tmp_path):
    block, calls, expected = TRUNK[case]
    given = _with(review_cfg, input_context=dict(block))
    if rowed and expected['ledger_type'] == 'InputBudget':
        given['plugins'] = {'rows': [ROW]}
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, budget.SERVICE) is (input_budget if expected['ledger_type'] == 'InputBudget' else None)
    assert await _budget_bytes(cfg['review']['teacher'], tmp_path / 'run', calls) == expected


async def test_the_teacher_builds_its_ledger_through_the_registry(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(input_budget, 'ledger', lambda path, cfg: built.append((path, cfg)) or 'the ledger')
    runtime = make_runtime(tmp_path, bounded=True)
    brain = teacher.TeacherBrain(runtime, client=RecordingClient())
    assert brain.input_ledger == 'the ledger' and built == [(tmp_path / 'input-budget.json', runtime.cfg)]
    # with an episode LLM cutoff the ledger is off and the client is wrapped, as before (F4 moves that branch)
    runtime = make_runtime(tmp_path / 'llm', bounded=True, budget=True)
    brain = teacher.TeacherBrain(runtime, client=RecordingClient())
    assert brain.input_ledger is None and type(brain.client).__name__ == 'BudgetedClient' and len(built) == 1


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(bounded_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(bounded_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service(budget.SERVICE) is input_budget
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
