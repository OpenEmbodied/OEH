"""Plugin `decision.prompt.llm_contract` (L5, E6): the review teacher's prompt sections after its base prompt are one collect
event (`prompt/sections`) of the new Service Definition `decision.prompt` (oeh_policy.decision.prompt_service). The frozen
interaction contract (llm_contract.py + llm_interaction_contract.md, both unchanged) is its first Provider
(oeh_policy.decision.prompt_llm_contract), and the definition's slot table orders the sections and owns their separators.
The Consumer, context_controller.initial_prompt, keeps the base prompt (its mode branches: lane G) and renders the rest
through the host. Gates G1 (local), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md.

The pinned digests were computed on the trunk ac10d2d83, where initial_prompt spelled the chain out: prompt_matrix.py
renders the same stub runtimes and the same frozen compositions on either tree."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import oeh_policy
import prompt_matrix
from oeh_policy import plugins
from oeh_policy.context import context_controller
from oeh_policy.context.context_controller import initial_prompt
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import prompt_llm_contract as provider
from oeh_policy.decision import prompt_service as prompt
from oeh_policy.llm_contract import reference_section
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_transport_registry import _imports

ROW_ID = 'decision.prompt.llm_contract'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent

# prompt_matrix.digests() on the trunk ac10d2d83: 3 modes x 2 benchmarks x 2 timing x 4 context policies x 3 timeouts x
# 2 notes x 16 flag sets, every combination; 2048 distinct prompts.
MATRIX_COUNT, MATRIX_DISTINCT = 4608, 2048
MATRIX_AGGREGATE = 'c21b855d85c573896c331ca8437e6bf063fdc2a962d9a4623708f39f29cd1540'
# prompt_matrix.composition_digests() on the trunk ac10d2d83: validated, frozen, reloaded mode-review configurations.
COMPOSITIONS = {
    'responses': '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452',
    'codex': '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452',
    'codex-null-timeout': '1a83deaccdf95ad543b410c5de07884654145b8f7e3e15faa8f9be2d9182c4f8',
    'codex-reset-policy': 'f05ee9b3e4a58aa463a5e2c0a8bddc600090d4fb05543364a9fbe373248ab17b',
    'codex-staged-reset': '7af245d1999617c135a4f2754270f671a3c3d8517c605f43c5368517c8a1173a',
    'codex-staged-optout': '40d35aa7ae18e903d9141cc8e20c09eb039674e791fc1c27fafc9f2334ba671b',
    'anthropic_messages': '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452',
    'claude_code': '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452',
    'openai_chat': '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452',
    'judgement': 'bf7a2a06b0a26a72ec6a41f1da4619e3bfcc494d350b346430287895e8568616',
    'rescue-cell': '0696f00671b7153371ce482810ac3cedc72b2008132d0d71740516d50b0efb83',
    'rescue-progress': '69cb8de61c8a276a38ac6d2ed0568bb962a694e523f28bd796836164acc604e9',
    'notes-v2': '27a3cbe01b3c0d9e0efc9ee50b30b4290461095be8ee8e48735a6b1d196637ce',
    'notes-v2-decision-refs': 'e61d56f3b32876a9c30e86e6d683e8402a5d1b1501464fb21d5588ae2b58d893',
    'every-switch': '1a9b4d6b170d5a61b55f79d46e4cb53a0c13a4ffbca36d565640256f05cbc7c3',
}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg, benchmark='robodojo', notes=None):
    return SimpleNamespace(cfg=cfg, contract=SimpleNamespace(benchmark=benchmark), notes=notes)


# --- the row, the definition and the Provider

def test_the_row_is_appended_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == (prompt.SERVICE,) and row.kind == 'method' and row.inject == ()
    assert row.module == 'decision.prompt_llm_contract' and row.package is None and row.on == {prompt.EVENT: 'sections'}
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index(ROW_ID) > ids.index('perception.locate.hang')  # append-only
    assert plugins.EVENTS[prompt.EVENT] == plugins.COLLECT
    # the section Providers today: this row, and decision.prompt.general (the general profile's, off outside it)
    assert prompt.listeners(plugins.HOST) == [row, plugins.HOST.manifest('decision.prompt.general')]
    assert prompt.check_provider(plugins.HOST.module(row), row) is provider
    assert provider.ROW == ROW_ID and provider.NAME == 'llm_contract'


def test_the_frozen_contract_fills_every_slot_in_the_declared_order():
    assert provider.SLOTS == prompt.SLOT_NAMES  # the default Provider of every slot
    assert prompt.SLOT_NAMES == ('response-timing', 'context-reset', 'token-controlled-turn', 'q2-experience',
                                 'decision-refs', 'review-judgement', 'review-rescue', 'review-rescue-progress')
    # the separators the hard-coded chain used: '\n\n' + text for the first three, '\n' + text + '\n' for the references
    assert [(slot.lead, slot.tail) for slot in prompt.SLOTS] == [('\n\n', '')] * 3 + [('\n', '\n')] * 5
    assert all(slot.required for slot in prompt.SLOTS)


@pytest.mark.parametrize('cfg', [{}, {'mode': 'fast'}, {'review': None}, None])
def test_the_provider_is_active_for_every_configuration(cfg):
    assert provider.enabled(cfg) is True


def test_the_definition_imports_nothing_of_the_package():
    found = _imports(PACKAGE / 'decision' / 'prompt_service.py', 'oeh_policy.decision.prompt_service')
    assert not {name for name in found if name.startswith('oeh_policy')}


# --- G1: no row, no change; the row lowers to no key

def test_without_the_row_the_configuration_is_what_contracts_made_it(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, prompt.SERVICE) is provider
    plugins.check(cfg)
    assert prompt.check(plugins.HOST, cfg) == [plugins.HOST.manifest(ROW_ID)]


def test_the_row_lowers_to_no_key_and_survives_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    assert initial_prompt(stub(rowed)) == initial_prompt(stub(plain))
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert disabled['plugins']['composed'] == [] and initial_prompt(stub(disabled)) == initial_prompt(stub(plain))


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
def test_a_row_config_outside_the_schema_is_refused(review_cfg, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {ROW_ID}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'config': config_value}]}})


def test_an_unknown_prompt_row_is_refused(review_cfg):
    with pytest.raises(ValueError, match=r'unknown plugin decision\.prompt\.nope'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'decision.prompt.nope'}]}})


# --- G6: the model-visible bytes, trunk against this tree

def test_every_switch_combination_renders_the_trunks_bytes():
    found = prompt_matrix.digests()
    assert len(found) == MATRIX_COUNT and len(set(found.values())) == MATRIX_DISTINCT
    assert prompt_matrix.aggregate(found) == MATRIX_AGGREGATE


def test_the_matrix_fills_every_slot_and_leaves_each_empty():
    filled = {name: 0 for name in prompt.SLOT_NAMES}
    total = 0
    for _, runtime in prompt_matrix.cases():
        total += 1
        for name, _ in provider.sections(runtime):
            filled[name] += 1
    assert all(0 < count < total for count in filled.values()), filled


def test_frozen_compositions_render_the_trunks_bytes(tmp_path):
    """G6 on real compositions: each configuration is validated, frozen, reloaded through the host and rendered."""
    assert prompt_matrix.composition_digests(tmp_path) == COMPOSITIONS


def test_the_sections_are_the_trunks_chain_byte_for_byte(review_cfg):
    """The rendered tail is the hard-coded chain of the trunk, spelled out: the base, then each section with its separator."""
    from oeh_policy.llm_contract import reset_contract, token_controlled_turn_contract
    cfg = validate_config(copy.deepcopy(review_cfg))
    cfg['review'].update(judgement=True, rescue_cell=True, decision_refs=True, rescue_progress={'socket': '/x'})
    cfg['review']['teacher'].update(context_policy='reset-policy', request_timeout_s=None)
    runtime = stub(cfg, notes={'notes': [{'schema': 'oeh.task_note.v2'}]})
    base = context_controller._initial_prompt(runtime)
    chain = (base + '\n\n' + reset_contract(staged=False, enforce_budget=True) + '\n\n' + token_controlled_turn_contract()
             + ''.join('\n' + reference_section(name) + '\n' for name in ('q2-experience', 'decision-refs', 'review-judgement',
                                                                          'review-rescue', 'review-rescue-progress')))
    assert initial_prompt(runtime) == chain


# Deliberate regressions: each turns the trunk-digest tests above red.

def _swap(monkeypatch, first, second):
    slots = list(prompt.SLOTS)
    i, j = prompt.SLOT_NAMES.index(first), prompt.SLOT_NAMES.index(second)
    slots[i], slots[j] = slots[j], slots[i]
    monkeypatch.setattr(prompt, 'SLOTS', tuple(slots))


def test_a_swapped_section_order_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    _swap(monkeypatch, 'review-judgement', 'review-rescue')
    assert prompt_matrix.aggregate(prompt_matrix.digests()) != MATRIX_AGGREGATE
    assert prompt_matrix.composition_digests(tmp_path)['every-switch'] != COMPOSITIONS['every-switch']


def test_a_changed_separator_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    slots = [slot._replace(lead='\n\n') if slot.name == 'decision-refs' else slot for slot in prompt.SLOTS]
    monkeypatch.setattr(prompt, 'SLOTS', tuple(slots))
    assert prompt_matrix.aggregate(prompt_matrix.digests()) != MATRIX_AGGREGATE
    assert prompt_matrix.composition_digests(tmp_path)['notes-v2-decision-refs'] != COMPOSITIONS['notes-v2-decision-refs']


# --- order: the slot table's, never the registry's (R6.3)

def section_row(monkeypatch, row_id, slots, answer, *, provide=(), enabled=True, extra=None, position=None):
    """A section Provider of the kind a later lane adds: a module listening on prompt/sections, registered in BUILTIN."""
    module = ModuleType(f'oeh_test_{row_id.replace(".", "_")}')
    module.enabled = lambda cfg: enabled
    module.validate_config = lambda cfg: None
    if slots is not None:
        module.SLOTS = slots
    module.sections = lambda runtime: answer
    for name, value in (extra or {}).items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest(row_id, module.__name__, package='', provide=provide, validate='validate_config', phase='backend',
                   on={prompt.EVENT: 'sections'})
    rows = list(registry.BUILTIN)
    rows.insert(len(rows) if position is None else position, row)
    monkeypatch.setattr(registry, 'BUILTIN', tuple(rows))
    return module


def optional_slot(monkeypatch, name, before=None, lead='\n\n', tail=''):
    slots = list(prompt.SLOTS)
    slots.insert(prompt.SLOT_NAMES.index(before) if before else len(slots), prompt.Slot(name, lead, tail, False))
    monkeypatch.setattr(prompt, 'SLOTS', tuple(slots))
    monkeypatch.setattr(prompt, 'SLOT_NAMES', tuple(slot.name for slot in slots))


@pytest.mark.parametrize('position', [0, None])  # first in the registry, or last
def test_a_second_provider_lands_at_its_slot_whatever_its_registry_place(review_cfg, monkeypatch, position):
    cfg = validate_config(copy.deepcopy(review_cfg))
    cfg['review'].update(judgement=True)
    trunk = initial_prompt(stub(cfg))
    optional_slot(monkeypatch, 'probe', before='review-judgement', lead='\n', tail='\n')
    section_row(monkeypatch, 'decision.prompt.probe', ('probe',), (('probe', 'PROBE'),), position=position)
    validate_config(copy.deepcopy(review_cfg))  # a composition with an optional slot of its own: accepted
    judgement = '\n' + reference_section('review-judgement') + '\n'
    assert trunk.endswith(judgement)
    assert initial_prompt(stub(cfg)) == trunk[:-len(judgement)] + '\nPROBE\n' + judgement


# --- G5: an ambiguous or incomplete composition is refused before start

def test_two_providers_of_one_slot_are_refused(review_cfg, monkeypatch):
    section_row(monkeypatch, 'decision.prompt.probe', ('review-judgement',), (('review-judgement', 'X'),))
    message = (r"^decision\.prompt: slot review-judgement is claimed by 2 active providers "
               r"\['decision\.prompt\.llm_contract', 'decision\.prompt\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=message):
        initial_prompt(stub({'mode': 'review', 'review': {'teacher': {}}}))


def test_a_required_slot_without_an_active_provider_is_refused(review_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    message = r"^decision\.prompt: no active provider fills the required slots \['response-timing', "
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # its validator runs, active or not
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN
                                                   if row.id not in (ROW_ID, 'decision.prompt.general')))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no section row registered: nothing validates it ...
    with pytest.raises(ValueError, match=message):
        initial_prompt(stub(cfg))  # ... and the Consumer refuses before the prompt exists


def test_a_partial_replacement_that_leaves_a_slot_empty_is_refused(review_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    section_row(monkeypatch, 'decision.prompt.partial', prompt.SLOT_NAMES[:-1], ())
    with pytest.raises(ValueError, match=r"required slots \['review-rescue-progress'\]"):
        validate_config(copy.deepcopy(review_cfg))


@pytest.mark.parametrize('slots,extra,message', [
    (('nope',), None, r"declares slots \['nope'\] that decision\.prompt does not order"),
    (None, None, r"listens on prompt/sections but .* does not provide decision\.prompt: missing \['SLOTS'\]"),
    ((), None, r"SLOTS is a non-empty tuple of slot names"),
    (['probe'], None, r"SLOTS is a non-empty tuple of slot names"),
    (('probe', 'probe'), None, r"declares a slot twice"),
    (('probe',), {'PROMPT': type('Prompt', (), {})}, r"exports both a prompt class \(PROMPT\) and the function form"),
])
def test_a_listener_that_is_no_section_provider_is_refused(review_cfg, monkeypatch, slots, extra, message):
    optional_slot(monkeypatch, 'probe')
    section_row(monkeypatch, 'decision.prompt.probe', slots, (), extra=extra)
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))


@pytest.mark.parametrize('answer,message', [
    ((90, 'probe section'), r"answers \(slot, text\) pairs, not 90"),  # the planner-plugins form: (order, text)
    ('probe', r"answers a sequence of \(slot, text\) pairs, not str"),
    ((('review-judgement', 'X'),), r"answered slot 'review-judgement', which it does not declare"),
    ((('probe', b'X'),), r"the text of slot probe is a str, not bytes"),
    ((('probe', 'X'), ('probe', 'Y')), r"slot probe answered twice"),
])
def test_an_answer_outside_the_contract_is_refused_at_render(review_cfg, monkeypatch, answer, message):
    optional_slot(monkeypatch, 'probe')
    section_row(monkeypatch, 'decision.prompt.probe', ('probe',), answer)
    cfg = validate_config(copy.deepcopy(review_cfg))  # the declarations are fine
    with pytest.raises(ValueError, match=message):
        initial_prompt(stub(cfg))


def test_the_answers_must_match_the_active_providers(review_cfg):
    cfg = validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=r"2 answers for 1 active section providers"):
        prompt.render(plugins.HOST, cfg, [(), ()])
    assert prompt.render(plugins.HOST, cfg, [()]) == ''


# --- G4: the Consumer reaches the sections through the definition only

def _function_imports(path, module_name, function):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    parts = module_name.split('.')
    found = set()
    for item in ast.walk(node):
        if isinstance(item, ast.ImportFrom):
            base = parts[:len(parts) - item.level] if item.level else []
            found.add('.'.join(base + ([item.module] if item.module else [])))
    return found


def test_the_consumer_imports_the_definition_and_no_section_switch():
    found = _function_imports(PACKAGE / 'context' / 'context_controller.py', 'oeh_policy.context.context_controller',
                              'initial_prompt')
    # oeh_policy.teacher: prompt_dir for the RoboDojo terminal contract, part of the base (a mode branch, lane G)
    assert found == {'oeh_policy.teacher', 'oeh_policy', 'oeh_policy.decision'}
    imports = _imports(PACKAGE / 'context' / 'context_controller.py', 'oeh_policy.context.context_controller')
    assert 'oeh_policy.decision.prompt_service' in imports or 'oeh_policy.decision' in imports
    for switch in ('oeh_policy.flywheel_refs', 'oeh_policy.review_judgement', 'oeh_policy.review_rescue_cell',
                   'oeh_policy.review_progress', 'oeh_policy.context.response_timing'):
        assert switch not in imports, switch


def test_nothing_imports_the_provider_module():
    module = 'oeh_policy.decision.prompt_llm_contract'
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        if name != module and module in _imports(path, name):
            importers.append(rel)
    assert importers == []


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service(prompt.SERVICE) is provider
    assert activation.registrations()['listeners'][prompt.EVENT] == [ROW_ID]
    runtime = stub(cfg)
    assert activation.collect(prompt.EVENT, runtime) == plugins.collect(cfg, prompt.EVENT, runtime) == [()]
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(prompt.SERVICE)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID, 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
