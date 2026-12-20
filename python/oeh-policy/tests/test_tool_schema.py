"""Plugin `tool.schema` (L5, E7): the review teacher's tool is a waterfall of steps of the new Service Definition `tool.schema`
(oeh_policy.decision.tool_service), in the order its step table declares. The configuration mode's tool
(context.action_contract._runtime_tool, unchanged: its mode branches are lane G's) is the first step, row
`tool.schema.review`; the decorators the hard-coded chain of action_contract.runtime_tool applied (flywheel_refs,
review_judgement, review_rescue_cell with review_progress inside it) are one thin row each. The Consumer,
action_contract.runtime_tool, runs the steps through the host. Gates G1 (local), G3, G4, G5, G6, G7, G8 of
docs/plugin-gates.md.

The pinned digests were computed on the trunk c03ed44c7, where runtime_tool spelled the chain out: tool_matrix.py renders the
same stub runtimes and the same frozen compositions on either tree."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import oeh_policy
import tool_matrix
from oeh_policy import plugins
from oeh_policy.context import action_contract
from oeh_policy.context.action_contract import runtime_tool
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import tool_general_neutral, tool_decision_refs, tool_review, tool_review_judgement, tool_review_rescue_cell
from oeh_policy.decision import tool_service as tool
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_review_rescue_cell import GUARD
from test_transport_registry import _imports

PACKAGE = Path(oeh_policy.__file__).parent
# row id -> (Provider module, its step), in the step table's order
ROWS = {'tool.schema.review': (tool_review, 'review'),
        'tool.schema.decision_refs': (tool_decision_refs, 'decision-refs'),
        'tool.schema.review_judgement': (tool_review_judgement, 'review-judgement'),
        'tool.schema.review_rescue_cell': (tool_review_rescue_cell, 'review-rescue'),
        'tool.schema.general_neutral': (tool_general_neutral, 'general-neutral')}
ROW_IDS = tuple(ROWS)

# tool_matrix.digests() on the trunk c03ed44c7: mode review over 3 arm layouts x 16 flag sets (x 24 rescue-cell settings with
# the cell), review-stmem over 48 and planner over 96 base settings x 16 flag sets; 1464 tools and 1440 refusals (KeyError:
# the rescue cell's decorator on a memory tool, or without the judgement), 686 distinct outcomes.
MATRIX_COUNT, MATRIX_DISTINCT = 2904, 686
MATRIX_AGGREGATE = 'a49d81ec8c13a6b7ed4afc0f01f69dbb65af025a16978b82d542e3239bd53cc1'
# tool_matrix.composition_digests() on the trunk c03ed44c7: validated, frozen, reloaded mode-review configurations.
PLAIN = '9b4ed8682377ea96a97fd683b7a99699def9416967f7a1b3889c729bfb8c7fac'
COMPOSITIONS = {
    'responses': PLAIN, 'codex': PLAIN, 'codex-null-timeout': PLAIN, 'codex-reset-policy': PLAIN, 'codex-staged-reset': PLAIN,
    'codex-staged-optout': PLAIN, 'anthropic_messages': PLAIN, 'claude_code': PLAIN, 'openai_chat': PLAIN, 'notes-v2': PLAIN,
    'judgement': '2579f7788a6a749c094b3fca11abc69835adf4a23f79b5816f01aef0a8519e44',
    'rescue-cell': '02145cf2171a40f5d6a98c4422687111130f1862666ab9656fa2591b09389ce4',
    'rescue-progress': 'e4a82aa0f2acd5def7662fe00aa5c7fb9ae2967c8f26995060a9c5706fd019cb',
    'notes-v2-decision-refs': '20cd8a54eebc387211f2261072483d7b423bb00c65ed55142c60396f07a56cd9',
    'every-switch': '45103261e7157e4c8360af1560034ea544ae4c986876109e8565e4e7761919ad',
    'rescue-rows': '7ce4a1b467b538ddca27d5faff79955c8d1c796f3c1675336936d4190ae4b6c2',
    'rescue-auto-model': 'f8b1ab1fdf08e99bdd5612314f433dc9eaf506c3ec964631313339ec104584e5',
    'rescue-skills-model': 'a2eec6c2e10b9e58804afabfdc900632331e16386c6e9ed79a69669200d0fa5b',
    'takeover': 'c253708868ec40f43629db1056f0d56ac996f996f4436cb768219461f84852a1',
    'takeover-observed-only': 'cc82bebcc7837103281fb82934a7622c1d94c2e30433943c180f65685641137d',
    'every-tool-switch': 'a34f1ada0e93c31cb150ca95684d262c5f5a63933ae799ae501f24f517584764',
}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg, arms=('left', 'right'), gripper=True):
    return SimpleNamespace(cfg=cfg, method=SimpleNamespace(arms=arms, gripper=gripper))


def every_flag(cfg):
    cfg = copy.deepcopy(cfg)
    cfg['review'].update(decision_refs=True, judgement=True, rescue_cell=True, rescue_progress={'socket': '/x'})
    return cfg


# --- the rows, the definition and the Providers

def test_the_rows_are_appended_in_the_step_order_and_listen_on_the_waterfall():
    ids = [m.id for m in registry.BUILTIN]
    for row_id, (module, step) in ROWS.items():
        row = plugins.HOST.manifest(row_id)
        assert row.module == module.__name__[len('oeh_policy.'):] and row.package is None and row.kind == 'method'
        assert row.on == {tool.EVENT: 'tool'} and row.inject == () and row.enabled == 'enabled'
        assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
        assert row.provide == ((tool.SERVICE,) if step == 'review' else ())  # one Provider of the key (R3.2)
        assert ids.count(row_id) == 1 and ids.index(row_id) > ids.index('decision.prompt.llm_contract')  # append-only
        assert module.ROW == row_id and module.STEP == step and tool.check_provider(plugins.HOST.module(row), row) is module
    assert plugins.EVENTS[tool.EVENT] == plugins.WATERFALL == tool.MODE
    assert [row.id for row in tool.listeners(plugins.HOST)] == list(ROW_IDS)  # the step rows today


def test_the_step_table_is_the_trunks_chain():
    assert tool.STEP_NAMES == ('review', 'decision-refs', 'review-judgement', 'review-rescue', 'general-neutral')
    assert tool.STEP_NAMES == tuple(step for _, step in ROWS.values())
    assert all(step.required for step in tool.STEPS)
    assert tool.SERVICE == 'tool.schema' and tool.EVENT == 'tool/schema' and tool.ROW_PREFIX == 'tool.schema.'


@pytest.mark.parametrize('cfg', [{}, {'mode': 'fast'}, {'review': None}, None])
@pytest.mark.parametrize('module', [module for module, _ in ROWS.values()])
def test_the_providers_are_active_for_every_configuration(module, cfg):
    assert module.enabled(cfg) is True


def test_the_definition_imports_nothing_of_the_package():
    found = _imports(PACKAGE / 'decision' / 'tool_service.py', 'oeh_policy.decision.tool_service')
    assert not {name for name in found if name.startswith('oeh_policy')}


def test_each_row_module_imports_only_its_definition_at_its_top():
    for module, _ in ROWS.values():
        path = Path(module.__file__)
        tree = ast.parse(path.read_text(encoding='utf-8'))
        assert [(n.level, n.module) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))] == [(1, 'tool_service')]


# --- G1: no row, no change; the rows lower to no key

def test_without_the_rows_the_configuration_is_what_contracts_made_it(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert all(plugins.active(cfg, row_id) for row_id in ROW_IDS) and plugins.service(cfg, tool.SERVICE) is tool_review
    plugins.check(cfg)
    assert [(step.name, row.id) for step, row in tool.check(plugins.HOST, cfg)] == [
        (step, row_id) for row_id, (_, step) in ROWS.items()]


def test_the_rows_lower_to_no_key_and_survive_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rows = [{'id': row_id} for row_id in ROW_IDS]
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': rows}})
    assert rowed['plugins'] == {'rows': rows, 'composed': sorted(ROW_IDS)}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    assert json.dumps(runtime_tool(stub(every_flag(rowed)))) == json.dumps(runtime_tool(stub(every_flag(plain))))
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**row, 'disabled': True} for row in rows]}})
    assert disabled['plugins']['composed'] == []
    assert json.dumps(runtime_tool(stub(disabled))) == json.dumps(runtime_tool(stub(plain)))


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
@pytest.mark.parametrize('row_id', ROW_IDS)
def test_a_row_config_outside_the_schema_is_refused(review_cfg, row_id, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {row_id}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': row_id, 'config': config_value}]}})


def test_an_unknown_tool_row_is_refused(review_cfg):
    with pytest.raises(ValueError, match=r'unknown plugin tool\.schema\.nope'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'tool.schema.nope'}]}})


# --- G6: the model-visible bytes, trunk against this tree

def test_every_switch_combination_renders_the_trunks_bytes():
    found = tool_matrix.digests()
    assert len(found) == MATRIX_COUNT and len(set(found.values())) == MATRIX_DISTINCT
    assert tool_matrix.aggregate(found) == MATRIX_AGGREGATE


def test_the_matrix_turns_every_decorator_on_and_off():
    """Each decorator step changes the tool in some cases and leaves it alone in others, and each switch the rescue cell's
    decorator reads changes some tool: the matrix exercises every one."""
    outcomes = {key: tool_matrix.outcome(r) for key, r in tool_matrix.cases()}
    changed = {name: 0 for name in (*tool_matrix.FLAGS, 'takeover', 'auto', 'skills', 'rows')}
    for key, value in outcomes.items():
        # mode, method, tree, policy, base bits, flag bits, then the rescue cell's takeover, auto, skills, rows
        parts = key.split('|')
        if value.startswith('raise'):
            continue
        for index, name in enumerate(tool_matrix.FLAGS):
            flags = list(parts[5])
            flags[index] = '01'[flags[index] == '0']
            other = outcomes.get('|'.join([*parts[:5], ''.join(flags), *parts[6:]]), 'raise')
            changed[name] += not other.startswith('raise') and other != value
        for index, name in enumerate(('takeover', 'auto', 'skills', 'rows'), start=6):
            for alternative in (tool_matrix.TAKEOVER, ('False', 'True'), ('False', 'True'), ('default', '8'))[index - 6]:
                other = outcomes.get('|'.join([*parts[:index], alternative, *parts[index + 1:]]), value)
                changed[name] += other != value
    assert all(changed.values()), changed
    assert sum(1 for value in outcomes.values() if value.startswith('raise KeyError')) == 1440


def test_frozen_compositions_render_the_trunks_bytes(tmp_path):
    """G6 on real compositions: each configuration is validated, frozen, reloaded through the host and its tool rendered."""
    assert tool_matrix.composition_digests(tmp_path) == COMPOSITIONS


def test_the_steps_are_the_trunks_chain_byte_for_byte(review_cfg):
    """The tool is the hard-coded chain of the trunk, spelled out: the mode's tool, then each decorator under its switch."""
    from oeh_policy import flywheel_refs, review_judgement, review_rescue_cell
    cfg = every_flag(validate_config(copy.deepcopy(review_cfg)))
    chain = action_contract._runtime_tool(stub(cfg))
    chain = review_rescue_cell.decorate_tool(review_judgement.decorate_tool(flywheel_refs.decorate_tool(chain)), cfg)
    assert json.dumps(runtime_tool(stub(cfg))) == json.dumps(chain)
    assert list(chain['parameters']['properties'])[-4:] == ['assessment', 'decision_refs', 'judgement', 'rescue']
    assert 'watch' in chain['parameters']['properties']['rescue']['anyOf'][1]['properties']  # review_progress, inside


def test_the_teacher_entry_point_delegates(review_cfg):
    """teacher.runtime_tool is a compatibility entry point: it returns action_contract.runtime_tool's tool, nothing of its own."""
    from oeh_policy import teacher
    cfg = every_flag(validate_config(copy.deepcopy(review_cfg)))
    assert json.dumps(teacher.runtime_tool(stub(cfg))) == json.dumps(runtime_tool(stub(cfg)))
    found = _function_imports(PACKAGE / 'teacher.py', 'oeh_policy.teacher', 'runtime_tool')
    assert found == {'oeh_policy.context.action_contract'}


# Deliberate regressions: each turns the trunk-digest tests above red.

def _swap(monkeypatch, first, second):
    steps = list(tool.STEPS)
    i, j = tool.STEP_NAMES.index(first), tool.STEP_NAMES.index(second)
    steps[i], steps[j] = steps[j], steps[i]
    monkeypatch.setattr(tool, 'STEPS', tuple(steps))
    monkeypatch.setattr(tool, 'STEP_NAMES', tuple(step.name for step in steps))


def test_a_swapped_step_order_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    _swap(monkeypatch, 'decision-refs', 'review-judgement')
    assert tool_matrix.aggregate(tool_matrix.digests()) != MATRIX_AGGREGATE
    assert tool_matrix.composition_digests(tmp_path)['every-tool-switch'] != COMPOSITIONS['every-tool-switch']


def test_a_dropped_step_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    monkeypatch.setattr(tool_decision_refs, 'tool', lambda value, runtime: value)  # the step passes the tool on untouched
    assert tool_matrix.aggregate(tool_matrix.digests()) != MATRIX_AGGREGATE
    assert tool_matrix.composition_digests(tmp_path)['notes-v2-decision-refs'] != COMPOSITIONS['notes-v2-decision-refs']


def _registry_reversed(monkeypatch):
    """The step rows registered in the reverse of their step order (still after every other row)."""
    rows = [row for row in registry.BUILTIN if row.id not in ROWS]
    monkeypatch.setattr(registry, 'BUILTIN', tuple(rows) + tuple(reversed([plugins.HOST.manifest(i) for i in ROW_IDS])))


def test_the_registry_order_is_not_the_order(monkeypatch):
    """R6.3: registering the step rows in another order changes no byte; the place of a step is the table's."""
    _registry_reversed(monkeypatch)
    assert [row.id for row in tool.listeners(plugins.HOST)] == list(reversed(ROW_IDS))
    assert tool_matrix.aggregate(tool_matrix.digests()) == MATRIX_AGGREGATE


def test_a_registry_order_pipe_turns_the_trunk_digests_red(monkeypatch):
    """The host's own waterfall runs the listeners in registry order: as the Consumer's pipe, it breaks the tool as soon as
    the registry order is not the table's."""
    _registry_reversed(monkeypatch)
    monkeypatch.setattr(tool, 'run', lambda host, cfg, runtime: host.waterfall(cfg, tool.EVENT, None, runtime))
    assert tool_matrix.aggregate(tool_matrix.digests()) != MATRIX_AGGREGATE


# --- order: the step table's, never the registry's (R6.3)

def step_row(monkeypatch, row_id, step, answer, *, provide=(), enabled=True, extra=None, position=None):
    """A step Provider of the kind a later lane adds: a module listening on tool/schema, registered in BUILTIN."""
    module = ModuleType(f'oeh_test_{row_id.replace(".", "_")}')
    module.enabled = lambda cfg: enabled
    module.validate_config = lambda cfg: None
    if step is not None:
        module.STEP = step
    module.tool = answer
    for name, value in (extra or {}).items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest(row_id, module.__name__, package='', provide=provide, validate='validate_config', phase='backend',
                   on={tool.EVENT: 'tool'})
    rows = list(registry.BUILTIN)
    rows.insert(len(rows) if position is None else position, row)
    monkeypatch.setattr(registry, 'BUILTIN', tuple(rows))
    return module


def optional_step(monkeypatch, name, before=None):
    steps = list(tool.STEPS)
    steps.insert(tool.STEP_NAMES.index(before) if before else len(steps), tool.Step(name, False))
    monkeypatch.setattr(tool, 'STEPS', tuple(steps))
    monkeypatch.setattr(tool, 'STEP_NAMES', tuple(step.name for step in steps))


def probe(value, runtime):
    value['parameters']['properties']['probe'] = {'type': 'null'}
    return value


@pytest.mark.parametrize('position', [0, None])  # first in the registry, or last
def test_a_further_step_runs_at_its_place_whatever_its_registry_place(review_cfg, monkeypatch, position):
    cfg = every_flag(validate_config(copy.deepcopy(review_cfg)))
    optional_step(monkeypatch, 'probe', before='review-judgement')
    step_row(monkeypatch, 'tool.schema.probe', 'probe', probe, position=position)
    validate_config(copy.deepcopy(review_cfg))  # a composition with an optional step of its own: accepted
    names = list(runtime_tool(stub(cfg))['parameters']['properties'])
    assert names[-4:] == ['decision_refs', 'probe', 'judgement', 'rescue']


# --- G5: an ambiguous or incomplete composition is refused before start

def test_two_providers_of_one_step_are_refused(review_cfg, monkeypatch):
    step_row(monkeypatch, 'tool.schema.probe', 'review-judgement', probe)
    message = (r"^tool\.schema: step review-judgement is claimed by 2 active providers "
               r"\['tool\.schema\.review_judgement', 'tool\.schema\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=message):
        runtime_tool(stub({'mode': 'review', 'review': {'teacher': {}}}))


@pytest.mark.parametrize('row_id', ROW_IDS)
def test_a_required_step_without_an_active_provider_is_refused(review_cfg, monkeypatch, row_id):
    module, step = ROWS[row_id]
    cfg = validate_config(copy.deepcopy(review_cfg))
    message = rf"^tool\.schema: no active provider fills the required steps \['{step}'\]"
    monkeypatch.setattr(module, 'enabled', lambda cfg: False)  # the row is there, its switch off
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # every step row's validator runs the check, active or not
    with pytest.raises(ValueError, match=message):
        runtime_tool(stub(cfg))  # and the Consumer, before the tool exists
    monkeypatch.undo()
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id != row_id))  # the row is gone
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # the other step rows' validators
    with pytest.raises(ValueError, match=message):
        runtime_tool(stub(cfg))


def test_without_any_step_row_the_tool_is_refused_before_it_exists(review_cfg, monkeypatch):
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id not in ROWS))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no step row registered: nothing validates it ...
    with pytest.raises(ValueError, match=r"no active provider fills the required steps \['review', 'decision-refs', "):
        runtime_tool(stub(cfg))


@pytest.mark.parametrize('step,extra,message', [
    ('nope', None, r"declares step 'nope', which tool\.schema does not order"),
    (None, None, r"listens on tool/schema but .* does not provide tool\.schema: missing \['STEP'\]"),
    (('probe',), None, r"STEP is one step name, not \('probe',\)"),
    ('probe', {'TOOL': type('Tool', (), {})}, r"exports both a tool class \(TOOL\) and the function form"),
])
def test_a_listener_that_is_no_step_provider_is_refused(review_cfg, monkeypatch, step, extra, message):
    optional_step(monkeypatch, 'probe')
    step_row(monkeypatch, 'tool.schema.probe', step, probe, extra=extra)
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))


def test_a_listener_without_its_function_is_refused(review_cfg, monkeypatch):
    optional_step(monkeypatch, 'probe')
    module = step_row(monkeypatch, 'tool.schema.probe', 'probe', probe)
    del module.tool
    with pytest.raises(ValueError, match=r"missing \['tool'\]"):
        validate_config(copy.deepcopy(review_cfg))


@pytest.mark.parametrize('answer', [None, 'tool', ['tool']])
def test_a_step_that_returns_no_tool_is_refused_at_run(review_cfg, monkeypatch, answer):
    optional_step(monkeypatch, 'probe')
    step_row(monkeypatch, 'tool.schema.probe', 'probe', lambda value, runtime: answer)
    cfg = validate_config(copy.deepcopy(review_cfg))  # the declarations are fine
    with pytest.raises(ValueError, match=r"plugin tool\.schema\.probe: step probe returns the tool, a dict, not"):
        runtime_tool(stub(cfg))


def test_the_event_must_dispatch_by_waterfall(review_cfg, monkeypatch):
    cfg = validate_config(copy.deepcopy(review_cfg))
    monkeypatch.setitem(plugins.HOST.events, tool.EVENT, plugins.COLLECT)
    with pytest.raises(ValueError, match=r"^tool\.schema: tool/schema dispatches by collect, not waterfall"):
        runtime_tool(stub(cfg))


@pytest.mark.parametrize('steps,message', [
    ((tool.Step('review', True), tool.Step('review', True)), 'a step name is declared twice'),
    ((tool.Step('review', False),), 'the first step makes the tool and is required'),
    ((), 'the first step makes the tool and is required'),
    ((tool.Step('review', 'yes'),), 'malformed step'),
])
def test_the_step_table_refuses_a_malformed_table(monkeypatch, steps, message):
    monkeypatch.setattr(tool, 'STEPS', steps)
    monkeypatch.setattr(tool, 'STEP_NAMES', tuple(step.name for step in steps))
    with pytest.raises(ValueError, match=message):
        tool._check_table()


# --- G4: the Consumer reaches the steps through the definition only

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


def test_the_consumer_imports_the_definition_and_no_decorator():
    path, name = PACKAGE / 'context' / 'action_contract.py', 'oeh_policy.context.action_contract'
    assert _function_imports(path, name, 'runtime_tool') == {'oeh_policy', 'oeh_policy.decision.tool_service'}
    imports = _imports(path, name)
    for decorator in ('oeh_policy.flywheel_refs', 'oeh_policy.review_judgement', 'oeh_policy.review_rescue_cell',
                      'oeh_policy.review_progress'):
        assert decorator not in imports, decorator


def test_nothing_imports_the_provider_modules():
    modules = {module.__name__ for module, _ in ROWS.values()}
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        if name not in modules and modules & _imports(path, name):
            importers.append(rel)
    assert importers == []


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': row_id} for row_id in ROW_IDS]}})
    activation = plugins.activate(cfg)
    assert activation.service(tool.SERVICE) is tool_review
    assert activation.registrations()['listeners'][tool.EVENT] == list(ROW_IDS)
    runtime = stub(cfg)
    assert activation.waterfall(tool.EVENT, None, runtime) == plugins.waterfall(cfg, tool.EVENT, None, runtime) == runtime_tool(runtime)
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(tool.SERVICE)


# --- G8

@pytest.mark.parametrize('row_id', ROW_IDS)
def test_the_readme_carries_the_contract_sections(row_id):
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + row_id + '\n', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
