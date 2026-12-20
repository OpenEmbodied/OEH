"""Plugins `memory.spatial` (L6) and `perception.stmem` (L3), F7: the two halves of the cut through the L3<->L6 stmem ring.
Service Definitions memory.spatial_definition (memory.spatial) and perception.memory_evidence_definition
(scene.memory_evidence), Providers memory.spatial and perception.stmem_evidence. Gates G1, G3, G4, G5, G6 (in-tree part), G7,
G8 of docs/plugin-gates.md."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

import oeh_policy
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.memory import spatial, spatial_definition, stmem_completeness, stmem_images, stmem_llm_contract
from oeh_policy.perception import errors, memory_evidence_definition as evidence, stmem_evidence, stmem_geometry
from oeh_policy.plugins import registry
from oeh_plugins import Host, Manifest

PACKAGE = Path(oeh_policy.__file__).parent
ROWS = [{'id': 'perception.stmem'}, {'id': 'memory.spatial'}]


@pytest.fixture
def stmem_cfg(config, tmp_path):
    """A review-stmem configuration, as test_stmem_integration builds it (`config` stays the fast one)."""
    template = json.loads((Path(__file__).parents[1] / 'examples/openwam-review-stmem.template.json').read_text())
    calibration = tmp_path / 'calibration.json'
    calibration.write_text(json.dumps({'cam_head': {'K': [[100, 0, 8], [0, 100, 6], [0, 0, 1]],
        'world_from_camera': np.eye(4).tolist(), 'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}}))
    kernel = tmp_path / 'kernel'
    kernel.write_text('fixture')
    cfg = copy.deepcopy(config)
    cfg.update(mode='review-stmem', review=template['review'], stmem=template['stmem'], kernel=str(kernel))
    cfg['stmem']['calibration_file'] = str(calibration)
    return cfg


def _with_rows(cfg, *rows):
    return {**copy.deepcopy(cfg), 'plugins': {'rows': list(rows)}}


def test_the_rows_are_registered_once_after_the_locate_rows_and_provide_the_services():
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count('perception.stmem') == 1 and ids.count('memory.spatial') == 1
    assert ids.index('perception.locate.hang') < ids.index('perception.stmem') < ids.index('memory.spatial')
    row = plugins.HOST.manifest('perception.stmem')
    assert (row.kind, row.provide, row.inject, row.phase) == ('perception', ('scene.memory_evidence',), (), 'backend')
    row = plugins.HOST.manifest('memory.spatial')
    assert (row.provide, row.inject, row.phase) == (('memory.spatial',), ('scene.memory_evidence',), 'backend')
    assert [p.id for p in plugins.providers('scene.memory_evidence')] == ['perception.stmem']
    assert [p.id for p in plugins.providers('memory.spatial')] == ['memory.spatial']
    assert evidence.default(plugins.HOST) is stmem_evidence and spatial_definition.default(plugins.HOST) is spatial


@pytest.mark.parametrize('mode', ['fast', 'review', 'review-stmem', 'planner', None, 7])
def test_both_rows_are_active_exactly_when_stmem_runs(mode):
    cfg = {'mode': mode}
    on = mode in ('review-stmem', 'planner')
    assert evidence.stmem_on(cfg) is on and stmem_evidence.enabled(cfg) is on and spatial.enabled(cfg) is on
    assert plugins.active(cfg, 'perception.stmem') is on and plugins.active(cfg, 'memory.spatial') is on
    assert not evidence.stmem_on(None) and not evidence.stmem_on([])


# G1: no row, no change
def test_without_rows_the_configuration_is_untouched(config, stmem_cfg):
    for cfg in (config, stmem_cfg):
        before = json.dumps(cfg, sort_keys=True)
        checked = validate_config(copy.deepcopy(cfg))
        assert json.dumps(cfg, sort_keys=True) == before and 'plugins' not in checked
    assert not plugins.active(validate_config(copy.deepcopy(config)), 'memory.spatial')
    checked = validate_config(copy.deepcopy(stmem_cfg))
    assert plugins.service(checked, 'memory.spatial') is spatial
    assert plugins.service(checked, 'scene.memory_evidence') is stmem_evidence


def test_the_rows_add_only_their_record(stmem_cfg):
    plain = validate_config(copy.deepcopy(stmem_cfg))
    rowed = validate_config(_with_rows(stmem_cfg, *ROWS))
    assert rowed['plugins'] == {'rows': ROWS, 'composed': ['memory.spatial', 'perception.stmem']}  # composed is sorted
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.identity(rowed) != plugins.identity(validate_config(_with_rows(stmem_cfg))) and digest(rowed) != digest(plain)


# G3
def test_a_frozen_composition_with_the_rows_validates_again_unchanged(stmem_cfg):
    frozen = validate_config(_with_rows(stmem_cfg, *ROWS))
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': ['memory.spatial']}})


# G4: the ring is cut; the definitions import nothing of the package
def _is_module(name):
    path = PACKAGE.joinpath(*name.split('.')[1:])
    return path.with_suffix('.py').is_file() or (path / '__init__.py').is_file()


def _imported(path):
    """Every oeh_policy module a file imports (top level or lazily), relative imports resolved."""
    parts = ('oeh_policy.' + path.relative_to(PACKAGE).with_suffix('').as_posix().replace('/', '.')).split('.')
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            found |= {f'{module}.{a.name}' if _is_module(f'{module}.{a.name}') else module for a in node.names}
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
    return {m for m in found if m == 'oeh_policy' or m.startswith('oeh_policy.')}


# L3 -> L6: since F7b perception imports no memory or context module and no L6 definition at all; the whole-package scan
# (alias shells aside) is tests/test_memory_stmem_helpers.py
# L6 -> L3: memory reaches perception through this definition only
MEMORY_MAY_IMPORT = {'oeh_policy.perception.memory_evidence_definition'}
# (the root-level names are the compat shells of perception modules; stmem_confirmation and stmem_semantics are memory's since F7b)
L3_OF_MEMORY = ('oeh_policy.perception',) + tuple(
    'oeh_policy.' + name for name in ('stmem_calibration', 'stmem_crossview', 'stmem_geometry', 'stmem_inference',
                                      'stmem_perception'))


def _under(module, roots):
    return any(module == root or module.startswith(root + '.') for root in roots)


def test_the_stmem_model_call_helpers_reach_spatial_memory_through_its_definition():
    # memory-side since F7b (memory.stmem_confirmation, memory.stmem_semantics, memory.stmem_semantic_client)
    for name in ('stmem_confirmation.py', 'stmem_semantics.py', 'stmem_semantic_client.py'):
        found = _imported(PACKAGE / 'memory' / name)
        assert 'oeh_policy.memory.spatial_definition' in found, name
        assert not found & {'oeh_policy.memory.stmem_images', 'oeh_policy.memory.stmem_completeness',
                            'oeh_policy.memory.stmem_llm_contract', 'oeh_policy.context.input_context'}, name


def test_memory_imports_no_perception_module_but_the_evidence_definition():
    found = {(p.name, m) for p in sorted((PACKAGE / 'memory').glob('*.py')) for m in _imported(p)
             if _under(m, L3_OF_MEMORY) and m not in MEMORY_MAY_IMPORT}
    assert not found, sorted(found)
    for name in ('stmem.py', 'spatial_service.py', 'spatial.py', 'spatial_definition.py'):
        assert MEMORY_MAY_IMPORT <= _imported(PACKAGE / 'memory' / name), name


def _imports_of(path):
    nodes = [n for n in ast.walk(ast.parse(path.read_text(encoding='utf-8'))) if isinstance(n, (ast.Import, ast.ImportFrom))]
    return [(getattr(n, 'level', 0), getattr(n, 'module', None), [a.name for a in n.names]) for n in nodes]


def test_the_definitions_import_nothing_of_the_package_but_the_lower_definition():
    # the L3 definition imports nothing; the L6 one only the L3 one, for MemoryLLMContractError (downward, R1.4; F7b)
    assert _imports_of(PACKAGE / 'perception' / 'memory_evidence_definition.py') == [(0, '__future__', ['annotations'])]
    assert _imports_of(PACKAGE / 'memory' / 'spatial_definition.py') == [
        (2, 'perception.memory_evidence_definition', ['MemoryLLMContractError'])]


def _function(path, name):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return next(ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_the_moved_code_is_the_code_it_replaced():
    # the rounding of a confirmation request is context.input_context.rounded, one syntax tree, until context.views owns it
    assert _function(PACKAGE / 'memory' / 'spatial_definition.py', 'rounded') == \
        _function(PACKAGE / 'context' / 'input_context.py', 'rounded')
    from oeh_policy.context.input_context import rounded
    value = {'a': [1.234567, 2, {'b': 0.000049}], 'c': 'x', 'd': 3.0}
    assert spatial_definition.rounded(value) == rounded(value)
    # the memory LLM contract: the very objects under the old paths
    import oeh_policy.stmem_llm_contract as old
    for name in ('INITIAL_PURPOSES', 'REJECTED_PURPOSES', 'MemoryLLMContractError', 'ask', 'authorize'):
        assert getattr(stmem_llm_contract, name) is getattr(spatial_definition, name) is getattr(old, name), name
    assert spatial_definition.MemoryLLMContractError is evidence.MemoryLLMContractError  # the L3 definition's class (F7b)
    # the reason memory admits a geometry_unavailable batch by is the error the worker raises
    assert errors.MetricScaleUnavailable.code == evidence.GEOMETRY_UNAVAILABLE == 'multiview_metric_scale_inconsistent'


# G5
def test_an_unknown_row_is_refused_before_start(stmem_cfg):
    with pytest.raises(ValueError, match='unknown plugin memory.spatials'):
        validate_config(_with_rows(stmem_cfg, {'id': 'memory.spatials'}))


@pytest.mark.parametrize('row', ['perception.stmem', 'memory.spatial'])
def test_a_row_with_a_config_is_refused_not_ignored(stmem_cfg, row):
    with pytest.raises(ValueError, match=rf'plugin {row}: config/x: unknown key'):
        validate_config(_with_rows(stmem_cfg, {'id': row, 'config': {'x': 1}}))


@pytest.mark.parametrize('row,service', [('perception.stmem', 'scene.memory_evidence'), ('memory.spatial', 'memory.spatial')])
def test_a_composition_that_leaves_a_service_stmem_needs_without_its_provider_is_refused(stmem_cfg, row, service):
    with pytest.raises(ValueError, match=rf'plugin {row} provides {service}, which stmem needs in mode review-stmem'):
        validate_config(_with_rows(stmem_cfg, {'id': row, 'disabled': True}))


@pytest.mark.parametrize('row,what', [('perception.stmem', "records the stmem worker's evidence"),
                                      ('memory.spatial', 'records spatial memory')])
def test_a_row_composed_while_stmem_does_not_run_is_refused(config, row, what):
    with pytest.raises(ValueError, match=rf"plugin {row} {what}, but stmem does not run \(mode 'fast'\)"):
        validate_config(_with_rows(config, {'id': row}))
    off = validate_config(_with_rows(config, {'id': row, 'disabled': True}))
    assert off['plugins']['composed'] == [] and not plugins.active(off, row)


def test_a_registry_without_the_memory_row_is_refused_while_stmem_runs(stmem_cfg, config, monkeypatch):
    monkeypatch.setattr(registry, 'BUILTIN', tuple(m for m in registry.BUILTIN if m.id != 'memory.spatial'))
    with pytest.raises(ValueError, match='stmem runs in mode review-stmem, but no plugin memory.spatial provides memory.spatial'):
        validate_config(copy.deepcopy(stmem_cfg))
    validate_config(copy.deepcopy(config))  # stmem off: nothing asks for it


def test_a_registry_without_the_evidence_row_is_refused_while_stmem_runs(stmem_cfg, config, monkeypatch):
    monkeypatch.setattr(registry, 'BUILTIN', tuple(m for m in registry.BUILTIN if m.id != 'perception.stmem'))
    with pytest.raises(ValueError, match='no scene.memory_evidence provider perception.stmem'):
        validate_config(copy.deepcopy(stmem_cfg))
    validate_config(copy.deepcopy(config))


def test_a_consumer_of_the_evidence_without_an_active_provider_is_refused_before_start():
    host = Host('oeh_policy', plugins.EVENTS, lambda: (plugins.HOST.manifest('memory.spatial'),))
    with pytest.raises(ValueError, match=r"plugin memory.spatial needs \['scene.memory_evidence'\]"):
        host.check({'mode': 'review-stmem'})
    host.check({'mode': 'fast'})


def test_a_second_active_evidence_provider_is_refused(stmem_cfg, monkeypatch):
    copy_row = Manifest('perception.stmem.copy', 'perception.stmem_evidence', kind='perception',
                        provide=('scene.memory_evidence',), enabled='enabled', validate=None)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (copy_row,))
    with pytest.raises(ValueError, match=r'service scene.memory_evidence has 2 active providers'):
        validate_config(copy.deepcopy(stmem_cfg))


@pytest.mark.parametrize('module,name,match', [
    (stmem_evidence, 'align_box', r"does not provide scene.memory_evidence: missing \['align_box'\]"),
    (spatial, 'COMPLETENESS_PROMPT', r"does not provide memory.spatial: missing \['COMPLETENESS_PROMPT'\]")])
def test_a_provider_off_its_contract_is_refused_before_start(stmem_cfg, monkeypatch, module, name, match):
    monkeypatch.delattr(module, name)
    with pytest.raises(ValueError, match=match):
        validate_config(copy.deepcopy(stmem_cfg))


@pytest.mark.parametrize('module,entry', [(stmem_evidence, 'EVIDENCE'), (spatial, 'SPATIAL_MEMORY')])
def test_a_provider_mixing_the_class_form_is_refused(stmem_cfg, monkeypatch, module, entry):
    monkeypatch.setattr(module, entry, type(entry, (), {}), raising=False)
    with pytest.raises(ValueError, match='exports both'):
        validate_config(copy.deepcopy(stmem_cfg))


# G6 (in-tree part; the cross-tree byte comparison runs outside the test suite): what the host serves is what the direct
# imports gave
def test_the_host_serves_the_objects_the_direct_imports_gave():
    from oeh_policy.memory import stmem, stmem_confirmation
    served = stmem._evidence()
    assert (served.rotation, served.align_box, served.angular_velocity) == \
        (stmem_geometry.rotation, stmem_geometry.align_box, stmem_geometry.angular_velocity)
    served = stmem_confirmation._spatial()
    assert served.semantic_object_input is stmem_images.semantic_object_input
    assert served.COMPLETENESS_PROMPT is stmem_completeness.COMPLETENESS_PROMPT


def test_the_semantic_channel_takes_its_input_ledger_and_estimate_through_the_definitions(tmp_path, monkeypatch):
    """SemanticClient (F6 handoff): the input ledger of the Provider that owns review.teacher.input_context and the default
    estimate, as the direct InputBudget / input_estimate gave them."""
    import time
    from types import SimpleNamespace
    from PIL import Image
    from oeh_policy import codex_teacher
    from oeh_policy.context.input_context import input_estimate, validate
    from oeh_policy.memory.stmem_semantic_client import SemanticClient
    sent = []

    def create(body):
        sent.append(body)
        return {'output': [{'type': 'function_call', 'call_id': 'c', 'arguments': json.dumps({'result_json': '{"objects":[]}'})}],
                'usage': {'input_tokens': 10, 'output_tokens': 1}}, []
    monkeypatch.setattr(codex_teacher, 'CodexClient', lambda *a, **kw: SimpleNamespace(create=create))
    image = tmp_path / 'object.png'
    Image.new('RGB', (40, 30), 'blue').save(image)
    block = validate({})
    cfg = {'api': 'codex_app_server', 'model': 'fixture', 'reasoning_effort': 'low', 'request_timeout_s': 10,
           'input_context': block, 'input_budget_file': str(tmp_path / 'input-budget.json')}
    semantic = SemanticClient(cfg, tmp_path / 'semantic')
    result = semantic.ask('describe', [image], time.monotonic() + 20,
                          interaction={'purpose': 'first_entity_description', 'request_id': 'r1'})
    assert result == {'objects': []} and len(sent) == 1
    row = json.loads((tmp_path / 'semantic' / 'calls.jsonl').read_text().splitlines()[-1])
    schema = {'type': 'object', 'properties': {'result_json': {'type': 'string'}}, 'required': ['result_json'],
              'additionalProperties': False}
    tool = {'type': 'function', 'name': 'perception_result', 'description': 'Report visual perception', 'parameters': schema,
            'strict': True}  # the semantic channel's tool (memory.stmem_semantic_client.SemanticClient.ask)
    assert row['input_attribution'] == input_estimate(sent[0], semantic.prompt, tool, block)
    assert row['input_attribution']['estimated_input'] > 0
    ledger = json.loads((tmp_path / 'input-budget.json').read_text())
    assert 'semantic' in json.dumps(ledger)  # reserved and settled on the semantic channel of the input ledger


# G7: activate the frozen composition, dispose it, and no registration of the rows remains
def test_disposing_the_activation_leaves_no_registration_of_the_rows(stmem_cfg):
    before = {'ids': [p.id for p in registry.plugins()], 'held': dict(plugins.HOST._held)}
    cfg = validate_config(_with_rows(stmem_cfg, *ROWS))
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert {'perception.stmem', 'memory.spatial'} <= set(held['plugins'])
    assert held['services']['scene.memory_evidence'] == ['perception.stmem']
    assert held['services']['memory.spatial'] == ['memory.spatial']
    assert activation.service('memory.spatial') is spatial and activation.service('scene.memory_evidence') is stmem_evidence
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']
    assert stmem_evidence.rotation is stmem_geometry.rotation


# G8
@pytest.mark.parametrize('readme,row', [('memory', 'memory.spatial'), ('perception', 'perception.stmem')])
def test_the_readme_carries_the_contract_sections(readme, row):
    text = (PACKAGE / readme / 'README.md').read_text(encoding='utf-8')
    assert f'## {row}\n' in text
    section = text.split(f'## {row}\n', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
