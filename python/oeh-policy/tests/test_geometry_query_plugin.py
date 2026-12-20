"""Plugin `perception.public_geometry_query` (L3, D11): the Service Definition `scene.geometry_query`
(oeh_policy.perception.geometry_query_definition) for planner's cached public geometry query, whose Provider is the unchanged
oeh_policy.perception.public_geometry_query. Its three Consumers in context (L6), the tool (action_contract), the prompt
(context_controller) and the call (action_executor), import the definition and take the Provider through the host; before D11
they imported the module, the three R1.4 findings "L6 imports an L3 module that is not a Service Definition" of the module
graph (A6). Gates G1 (local), G3, G4, G5, G6 (in-tree part), G7, G8 of docs/plugin-gates.md.

The pinned digests were computed on the trunk f623c56aa, where the Consumers imported the Provider module directly."""
import asyncio
import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import oeh_policy
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.perception import geometry_query_definition as geometry
from oeh_policy.perception import public_geometry_query as provider
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_plugin_graph import gen
from test_transport_registry import _imports

ROW_ID = 'perception.public_geometry_query'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
PROVIDER = 'oeh_policy.perception.public_geometry_query'
DEFINITION = 'oeh_policy.perception.geometry_query_definition'
CONSUMERS = {'context/action_contract.py': '_runtime_tool', 'context/action_executor.py': 'dispatch',
             'context/context_controller.py': '_initial_prompt'}

# geometry.canonical_sha({'prompt': runtime_prompt, 'tool': runtime_tool}) of make_runtime stubs with review.query_geometry true,
# on the trunk f623c56aa (key: [mode, bounded, budget, task tree]); the geometry-off renders are
# test_public_geometry_query.GOLDEN_PROMPT_SHA
GOLDEN_ON_SHA = {
    "[\"planner\", false, false, false]": "52580117b309d97ee890ebdba12288477af54cbfb4715bffc5f32449a6b2cbb5",
    "[\"planner\", false, false, true]": "01e1dc9c98e416fd7d0c82636f8535c15ae6ddebab2b4f0cc0c5e62c4f8b4747",
    "[\"planner\", false, true, false]": "52580117b309d97ee890ebdba12288477af54cbfb4715bffc5f32449a6b2cbb5",
    "[\"planner\", false, true, true]": "01e1dc9c98e416fd7d0c82636f8535c15ae6ddebab2b4f0cc0c5e62c4f8b4747",
    "[\"planner\", true, false, false]": "52580117b309d97ee890ebdba12288477af54cbfb4715bffc5f32449a6b2cbb5",
    "[\"planner\", true, false, true]": "01e1dc9c98e416fd7d0c82636f8535c15ae6ddebab2b4f0cc0c5e62c4f8b4747",
    "[\"planner\", true, true, false]": "52580117b309d97ee890ebdba12288477af54cbfb4715bffc5f32449a6b2cbb5",
    "[\"planner\", true, true, true]": "01e1dc9c98e416fd7d0c82636f8535c15ae6ddebab2b4f0cc0c5e62c4f8b4747",
    "[\"review-stmem\", false, false, false]": "98c522c1733890bb9da37a4189d4b2ae78b9b6cbc64d3b9692d6a36653a852d4",
    "[\"review-stmem\", false, false, true]": "56a85587499a122c4f090a1f78aa47cd366300858db9d5607e1e76903f7487c2",
    "[\"review-stmem\", false, true, false]": "98c522c1733890bb9da37a4189d4b2ae78b9b6cbc64d3b9692d6a36653a852d4",
    "[\"review-stmem\", false, true, true]": "56a85587499a122c4f090a1f78aa47cd366300858db9d5607e1e76903f7487c2",
    "[\"review-stmem\", true, false, false]": "2f9e822b455bd5ae96c72f446b77e04cda06a048adf2f5695d491bf2ffbc4060",
    "[\"review-stmem\", true, false, true]": "ff450cb90a94407c64fe763279e129e43560818680c49bdf063030c619c43e8c",
    "[\"review-stmem\", true, true, false]": "98c522c1733890bb9da37a4189d4b2ae78b9b6cbc64d3b9692d6a36653a852d4",
    "[\"review-stmem\", true, true, true]": "56a85587499a122c4f090a1f78aa47cd366300858db9d5607e1e76903f7487c2",
}


@pytest.fixture
def planner_cfg(config, tmp_path):
    """A planner configuration (the planner template's review and stmem blocks on the fast fixture)."""
    template = json.loads((Path(__file__).parents[1] / 'examples/openwam-planner.template.json').read_text())
    calibration = tmp_path / 'calibration.json'
    calibration.write_text(json.dumps({'cam_head': {'K': [[100, 0, 8], [0, 100, 6], [0, 0, 1]],
        'world_from_camera': np.eye(4).tolist(), 'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}}))
    kernel = tmp_path / 'kernel'
    kernel.write_text('fixture')
    cfg = copy.deepcopy(config)
    cfg.update(mode='planner', review=copy.deepcopy(template['review']), stmem=copy.deepcopy(template['stmem']),
               kernel=str(kernel))
    if 'semmem' in template:
        cfg['semmem'] = copy.deepcopy(template['semmem'])
    cfg['stmem']['calibration_file'] = str(calibration)
    return cfg


def _on(cfg, value=True):
    cfg = copy.deepcopy(cfg)
    cfg['review']['query_geometry'] = value
    return cfg


def _with_rows(cfg, *rows):
    return {**copy.deepcopy(cfg), 'plugins': {'rows': list(rows)}}


# --- the row, the definition and the Provider

def test_the_row_is_appended_once_after_the_view_row_and_provides_the_service():
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index('context.views.scene_metadata') < ids.index(ROW_ID)
    row = plugins.HOST.manifest(ROW_ID)
    assert (row.module, row.kind, row.provide, row.inject, row.enabled, row.validate, row.phase, row.on) == (
        'perception.public_geometry_query', 'perception', ('scene.geometry_query',), (), 'enabled', 'validate_row', 'backend',
        {})
    assert row.config_schema == registry.NO_CONFIG
    assert [p.id for p in plugins.providers(geometry.SERVICE)] == [ROW_ID] == [p.id for p in geometry.registered(plugins.HOST)]
    assert geometry.SERVICE == 'scene.geometry_query' and geometry.ROW == ROW_ID
    assert geometry.default(plugins.HOST) is provider


@pytest.mark.parametrize('cfg,on', [
    ({}, False), (None, False), ([], False), ('x', False), ({'review': None}, False), ({'review': []}, False),
    ({'review': {}}, False), ({'review': {'query_geometry': False}}, False), ({'review': {'query_geometry': 1}}, False),
    ({'review': {'query_geometry': 'yes'}}, False), ({'mode': 'fast'}, False), ({'review': {'query_geometry': True}}, True),
    ({'mode': 'planner', 'review': {'query_geometry': True}}, True)])
def test_the_row_is_active_exactly_when_the_query_is_offered(cfg, on):
    assert provider.enabled(cfg) is on
    if isinstance(cfg, dict):  # the host asks every row's switch, and some rows read a mapping
        assert plugins.active(cfg, ROW_ID) is on
    assert (geometry.offered(plugins.HOST, cfg) is provider) is on and (geometry.offered(plugins.HOST, cfg) is None) is not on


@pytest.mark.parametrize('cfg', [{}, {'mode': 'planner'}, {'review': {}}, {'review': {'query_geometry': True}},
                                 {'review': {'query_geometry': False}}, {'review': {'query_geometry': 1}},
                                 {'review': {'query_geometry': None}}, {'review': {'teacher': {}}, 'stmem': {}}])
def test_the_switch_is_the_predicate_the_consumers_always_read(cfg):
    """Wherever the old predicate answered (a mapping with a mapping or no review block), the switch answers the same."""
    assert provider.enabled(cfg) is (cfg.get('review', {}).get('query_geometry', False) is True)


def test_the_definition_imports_nothing_of_the_package():
    assert not {n for n in _imports(PACKAGE / 'perception/geometry_query_definition.py', DEFINITION) if n.startswith('oeh_policy')}


# G1: no row, no change
def test_without_rows_the_configuration_is_untouched(config, planner_cfg):
    for cfg in (config, planner_cfg, _on(planner_cfg), _on(planner_cfg, False)):
        before = json.dumps(cfg, sort_keys=True)
        checked = validate_config(copy.deepcopy(cfg))
        assert json.dumps(cfg, sort_keys=True) == before and 'plugins' not in checked
        on = cfg.get('review', {}).get('query_geometry') is True
        assert plugins.active(checked, ROW_ID) is on
        assert plugins.service(checked, geometry.SERVICE) is (provider if on else None)


def test_the_row_adds_only_its_record(planner_cfg):
    plain = validate_config(_on(planner_cfg))
    rowed = validate_config(_with_rows(_on(planner_cfg), ROW))
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.identity(rowed) != plugins.identity(validate_config(_with_rows(_on(planner_cfg)))) and digest(rowed) != digest(plain)


# G3
def test_a_frozen_composition_with_the_row_validates_again_unchanged(planner_cfg):
    frozen = validate_config(_with_rows(_on(planner_cfg), ROW))
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert plugins.service(again, geometry.SERVICE) is provider
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4: context reaches the Provider through the definition only

def test_the_consumers_import_the_definition_and_not_the_provider():
    for rel in CONSUMERS:
        found = _imports(PACKAGE / rel, 'oeh_policy.' + rel[:-3].replace('/', '.'))
        assert DEFINITION in found, rel
        assert not {name for name in found if name == PROVIDER or name.startswith(PROVIDER + '.')}, rel


def test_importers_of_the_provider_module_are_the_listed_ones():
    """Nothing in the package imports the Provider module but the package root's configuration validator and stmem wiring
    (no layer; lane G) and the Provider's own definition import."""
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        found = _imports(path, name)
        if name != PROVIDER and {n for n in found if n == PROVIDER or n.startswith(PROVIDER + '.')}:
            importers.append(rel)
    assert importers == ['contracts.py', 'stmem_runtime.py']


def test_no_r14_finding_reaches_the_provider_and_the_consumers_import_only_the_definition_downward():
    hosts = gen.bindings(gen.ROOT)
    defs = gen.definitions(gen.ROOT, gen.scanned_packages(hosts))
    found = gen.layer_imports(gen.ROOT, hosts, defs)
    assert not [item for item in found if item['to'] in (PROVIDER, DEFINITION)]
    consumers = {'oeh_policy.' + rel[:-3].replace('/', '.') for rel in CONSUMERS}
    assert not [item for item in found if item['from'] in consumers and 'perception' in item['to']]
    assert {entry['module']: entry['service'] for entry in defs}[DEFINITION] == geometry.SERVICE


# --- G5

def test_an_unknown_row_is_refused_before_start(planner_cfg):
    with pytest.raises(ValueError, match='unknown plugin perception.public_geometry_querys'):
        validate_config(_with_rows(_on(planner_cfg), {'id': ROW_ID + 's'}))


@pytest.mark.parametrize('value', [{'x': 1}, [], 'x', 1])
def test_a_row_with_a_config_is_refused_not_ignored(planner_cfg, value):
    with pytest.raises(ValueError, match=rf'plugin {ROW_ID}: config'):
        validate_config(_with_rows(_on(planner_cfg), {'id': ROW_ID, 'config': value}))


def test_a_row_composed_while_the_query_is_not_offered_is_refused(config, planner_cfg):
    for cfg in (config, planner_cfg, _on(planner_cfg, False)):
        with pytest.raises(ValueError, match=rf'plugin {ROW_ID} records the geometry query, but review.query_geometry is not true'):
            validate_config(_with_rows(cfg, ROW))
        off = validate_config(_with_rows(cfg, {'id': ROW_ID, 'disabled': True}))
        assert off['plugins']['composed'] == [] and not plugins.active(off, ROW_ID)


def test_a_disabled_row_while_the_query_is_offered_is_refused(planner_cfg):
    with pytest.raises(ValueError, match=rf'plugin {ROW_ID} provides scene.geometry_query, which review.query_geometry offers'):
        validate_config(_with_rows(_on(planner_cfg), {'id': ROW_ID, 'disabled': True}))


def test_the_first_error_of_a_configuration_wrong_in_several_ways_is_what_it_was(planner_cfg):
    """The flat key's check keeps its place among the review validators (the row's validator only reads rows)."""
    for change, message in ((dict(max_chunk_steps=0), 'positive integer max_chunk_steps required'),
                            (dict(wall_seconds=-1), 'finite positive wall_seconds required')):
        with pytest.raises(ValueError, match=message):
            validate_config({**_on(planner_cfg, 'x'), **change})
    with pytest.raises(ValueError, match='review.query_geometry must be boolean'):
        validate_config(_on(planner_cfg, 1))
    with pytest.raises(ValueError, match='query_geometry requires RoboDojo planner with STMem'):
        validate_config({**_on(planner_cfg), 'mode': 'review-stmem'})


def test_a_registry_without_the_row_is_refused_while_the_query_is_offered(planner_cfg, monkeypatch):
    monkeypatch.setattr(registry, 'BUILTIN', tuple(m for m in registry.BUILTIN if m.id != ROW_ID))
    with pytest.raises(ValueError, match='review.query_geometry is true: no scene.geometry_query provider '
                                         'perception.public_geometry_query'):
        validate_config(_on(planner_cfg))
    validate_config(copy.deepcopy(planner_cfg))  # off: nothing asks for it
    with pytest.raises(LookupError):
        geometry.default(plugins.HOST)


@pytest.mark.parametrize('name', ['query_schema', 'query_geometry'])
def test_a_provider_off_its_contract_is_refused_before_start(planner_cfg, monkeypatch, name):
    monkeypatch.delattr(provider, name)
    with pytest.raises(ValueError, match=rf"does not provide scene.geometry_query: missing \['{name}'\]"):
        validate_config(_on(planner_cfg))
    monkeypatch.undo()
    monkeypatch.delattr(provider, 'validate_row')  # the row's validator: the host reaches for it first, on every configuration
    with pytest.raises(AttributeError, match='validate_row'):
        validate_config(copy.deepcopy(planner_cfg))


def test_a_provider_mixing_the_class_form_is_refused(planner_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'GEOMETRY_QUERY', type('GEOMETRY_QUERY', (), {}), raising=False)
    with pytest.raises(ValueError, match='exports both'):
        validate_config(_on(planner_cfg))


def test_a_second_active_provider_is_refused(planner_cfg, monkeypatch):
    second = Manifest(ROW_ID + '.copy', 'perception.public_geometry_query', kind='perception',
                      provide=('scene.geometry_query',), enabled='enabled', validate=None)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (second,))
    with pytest.raises(ValueError, match=r'service scene.geometry_query has 2 active providers'):
        validate_config(_on(planner_cfg))
    validate_config(copy.deepcopy(planner_cfg))  # off: neither row is active


# --- G6 (in-tree part; the cross-tree byte comparison runs outside the test suite)

def _render(tmp_path, mode, bounded, budget, tree):
    from test_task_tree_runtime import make_runtime
    from oeh_policy.teacher import runtime_prompt, runtime_tool
    runtime = make_runtime(tmp_path, bounded=bounded, budget=budget)
    runtime.cfg['mode'] = mode
    if not tree:
        runtime.cfg.pop('semmem')
    runtime.cfg['review']['query_geometry'] = True
    return runtime, {'prompt': runtime_prompt(runtime), 'tool': runtime_tool(runtime)}


@pytest.mark.parametrize('mode,bounded,budget,tree', [
    (mode, bounded, budget, tree) for mode in ('planner', 'review-stmem')
    for bounded in (False, True) for budget in (False, True) for tree in (False, True)])
def test_the_offered_prompt_and_tool_are_the_trunks_byte_for_byte(tmp_path, mode, bounded, budget, tree):
    runtime, actual = _render(tmp_path, mode, bounded, budget, tree)
    assert provider.canonical_sha(actual) == GOLDEN_ON_SHA[json.dumps([mode, bounded, budget, tree])]
    assert actual['tool']['parameters']['properties']['action']['anyOf'][-1] == provider.query_schema()
    assert ('query_geometry' in actual['prompt']) is (mode == 'planner')


def _probe(monkeypatch, **overrides):
    """A second Provider module in the row's place: the Provider's own functions unless overridden."""
    probe = ModuleType('oeh_policy.perception._geometry_probe')
    for name in geometry.LIFECYCLE + geometry.PROVIDER_API:
        setattr(probe, name, getattr(provider, name))
    for name, value in overrides.items():
        setattr(probe, name, value)
    monkeypatch.setitem(sys.modules, probe.__name__, probe)
    row = Manifest(ROW_ID, 'perception._geometry_probe', kind='perception', provide=('scene.geometry_query',),
                   enabled='enabled', validate='validate_row', phase='backend', config_schema=registry.NO_CONFIG)
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row if m.id == ROW_ID else m for m in registry.BUILTIN))
    return probe


def test_the_tool_and_the_prompt_show_what_the_host_answers(tmp_path, monkeypatch):
    """Deliberate regressions: a Provider in the row's place changes the tool and the prompt, so a Consumer that imported the
    module again (the old direct import) turns this red."""
    marked = {**provider.query_schema(), 'description': 'probe'}
    _probe(monkeypatch, query_schema=lambda: copy.deepcopy(marked))
    _, actual = _render(tmp_path / 'schema', 'planner', False, False, True)
    assert actual['tool']['parameters']['properties']['action']['anyOf'][-1] == marked
    _probe(monkeypatch, enabled=lambda cfg: False)
    _, actual = _render(tmp_path / 'off', 'planner', False, False, True)
    assert 'query_geometry' not in actual['prompt'] and 'query_geometry' not in json.dumps(actual['tool'])


@pytest.mark.asyncio
async def test_the_executor_calls_the_query_the_host_answers(tmp_path, monkeypatch):
    """The action executor dispatches a query_geometry action to the Provider in the row's place, and puts its reply where
    the reply always went."""
    from test_stage_reset_policy import setup, ready
    from test_task_tree import update, prepare
    from test_task_tree_runtime import envelope
    from test_public_geometry_query import request
    from oeh_policy.teacher import TeacherBrain
    calls = []

    async def query(runtime, value, packet, binding):
        calls.append((value['query_id'], binding))
        return {'protocol': provider.PROTOCOL, 'query_id': value['query_id'], 'status': 'probe'}
    _probe(monkeypatch, query_geometry=query)
    runtime, packet, client, _ = setup(tmp_path)
    runtime.cfg['mode'] = 'planner'
    runtime.cfg['review']['query_geometry'] = True
    runtime.gate = SimpleNamespace(step=0, pending=None)
    runtime.planner_observation_sequence, runtime.planner_packet_stamp, runtime.observed_step = 1, (0, 1), 0
    runtime.planner_observation_ready = asyncio.Event()
    runtime.planner_observation_ready.set()
    runtime.planner_observation_error = False
    runtime.review.observation_id = packet['observation_id']
    runtime.review.candidate = []
    packet['native_step'] = 0
    packet['scene_frame'] = {'frame_id': 'frame-1', 'sim_time': packet['sim_time_s'], 'images': []}
    update(runtime.task_tree, prepare())
    value = envelope(execute=False, binding={'node_id': 'current', 'revision': runtime.task_tree.revision})
    value.update(action=request(packet), after_action=[])
    brain = TeacherBrain(runtime, client=client)
    controller, cid = await ready(brain, packet)
    result = await controller.dispatch_actions(brain, value, packet, cid, {'count': 0}, 4)
    assert result['continue_turn'] and calls == [('g1', {'node_id': runtime.task_tree.current_id,
                                                          'revision': runtime.task_tree.revision})]
    assert brain.memory_replies[-1] == ({'geometry_query_response': {'protocol': provider.PROTOCOL, 'query_id': 'g1',
                                                                      'status': 'probe'}}, [])


def test_the_host_serves_the_providers_own_functions():
    served = geometry.default(plugins.HOST)
    assert served.query_schema is provider.query_schema and served.query_geometry is provider.query_geometry
    assert geometry.check_provider(provider) is provider


# --- G7

def test_disposing_an_activation_leaves_no_registration(planner_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config(_with_rows(_on(planner_cfg), ROW))
    activation = plugins.activate(cfg)
    assert activation.service(geometry.SERVICE) is provider
    held = activation.registrations()
    assert ROW_ID in held['plugins'] and held['services'][geometry.SERVICE] == [ROW_ID]
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(geometry.SERVICE)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID + '\n', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
