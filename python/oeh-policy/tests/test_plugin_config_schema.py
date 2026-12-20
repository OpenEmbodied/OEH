"""Host addition A2 on oeh_policy's real composition (docs/plugin-protocol.md R5.8, §12 A2): a row whose plugin declares a
`config_schema` has its config checked when the rows are chosen, inside validate_config's compose step, so a wrong config is
refused before any validator, any activation and any apply, with the row and the JSON pointer named (G5). A configuration
without plugin rows, and a row of a plugin without a schema, are checked exactly as before (G1). A frozen configuration
passes the same check again on reload (G3). A composition with the WallX class row, the built-in rows and a schema-bearing
plugin validates (G6) and disposes to nothing (G7). The validator's own rules and the jsonschema cross-check are in
python/oeh-plugins/tests/test_config_schema.py."""
import copy
import json
import sys
from types import ModuleType

import pytest

from oeh_plugins import Manifest
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.memory import clock, store
from oeh_policy.plugins import registry
from oeh_policy.plugins.bundles import SWITCHES
from test_review_mode import review_config
from test_review_rescue_cell import GUARD

TRUTH = {'id': 'truth.sim_probe', 'config': {'objects': ['cup'], 'scene': True}}
LOCATE = {'id': 'perception.locate', 'config': {'provider': 'perception', 'socket': '/tmp/oeh-locate-test.sock'}}
WALLX = {'id': 'backend.wallx', 'config': {'url': 'ws://127.0.0.1:9/wallx'}}
SCHEMA = {'type': 'object', 'properties': {'port': {'type': 'integer', 'minimum': 1, 'maximum': 65535},
                                           'mode': {'enum': ['observe', 'act']}},
          'required': ['port'], 'additionalProperties': False}
NOTHING = {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def rescue_cfg(config, tmp_path):
    # the rescue-skills block the locate row lowers into (perception locate, observed through the rescue cell)
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True, guard=GUARD,
                         rescue_skills={'enabled': True, 'primitives': ['locate']})


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.delitem(registry.DISCOVERED, 'backend.wallx', raising=False)
    registry.external_backends.cache_clear()
    yield
    registry.external_backends.cache_clear()


@pytest.fixture
def probe(monkeypatch):
    """A method plugin with a config_schema: it injects the backend, provides a service, and records when its validator
    and its apply run, so a test can show a refusal came before both."""
    module = ModuleType('oeh_test_schema_probe')
    calls = []
    module.enabled = lambda cfg: 'decision.probe' in ((cfg.get('plugins') or {}).get('composed') or ())
    module.validate_config = lambda cfg: calls.append('validate')
    module.apply = lambda ctx, cfg: (calls.append('apply'), ctx.provide('decision.probe', 'probe'))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest('decision.probe', module.__name__, package='', inject=('policy.backend',), provide=('decision.probe',),
                   validate='validate_config', phase='backend', apply='apply', config_schema=SCHEMA)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    return calls


def rows(review_cfg, *items):
    return {**copy.deepcopy(review_cfg), 'plugins': {'rows': list(items)}}


# G5: refused before start, the row and the JSON pointer named

@pytest.mark.parametrize('row_config, message', [
    ({'port': '8080'}, 'plugin decision.probe: config/port: expected integer, got string'),
    ({}, "plugin decision.probe: config: missing required key 'port'"),
    ({'port': 8080, 'socket': '/tmp/x'}, "plugin decision.probe: config/socket: unknown key (the schema allows ['mode', 'port'])"),
    ({'port': 70000}, 'plugin decision.probe: config/port: 70000 is greater than the maximum 65535'),
    ({'port': 8080, 'mode': 'drive'}, 'plugin decision.probe: config/mode: "drive" is not one of ["observe", "act"]'),
])
def test_a_row_config_outside_its_schema_is_refused_before_any_validator_or_apply(review_cfg, clean_registry, probe, row_config,
                                                                                    message):
    with pytest.raises(ValueError) as refused:
        validate_config(rows(review_cfg, WALLX, {'id': 'decision.probe', 'config': row_config}))
    assert str(refused.value) == message
    assert probe == [] and plugins.HOST.activations() == ()  # no validator ran, nothing was applied


def test_a_disabled_row_config_is_checked_too(review_cfg, clean_registry, probe):
    with pytest.raises(ValueError, match='plugin decision.probe: config/port: expected integer'):
        validate_config(rows(review_cfg, {'id': 'decision.probe', 'disabled': True, 'config': {'port': 'x'}}))


def test_the_last_row_of_an_id_is_the_one_checked(review_cfg, clean_registry, probe):
    cfg = validate_config(rows(review_cfg, WALLX, {'id': 'decision.probe', 'config': {'port': 'x'}},
                               {'id': 'decision.probe', 'config': {'port': 1}}))
    assert cfg['plugins']['composed'] == ['backend.wallx', 'decision.probe']
    with pytest.raises(ValueError, match='plugin decision.probe: config/port: expected integer'):
        validate_config(rows(review_cfg, WALLX, {'id': 'decision.probe', 'config': {'port': 1}},
                             {'id': 'decision.probe', 'config': {'port': 'x'}}))


@pytest.mark.parametrize('schema, message', [
    ({'type': 'object', 'oneOf': [{'required': ['port']}]}, "decision.probe: config_schema: unsupported keyword 'oneOf'"),
    ({'properties': {'port': {'type': 'integer', 'default': 8080}}},
     'decision.probe: config_schema/properties/port: default is not allowed'),
    (True, 'decision.probe: config_schema: a schema is a JSON object, not boolean'),
    ({'properties': {'port': False}}, 'decision.probe: config_schema/properties/port: a schema is a JSON object, not boolean'),
])
def test_a_bad_schema_is_refused_when_the_manifest_is_built_so_no_registry_holds_it(review_cfg, clean_registry, schema, message):
    before = registry.plugins()
    with pytest.raises(ValueError) as refused:
        Manifest('decision.probe', 'oeh_test_schema_probe', package='', config_schema=schema)
    assert str(refused.value).startswith(message)
    assert registry.plugins() == before


# G1: no schema, no new check

def test_without_plugin_rows_or_without_a_schema_nothing_new_is_checked(config, tmp_path, clean_registry, monkeypatch):
    plain = validate_config(copy.deepcopy(config))
    rescue_cfg = review_config(copy.deepcopy(config), tmp_path, 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True,
                               guard=GUARD, rescue_skills={'enabled': True, 'primitives': ['locate']})
    composed = validate_config(rows(rescue_cfg, TRUTH, WALLX, LOCATE, {'id': 'memory.clock'}))

    def never(self, config):
        raise AssertionError(f'{self.id}: checked')
    monkeypatch.setattr(Manifest, 'check_config', never)
    # no plugins key: compose returns before choosing rows; rows of plugins without a schema, or without a config, reach no check
    assert digest(validate_config(copy.deepcopy(config))) == digest(plain)
    monkeypatch.setattr(Manifest, 'check_config', lambda self, config: never(self, config) if self.config_schema else None)
    assert digest(validate_config(rows(rescue_cfg, TRUTH, WALLX, LOCATE, {'id': 'memory.clock'}))) == digest(composed)
    # a plugin without a schema is refused by its own validator, with the message it had before A2
    with pytest.raises(ValueError, match=r"review.sim_truth takes exactly \['objects'\]"):
        validate_config(rows(rescue_cfg, {'id': 'truth.sim_probe', 'config': {'labels': ['cup']}}))


def test_only_rows_that_lower_to_nothing_declare_a_schema_and_no_row_that_lowers_to_a_flat_key_does():
    """The flat-key spelling of a plugin (SWITCHES, the backend block) gets no schema check yet (R5.8 asks for one): no
    plugin that lowers to a flat key declares a schema, and this test fails the day one does without that check."""
    declared = {plugin.id: plugin.config_schema for plugin in registry.plugins() if plugin.config_schema is not None}
    assert declared == {'memory.clock': registry.NO_CONFIG, 'memory.store': registry.NO_CONFIG,
                        'decision.transport.codex_app_server': registry.NO_CONFIG,  # E1: a transport row lowers to no flat key
                        'decision.transport.openai_responses': registry.NO_CONFIG,  # E2: same
                        'perception.locate.ttt': registry.NO_CONFIG,  # D2: the per-task locate rows lower to no flat key
                        'perception.locate.pour': registry.NO_CONFIG,  # D3: same
                        'decision.transport.anthropic_messages': registry.NO_CONFIG,  # E3: a transport row, as E1
                        'perception.locate.garment': registry.NO_CONFIG,  # D4: a per-task locate row, as D2
                        'decision.transport.claude_code': registry.NO_CONFIG,  # E4: a transport row, as E1
                        'decision.transport.dsh': registry.NO_CONFIG,  # DSH migration line: a transport row, as E1
                        'perception.locate.block': registry.NO_CONFIG,  # D5: same
                        'decision.transport.openai_chat': registry.NO_CONFIG,  # E5: a transport row, as E1
                        'perception.locate.store': registry.NO_CONFIG,  # D6: a per-task locate row, as D2
                        'context.budget.input': registry.NO_CONFIG,  # F3: a budget row lowers to no flat key, as E1
                        'perception.locate.fasten': registry.NO_CONFIG,  # D7: a per-task locate row, as D2
                        'context.budget.llm': registry.NO_CONFIG,  # F4: a budget row, as F3
                        'perception.locate.digit': registry.NO_CONFIG,  # D8: same
                        'context.estimate.o200k': registry.NO_CONFIG,  # F5: an estimate row lowers to no flat key, as F3
                        'perception.locate.arrange': registry.NO_CONFIG,  # D10: a per-task locate row, as D2
                        'perception.locate.hang': registry.NO_CONFIG,  # D9: same
                        'decision.prompt.llm_contract': registry.NO_CONFIG,  # E6: a prompt-section row lowers to no flat key
                        'decision.prompt.general': registry.NO_CONFIG,  # general profile: same
                        'perception.stmem': registry.NO_CONFIG,  # F7: the stmem evidence row lowers to no flat key, as F3
                        'memory.spatial': registry.NO_CONFIG,  # F7: same
                        'tool.schema.review': registry.NO_CONFIG,  # E7: a tool-step row lowers to no flat key
                        'tool.schema.decision_refs': registry.NO_CONFIG,  # E7: same
                        'tool.schema.review_judgement': registry.NO_CONFIG,  # E7: same
                        'tool.schema.review_rescue_cell': registry.NO_CONFIG,  # E7: same
                        'tool.schema.general_neutral': registry.NO_CONFIG,  # general profile: same
                        'context.views.scene_metadata': registry.NO_CONFIG,  # F8: a view row lowers to no flat key, as E6
                        'perception.public_geometry_query': registry.NO_CONFIG,  # D11: the geometry query row, as F7
                        'context.views.spatial_memory': registry.NO_CONFIG,  # F9: the second view row, as F8
                        'context.views.scene_images': registry.NO_CONFIG,  # F10: the third view row, as F8
                        'context.views.semantic_memory': registry.NO_CONFIG}  # F11: the fourth view row, as F8
    lowering = set(SWITCHES) | {plugin.id for plugin in registry.plugins() if plugin.id.startswith('backend.')}
    assert not lowering & set(declared)


@pytest.mark.parametrize('value', [None, {}, {'tick': 1}, {'dir': 'x'}, [], (), 0, 1, False, True, '', 'x', [{}]])
def test_the_memory_schema_accepts_exactly_what_the_memory_validators_accept(value):
    """The schema changes nothing: for every value, the row's schema and the row's own validator give the same verdict."""
    for module, row_id in ((clock, 'memory.clock'), (store, 'memory.store')):
        cfg = {'plugins': {'rows': [{'id': row_id, 'config': value}]}}
        try:
            module.validate_config(cfg)
            validator_accepts = True
        except ValueError:
            validator_accepts = False
        try:
            plugins.HOST.manifest(row_id).check_config(value)
            schema_accepts = True
        except ValueError:
            schema_accepts = False
        assert schema_accepts == validator_accepts, (row_id, value)


def test_every_builtin_schema_is_a_2020_12_schema():
    jsonschema = pytest.importorskip('jsonschema')
    for plugin in registry.plugins():
        if plugin.config_schema is not None:
            jsonschema.Draft202012Validator.check_schema(plugin.config_schema)


# G3: freeze, then reload

def test_a_frozen_configuration_passes_the_same_check_on_reload(review_cfg, clean_registry, probe):
    frozen = json.dumps(validate_config(rows(review_cfg, WALLX, {'id': 'decision.probe', 'config': {'port': 8080}},
                                             {'id': 'memory.store', 'config': {}})), sort_keys=True)
    again = validate_config(json.loads(frozen))
    assert json.dumps(again, sort_keys=True) == frozen and digest(again) == digest(json.loads(frozen))
    edited = json.loads(frozen)
    edited['plugins']['rows'][1]['config'] = {'port': 0}
    with pytest.raises(ValueError, match='plugin decision.probe: config/port: 0 is less than the minimum 1'):
        validate_config(edited)


# G6 + G7: a real composition with the WallX class row and schema-bearing rows validates, activates and disposes to nothing

def test_a_wallx_composition_with_schema_rows_validates_activates_and_disposes_to_nothing(rescue_cfg, clean_registry, probe):
    import oeh_backend_wallx
    before = [plugin.id for plugin in registry.plugins()]
    cfg = validate_config(rows(rescue_cfg, TRUTH, WALLX, LOCATE, {'id': 'memory.clock', 'config': {}},
                               {'id': 'memory.store', 'config': None}, {'id': 'decision.probe', 'config': {'port': 8080, 'mode': 'act'}}))
    assert cfg['plugins']['composed'] == ['backend.wallx', 'decision.probe', 'memory.clock', 'memory.store', 'perception.locate',
                                          'truth.sim_probe']
    assert cfg['backend']['plugin'] == 'wallx'  # the class row lowered to the backend block
    assert probe == ['validate']  # its validator ran after its row passed the schema
    frozen = json.dumps(cfg, sort_keys=True)

    activation = plugins.activate(cfg)
    assert probe == ['validate', 'apply']
    assert activation.service('policy.backend').load('backend.wallx') is oeh_backend_wallx.WallXBackend
    assert activation.service('decision.probe') == 'probe'
    assert activation.service('memory.clock') is clock and activation.service('memory.store') is store
    activation.dispose()
    assert activation.registrations() == NOTHING and plugins.HOST.activations() == ()
    assert [plugin.id for plugin in registry.plugins()] == before
    assert json.dumps(cfg, sort_keys=True) == frozen
    assert digest(validate_config(json.loads(frozen))) == digest(json.loads(frozen))
