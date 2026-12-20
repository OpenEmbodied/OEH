"""Host addition A5 on oeh_policy (docs/plugin-protocol.md R1.8, §15 item 13): a class-form backend row reads its
capabilities from its manifest, and every class row's manifest document validates against the shared schema
oeh.plugin_manifest.v1.

A class row (backends.classes) has a switch of its own, `enabled_<name>`, and the validator `validate_config`, both
identifiers as the schema asks; before A5 they were `enabled:backend.<name>` and `validate:backend.<name>`. Its capabilities
are its manifest's `capabilities`: the full locked key set of oeh_policy.backends.CAPABILITY_KEYS with fixed values, checked
when the row is built, or none. The rows the registry builds from an entry point or a discovered package (WallX) declare
none, so the model endpoint and the gateway behave exactly as before (capabilities None, OEH_ACK_HEAD_FRAME). A module row
that declares them in its manifest as well as by capabilities(cfg) is refused before start (G5).
"""
import copy
import dataclasses
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_plugins import Manifest
from oeh_plugins.snapshot import dumps
from oeh_policy import backends, plugins
from oeh_policy.backends import CAPABILITY_KEYS, classes
from oeh_policy.contracts import digest, validate_config
from oeh_policy.deploy import backend_head_frame
from oeh_policy.plugins import registry
from test_backend_plugins import StubClassBackend, stub_backend, stub_class_package

SCHEMA_PATH = Path(__file__).resolve().parents[3] / 'crates' / 'oeh-proto' / 'schemas' / 'plugin-manifest.v1.schema.json'
WALLX_ROOT = Path(__file__).resolve().parents[2] / 'oeh-backend-wallx'
DECLARED = {'chunk_steps': 8, 'gripper_command_continuous': True, 'keyframe_memory_client_side': False,
            'per_step_head_frame': True}
NOTHING = {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}


@pytest.fixture(scope='module')
def validator():
    jsonschema = pytest.importorskip('jsonschema')
    schema = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    return jsonschema.Draft202012Validator(schema)


@pytest.fixture
def clean_registry(monkeypatch):
    for row_id in ('backend.wallx', 'backend.stubclass', 'backend.otherclass'):
        monkeypatch.delitem(registry.DISCOVERED, row_id, raising=False)
    registry.external_backends.cache_clear()
    yield
    registry.external_backends.cache_clear()


@pytest.fixture
def wallx(monkeypatch):
    """The real oeh_backend_wallx package, importable as on the node (PYTHONPATH) and in CI."""
    if importlib.util.find_spec('oeh_backend_wallx') is None:
        monkeypatch.syspath_prepend(str(WALLX_ROOT))
    return {'plugin': 'wallx', 'url': 'ws://127.0.0.1:9/wallx'}


def declaring_class_row(monkeypatch, name='stubclass', capabilities=DECLARED):
    """A class backend whose row is written in the registry with fixed capabilities; load_backend still resolves its class
    (here the package's BACKEND)."""
    stub_class_package(monkeypatch, name)
    row = registry.class_row(name, capabilities=capabilities)
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    return row


def errors(validator, document):
    return [(list(error.path), error.message) for error in validator.iter_errors(document)]


# The documents: every built-in row and every class row, whichever way it was registered

def test_every_builtin_row_and_every_class_row_has_a_document_the_shared_schema_accepts(validator, config, monkeypatch,
                                                                                       clean_registry, wallx):
    for plugin in registry.BUILTIN:
        assert errors(validator, plugin.document()) == [], plugin.id
    # an entry point naming a class, and whatever this environment installed
    with monkeypatch.context() as patch:
        patch.setattr(registry, 'entry_points', lambda group: [SimpleNamespace(name='viaep', value='pkg.mod:Cls')])
        registry.external_backends.cache_clear()
        entry_rows = registry.external_backends()
    assert [row.id for row in entry_rows] == ['backend.viaep']
    registry.external_backends.cache_clear()
    entry_rows += registry.external_backends()
    # a package with BACKEND discovered on PYTHONPATH (a stub, and the real WallX package)
    stub_class_package(monkeypatch)
    validate_config({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}})
    validate_config({**config, 'backend': wallx})
    discovered = [registry.DISCOVERED['backend.stubclass'], registry.DISCOVERED['backend.wallx']]
    # a class row written with declared capabilities
    declared = registry.class_row('example', capabilities=DECLARED)
    for row in entry_rows + tuple(discovered) + (declared,):
        if row.module != 'backends.classes':
            continue
        document = row.document()
        assert errors(validator, document) == [], row.id
        assert document['enabled'] == classes.switch(row.id) and document['validate'] == 'validate_config'
    assert registry.DISCOVERED['backend.wallx'].document()['enabled'] == 'enabled_wallx'
    assert 'capabilities' not in registry.DISCOVERED['backend.wallx'].document()
    assert declared.document()['capabilities'] == DECLARED


def test_a_module_attr_class_row_misses_the_schema_on_its_id_alone(validator, config, monkeypatch, clean_registry):
    # Known limitation (README): load_backend's `module:attr` name is the row id as the configuration spells it, and the
    # schema's plugin id admits no ':' (nor upper case). Everything else of the document is valid.
    stub_class_package(monkeypatch)
    row_id = 'backend.oeh_backend_stubclass:StubClassBackend'
    monkeypatch.delitem(registry.DISCOVERED, row_id, raising=False)
    validate_config({**config, 'backend': {'plugin': row_id[len('backend.'):], 'url': 'ws://x'}})
    document = registry.DISCOVERED[row_id].document()
    assert [path for path, _ in errors(validator, document)] == [['id']]
    assert document['enabled'] == 'enabled__' + 'oeh_backend_stubclass:StubClassBackend'.encode().hex()


# The switch: an identifier per row, resolved back to its row

@pytest.mark.parametrize('row_id, attribute', [
    ('backend.wallx', 'enabled_wallx'),
    ('backend.x_1', 'enabled_x_1'),
    ('backend.WallX', 'enabled_WallX'),
    ('backend._private', 'enabled__' + b'_private'.hex()),
    ('backend.pkg.mod:Cls', 'enabled__' + b'pkg.mod:Cls'.hex()),
])
def test_a_class_rows_switch_is_an_identifier_that_names_its_row(row_id, attribute):
    assert classes.switch(row_id) == attribute and attribute.isidentifier()
    assert classes._row_of(attribute) == row_id
    assert getattr(classes, attribute)({'backend': {'plugin': row_id}}) is True
    assert getattr(classes, attribute)({'backend': {'plugin': 'backend.other'}}) is False


@pytest.mark.parametrize('attribute', ['enabled', 'enabled_', 'enabled__zz', 'enabled__ff', 'enabled_1x', 'validate_backend'])
def test_a_name_that_is_no_rows_switch_is_no_attribute(attribute):
    with pytest.raises(AttributeError):
        getattr(classes, attribute)


def test_two_class_rows_each_answer_for_their_own_row(config, monkeypatch, clean_registry):
    stub_class_package(monkeypatch)
    stub_class_package(monkeypatch, 'otherclass')
    for name in ('stubclass', 'otherclass'):
        cfg = validate_config({**config, 'backend': {'plugin': name, 'url': 'ws://x'}})  # check: one active provider (R3.2)
        assert plugins.active(cfg, f'backend.{name}')
        assert [row.id for row in registry.plugins() if row.module == 'backends.classes' and plugins.active(cfg, row.id)] \
            == [f'backend.{name}']
    assert registry.DISCOVERED['backend.stubclass'].enabled != registry.DISCOVERED['backend.otherclass'].enabled


# Capabilities from the manifest

def test_a_class_row_reads_its_capabilities_from_its_manifest(config, monkeypatch, clean_registry):
    row = declaring_class_row(monkeypatch)
    cfg = validate_config({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}})
    assert backends.select(cfg) is classes
    declared = backends.capabilities(cfg)
    assert declared == DECLARED == row.capabilities
    declared['chunk_steps'] = 1  # a copy: what a caller does with it never reaches the manifest
    assert backends.capabilities(cfg) == DECLARED
    assert 'backend.stubclass' not in registry.DISCOVERED  # the registry's row, not a discovered one


def test_a_class_row_without_a_declaration_is_what_it_was(config, monkeypatch, clean_registry, wallx):
    stub_class_package(monkeypatch)
    assert backends.capabilities(validate_config({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}})) is None
    assert backends.capabilities(validate_config({**config, 'backend': wallx})) is None
    assert backends.capabilities(config) == {'chunk_steps': config['max_chunk_steps'], 'gripper_command_continuous': False,
                                             'keyframe_memory_client_side': False, 'per_step_head_frame': False}


def test_the_model_endpoint_and_the_gateway_read_a_class_rows_declared_capabilities(config, tmp_path, monkeypatch,
                                                                                   clean_registry):
    from oeh_policy.model import Model
    base = registry.BUILTIN
    declaring_class_row(monkeypatch)
    StubClassBackend.instances.clear()
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}}))
    sidecar = tmp_path / 'events.jsonl'
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.setenv('ROBODOJO_RUN_ID', 'synthetic-backend')
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(sidecar))
    model = Model({'action_type': 'ee'})
    assert model.backend is StubClassBackend.instances[-1] and model.capabilities == DECLARED
    reported = json.loads((sidecar.parent / 'runtime-config-policy.json').read_text())
    assert reported['entry'] == 'model_backend_plugin'  # the class contract's report entry, unchanged
    environ = {'OEH_EVAL_INTERNAL_CONFIG': json.dumps({'policy_config': str(frozen)})}
    assert backend_head_frame(environ) is True
    monkeypatch.setattr(registry, 'BUILTIN', base + (registry.class_row('stubclass', capabilities={**DECLARED,
                                                                                         'per_step_head_frame': False}),))
    assert backend_head_frame(environ) is False


def test_the_wallx_class_row_declares_none_and_the_gateway_keeps_OEH_ACK_HEAD_FRAME(config, tmp_path, clean_registry, wallx):
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': wallx}))
    assert backend_head_frame({'OEH_EVAL_INTERNAL_CONFIG': json.dumps({'policy_config': str(frozen)})}) is False
    assert registry.DISCOVERED['backend.wallx'].capabilities is None


# G5: refused before start

@pytest.mark.parametrize('capabilities, message', [
    ({'chunk_steps': 8}, r"backend.partial declares \['chunk_steps'\], not"),
    ({**DECLARED, 'extra_key': 1}, 'backend.partial declares'),
    ({**DECLARED, 'chunk_steps': 8.0}, 'backend.partial: capability chunk_steps must be int'),
    ({**DECLARED, 'per_step_head_frame': 1}, 'backend.partial: capability per_step_head_frame must be bool'),
    ([('chunk_steps', 8)], r"backend.partial declares \[\('chunk_steps', 8\)\], not"),
])
def test_class_row_capabilities_outside_the_locked_set_are_refused_when_the_row_is_built(capabilities, message):
    with pytest.raises(ValueError, match=message):
        registry.class_row('partial', capabilities=capabilities)


def test_a_module_row_declaring_capabilities_in_its_manifest_too_is_refused_before_start(config, monkeypatch):
    stub_backend(monkeypatch)
    module_row = registry.BUILTIN[-1]
    assert module_row.id == 'backend.stub' and module_row.module == 'oeh_backend_stub'
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN[:-1] + (dataclasses.replace(module_row, capabilities=DECLARED),))
    value = {**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}}
    with pytest.raises(ValueError, match=r'backend.stub is a module row: .*may not declare them too \(R1.8\)'):
        validate_config(value)
    with pytest.raises(ValueError, match='may not declare them too'):
        backends.capabilities(value)


# explain reports a class row's capabilities (and their absence); G3 freeze and reload; G7 unload

def test_explain_reports_a_class_rows_capabilities_from_its_manifest(validator, config, monkeypatch, clean_registry, wallx):
    declaring_class_row(monkeypatch)
    snapshot = plugins.explain({**config, 'plugins': {'rows': [{'id': 'backend.stubclass', 'config': {'url': 'ws://x'}}]}})
    documents = {document['id']: document for document in snapshot['manifests']}
    assert documents['backend.stubclass']['capabilities'] == DECLARED
    assert (documents['backend.stubclass']['enabled'], documents['backend.stubclass']['validate']) == \
        ('enabled_stubclass', 'validate_config')
    assert snapshot['services']['policy.backend']['active'] == ['backend.stubclass']
    assert all(errors(validator, document) == [] for document in snapshot['manifests'])
    snapshot = plugins.explain({**config, 'backend': wallx})
    documents = {document['id']: document for document in snapshot['manifests']}
    assert 'capabilities' not in documents['backend.wallx'] and documents['backend.wallx']['enabled'] == 'enabled_wallx'
    assert all(errors(validator, document) == [] for document in snapshot['manifests'])


def test_a_frozen_class_row_configuration_reloads_unchanged(config, monkeypatch, clean_registry):
    declaring_class_row(monkeypatch)
    value = {**config, 'plugins': {'rows': [{'id': 'backend.stubclass', 'config': {'url': 'ws://x'}}]}}
    cfg = validate_config(copy.deepcopy(value))
    frozen = json.loads(json.dumps(cfg))
    assert validate_config(frozen) == cfg and digest(validate_config(frozen)) == digest(cfg)
    assert backends.capabilities(frozen) == DECLARED
    assert dumps(plugins.explain(frozen)) == dumps(plugins.explain(value))


def test_a_class_row_with_capabilities_activates_and_disposes_to_nothing(config, monkeypatch, clean_registry):
    declaring_class_row(monkeypatch)
    cfg = validate_config({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}})
    activation = plugins.activate(cfg)
    assert activation.service('policy.backend') is classes
    activation.dispose()
    assert activation.registrations() == NOTHING and plugins.HOST.activations() == ()
    assert backends.capabilities(cfg) == DECLARED  # the manifest is the registry's, not the activation's


def test_no_builtin_backend_row_declares_capabilities_today():
    # The manifests on this trunk: backend.openwam is the function form (capabilities(cfg)); no class row is written in
    # the registry, so no configuration's capabilities changed with A5.
    assert [row.id for row in registry.BUILTIN if row.capabilities is not None] == []
    assert [row.id for row in registry.BUILTIN if row.kind == 'backend'] == ['backend.openwam']
    assert set(CAPABILITY_KEYS) == set(DECLARED)


def test_a_manifest_may_carry_capabilities_only_in_the_shapes_the_schema_admits():
    with pytest.raises(ValueError, match='backend.bad: capability key'):
        Manifest('backend.bad', 'backends.classes', kind='backend', capabilities={'Chunk': 1})
