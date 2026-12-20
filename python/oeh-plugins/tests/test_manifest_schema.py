"""The Python Manifest against the shared schema crates/oeh-proto/schemas/plugin-manifest.v1.schema.json (docs/plugin-protocol.md
§3, appendix A): every field has its schema property, and the lifecycle hooks validate on the Python side only."""
import dataclasses
import json
from pathlib import Path

import pytest

from oeh_plugins import Manifest

jsonschema = pytest.importorskip('jsonschema')
SCHEMA = Path(__file__).resolve().parents[3] / 'crates' / 'oeh-proto' / 'schemas' / 'plugin-manifest.v1.schema.json'
RENAMED = {'on': 'events'}  # appendix A; Manifest.events is the host's event table, set by the Host, not a declaration


@pytest.fixture(scope='module')
def validator():
    schema = json.loads(SCHEMA.read_text(encoding='utf-8'))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_every_manifest_field_is_a_schema_property(validator):
    declared = {field.name for field in dataclasses.fields(Manifest)} - {'events'}
    assert {RENAMED.get(name, name) for name in declared} <= set(validator.schema['properties'])


@pytest.mark.parametrize('hooks', [{'apply': 'apply', 'dispose': 'dispose'}, {'apply': None, 'dispose': None}, {'dispose': 'close'}])
def test_lifecycle_hooks_validate_on_a_python_manifest(validator, hooks):
    assert not list(validator.iter_errors({'id': 'decision.probe', 'side': 'python', 'module': 'probe', **hooks}))


@pytest.mark.parametrize('manifest', [
    {'name': 'rule-estop', 'side': 'rust', 'dispose': 'close'},  # Rust registers disposers in code (Ctx::on_dispose)
    {'name': 'rule-estop', 'side': 'rust', 'apply': 'apply'},
    {'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'dispose': 'close socket'},
    {'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'apply': 'pkg.apply'},
    {'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'dispose': 1},
])
def test_malformed_or_misplaced_hooks_are_refused(validator, manifest):
    assert list(validator.iter_errors(manifest))


# A2: config_schema. The shared schema keeps its type (object or boolean: the Rust field is any JSON Schema, Option<Value>);
# the Python host is stricter and refuses a boolean schema when the manifest is built (R14.1: tightening the field would be v2).
NO_CONFIG = {'type': ['object', 'null'], 'additionalProperties': False}


@pytest.mark.parametrize('manifest', [
    {'id': 'memory.clock', 'side': 'python', 'module': 'memory.clock', 'config_schema': NO_CONFIG},
    {'id': 'decision.probe', 'module': 'probe', 'config_schema': {'type': 'object', 'required': ['port']}},  # side absent
    {'name': 'rule-estop', 'side': 'rust', 'config_schema': True},
    {'name': 'rule-estop', 'side': 'rust', 'config_schema': {'type': 'object'}},
])
def test_a_config_schema_validates(validator, manifest):
    assert not list(validator.iter_errors(manifest))


@pytest.mark.parametrize('manifest', [
    {'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'config_schema': 'object'},
    {'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'config_schema': []},
    {'name': 'rule-estop', 'side': 'rust', 'config_schema': 1},
])
def test_a_config_schema_that_is_no_schema_is_refused(validator, manifest):
    assert list(validator.iter_errors(manifest))


def test_the_python_host_is_stricter_than_the_shared_schema_on_a_boolean_schema(validator):
    assert not list(validator.iter_errors({'id': 'decision.probe', 'side': 'python', 'module': 'probe', 'config_schema': True}))
    with pytest.raises(ValueError, match='a schema is a JSON object, not boolean'):
        Manifest('decision.probe', 'probe', config_schema=True)


def test_a_python_manifest_with_a_config_schema_maps_onto_the_schema(validator):
    manifest = Manifest('memory.clock', 'memory.clock', provide=('memory.clock',), phase='backend', config_schema=NO_CONFIG)
    document = {'id': manifest.id, 'side': 'python', 'module': manifest.module, 'provide': list(manifest.provide),
                'enabled': manifest.enabled, 'validate': manifest.validate, 'phase': manifest.phase,
                'config_schema': manifest.config_schema}
    assert not list(validator.iter_errors(document))
    jsonschema.Draft202012Validator.check_schema(manifest.config_schema)  # and the config_schema is itself a 2020-12 schema


# A3: Manifest.document() is what the effective-configuration snapshot emits for each row; it maps onto the shared schema.

@pytest.mark.parametrize('manifest', [
    Manifest('decision.probe', 'probe'),
    Manifest('perception.probe', 'probe', package='', kind='perception', inject=('policy.backend',), provide=('scene.poses',),
             queries={'look': ('look_at', 'image')}, modes=('probe_mode',), client='wrap', on={'tool/schema': 'decorate'},
             apply='apply', dispose='dispose', validate=None, phase='backend', config_schema=NO_CONFIG),
])
def test_a_manifest_document_validates_against_the_shared_schema(validator, manifest):
    document = manifest.document()
    assert not list(validator.iter_errors(document))
    declared = {field.name for field in dataclasses.fields(Manifest)} - {'events'}
    assert {RENAMED.get(name, name) for name in declared} - {'config_schema', 'capabilities'} <= set(document)


# A5: capabilities. A service-class Provider's manifest declares them (R1.8); the document carries them only when declared,
# and the Python host refuses what the shared schema refuses (the key pattern, a value that is not a scalar).
CAPABILITIES = {'chunk_steps': 8, 'gripper_command_continuous': False, 'keyframe_memory_client_side': False,
                'per_step_head_frame': True}


def test_a_class_form_manifest_document_carries_its_capabilities(validator):
    manifest = Manifest('backend.example', 'backends.classes', kind='backend', provide=('policy.backend',),
                        enabled='enabled_example', phase='backend', capabilities=CAPABILITIES)
    document = manifest.document()
    assert document['capabilities'] == CAPABILITIES and document['capabilities'] is not manifest.capabilities
    assert not list(validator.iter_errors(document))
    assert 'capabilities' not in Manifest('decision.probe', 'probe').document()  # none declared: absent, as the schema says


@pytest.mark.parametrize('capabilities, reason', [
    ({'ChunkSteps': 1}, 'is not lower case'),
    ({'chunk-steps': 1}, 'is not lower case'),
    ({1: 1}, 'is not lower case'),
    ({'chunk_steps': [8]}, 'boolean, integer, number or string'),
    ({'chunk_steps': None}, 'boolean, integer, number or string'),
    ({'chunk_steps': {'n': 8}}, 'boolean, integer, number or string'),
    ({'chunk_steps': float('nan')}, 'boolean, integer, number or string'),
    ([('chunk_steps', 8)], 'is an object'),
])
def test_capabilities_the_shared_schema_refuses_are_refused_when_the_manifest_is_built(validator, capabilities, reason):
    if isinstance(capabilities, dict) and all(isinstance(key, str) for key in capabilities) and \
            not any(isinstance(value, float) for value in capabilities.values()):
        assert list(validator.iter_errors({'id': 'decision.probe', 'side': 'python', 'module': 'probe',
                                           'capabilities': capabilities}))
    with pytest.raises(ValueError, match=f'decision.probe: .*{reason}'):
        Manifest('decision.probe', 'probe', capabilities=capabilities)


def test_capabilities_are_kept_as_a_copy():
    declared = dict(CAPABILITIES)
    manifest = Manifest('backend.example', 'backends.classes', kind='backend', capabilities=declared)
    declared['chunk_steps'] = 1
    assert manifest.capabilities == CAPABILITIES
