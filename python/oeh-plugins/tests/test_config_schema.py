"""Host addition A2 (docs/plugin-protocol.md R5.8, §12 A2): a manifest's `config_schema`, checked when the manifest is built,
and a row's config checked against it by the built-in, dependency-free validator (oeh_plugins/config_schema.py). The
refusals here are gate G5's; the same refusals through oeh_policy's validate_config are in
python/oeh-policy/tests/test_plugin_config_schema.py."""
import copy
import random

import pytest

from oeh_plugins import Manifest
from oeh_plugins.config_schema import ANNOTATIONS, KEYWORDS, check_schema, violation

PROBE = {
    'type': 'object',
    'properties': {
        'port': {'type': 'integer', 'minimum': 1, 'maximum': 65535},
        'mode': {'enum': ['observe', 'act']},
        'version': {'const': 1},
        'name': {'type': 'string', 'pattern': '^[a-z][a-z0-9_]*$'},
        'objects': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 3},
        'server': {'type': 'object', 'properties': {'host': {'type': 'string'}}, 'required': ['host'],
                   'additionalProperties': False},
        'a/b~c': {'type': 'boolean'},
    },
    'required': ['port'],
    'additionalProperties': False,
}


def probe(schema=PROBE):
    return Manifest('decision.probe', 'probe', config_schema=schema)


@pytest.mark.parametrize('config, message', [
    # the four G5 cases on a row's config: wrong type, missing required key, unknown key, out of range
    ({'port': '8080'}, 'plugin decision.probe: config/port: expected integer, got string'),
    ({}, "plugin decision.probe: config: missing required key 'port'"),
    ({'port': 1, 'socket': '/tmp/x'}, 'plugin decision.probe: config/socket: unknown key (the schema allows '
                                      "['a/b~c', 'mode', 'name', 'objects', 'port', 'server', 'version'])"),
    ({'port': 70000}, 'plugin decision.probe: config/port: 70000 is greater than the maximum 65535'),
    ({'port': 0}, 'plugin decision.probe: config/port: 0 is less than the minimum 1'),
    # the rest of the subset
    ('8080', 'plugin decision.probe: config: expected object, got string'),
    (None, 'plugin decision.probe: config: expected object, got null'),
    ({'port': 1.5}, 'plugin decision.probe: config/port: expected integer, got number'),
    ({'port': True}, 'plugin decision.probe: config/port: expected integer, got boolean'),
    ({'port': 1, 'mode': 'drive'}, 'plugin decision.probe: config/mode: "drive" is not one of ["observe", "act"]'),
    ({'port': 1, 'version': 2}, 'plugin decision.probe: config/version: must be 1'),
    ({'port': 1, 'version': True}, 'plugin decision.probe: config/version: must be 1'),
    ({'port': 1, 'name': 'Cup'}, 'plugin decision.probe: config/name: "Cup" does not match the pattern "^[a-z][a-z0-9_]*$"'),
    ({'port': 1, 'objects': []}, 'plugin decision.probe: config/objects: 0 items, fewer than the minimum 1'),
    ({'port': 1, 'objects': ['a', 'b', 'c', 'd']}, 'plugin decision.probe: config/objects: 4 items, more than the maximum 3'),
    ({'port': 1, 'objects': ['cup', 7]}, 'plugin decision.probe: config/objects/1: expected string, got integer'),
    ({'port': 1, 'server': {}}, "plugin decision.probe: config/server: missing required key 'host'"),
    ({'port': 1, 'server': {'host': 'h', 'port': 9}}, 'plugin decision.probe: config/server/port: unknown key (the schema allows '
                                                       "['host'])"),
    ({'port': 1, 'a/b~c': 'yes'}, 'plugin decision.probe: config/a~1b~0c: expected boolean, got string'),
])
def test_a_config_outside_the_schema_is_refused_naming_the_row_and_the_json_pointer(config, message):
    with pytest.raises(ValueError) as refused:
        probe().check_config(config)
    assert str(refused.value) == message


def test_the_first_violation_in_document_order_is_reported():
    # required keys before the keys present; keys in the order the config lists them
    with pytest.raises(ValueError, match="config: missing required key 'port'"):
        probe().check_config({'mode': 'drive'})
    with pytest.raises(ValueError, match='config/mode: '):
        probe().check_config({'port': 1, 'mode': 'drive', 'name': 'Cup'})
    with pytest.raises(ValueError, match='config/name: '):
        probe().check_config({'port': 1, 'name': 'Cup', 'mode': 'drive'})


def test_a_config_inside_the_schema_passes_and_is_left_as_it_was():
    config = {'port': 8080, 'mode': 'act', 'version': 1.0, 'name': 'cup_2', 'objects': ['cup'], 'server': {'host': 'h'},
              'a/b~c': False}
    before = copy.deepcopy(config)
    probe().check_config(config)
    assert config == before  # nothing filled in, nothing normalized


@pytest.mark.parametrize('schema, message', [
    ({'type': 'object', 'oneOf': [{'required': ['a']}]}, "decision.probe: config_schema: unsupported keyword 'oneOf'"),
    ({'$ref': '#/$defs/port'}, "decision.probe: config_schema: unsupported keyword '$ref'"),
    ({'properties': {'url': {'type': 'string', 'format': 'uri'}}},
     "decision.probe: config_schema/properties/url: unsupported keyword 'format'"),
    ({'items': {'uniqueItems': True}}, "decision.probe: config_schema/items: unsupported keyword 'uniqueItems'"),
    ({'additionalProperties': {'minLength': 1}}, "decision.probe: config_schema/additionalProperties: unsupported keyword 'minLength'"),
    ({'properties': {'port': {'type': 'integer', 'default': 8080}}},
     "decision.probe: config_schema/properties/port: default is not allowed: the host applies no default, the plugin's "
     'validator fills it'),
])
def test_an_unsupported_keyword_is_refused_when_the_manifest_is_built(schema, message):
    with pytest.raises(ValueError) as refused:
        probe(schema)
    assert str(refused.value).startswith(message)


@pytest.mark.parametrize('schema, message', [
    (True, 'decision.probe: config_schema: a schema is a JSON object, not boolean'),
    (False, 'decision.probe: config_schema: a schema is a JSON object, not boolean'),
    ([], 'decision.probe: config_schema: a schema is a JSON object, not array'),
    ('object', 'decision.probe: config_schema: a schema is a JSON object, not string'),
    ({'properties': {'port': True}}, 'decision.probe: config_schema/properties/port: a schema is a JSON object, not boolean'),
    ({'items': False}, 'decision.probe: config_schema/items: a schema is a JSON object, not boolean'),
])
def test_a_schema_that_is_not_an_object_is_refused_when_the_manifest_is_built(schema, message):
    with pytest.raises(ValueError) as refused:
        probe(schema)
    assert str(refused.value) == message


@pytest.mark.parametrize('schema, where', [
    ({'type': 'float'}, 'config_schema/type'),
    ({'type': []}, 'config_schema/type'),
    ({'type': ['string', 'string']}, 'config_schema/type'),
    ({'properties': []}, 'config_schema/properties'),
    ({'required': 'port'}, 'config_schema/required'),
    ({'required': ['port', 'port']}, 'config_schema/required'),
    ({'enum': []}, 'config_schema/enum'),
    ({'enum': [{1, 2}]}, 'config_schema/enum'),
    ({'const': float('nan')}, 'config_schema/const'),
    ({'minimum': True}, 'config_schema/minimum'),
    ({'maximum': '3'}, 'config_schema/maximum'),
    ({'minItems': -1}, 'config_schema/minItems'),
    ({'maxItems': 2.0}, 'config_schema/maxItems'),
    ({'pattern': '('}, 'config_schema/pattern'),
    ({'pattern': 3}, 'config_schema/pattern'),
    ({'description': 3}, 'config_schema/description'),
])
def test_a_malformed_keyword_is_refused_when_the_manifest_is_built(schema, where):
    with pytest.raises(ValueError, match=f'^decision.probe: {where}: '):
        probe(schema)


def test_no_schema_means_no_check():
    plain = Manifest('decision.probe', 'probe')
    assert plain.config_schema is None
    for config in (None, 'x', 3, [], {'anything': {'at': 'all'}}):
        plain.check_config(config)


def test_annotations_constrain_nothing():
    schema = {'title': 'Probe', 'description': 'what the probe reads', '$comment': 'A2',
              'properties': {'port': {'description': 'a port', 'type': 'integer'}}}
    probe(schema).check_config({'port': 1, 'other': 'kept'})
    assert set(ANNOTATIONS) == {'title', 'description', '$comment'}


def test_json_semantics():
    assert violation(1.0, {'type': 'integer'}) is None  # 2020-12: an integer is a number without a fractional part
    assert violation(True, {'type': 'integer'}) and violation(True, {'type': 'number'})  # a boolean is never a number
    assert violation(1, {'type': 'boolean'})
    assert violation(1.0, {'enum': [1]}) is None and violation(1, {'const': 1.0}) is None
    assert violation(True, {'enum': [1]}) and violation(1, {'const': True}) and violation(0, {'const': False})
    assert violation({'b': [1, {'c': None}], 'a': 1}, {'const': {'a': 1.0, 'b': [1, {'c': None}]}}) is None
    assert violation('xx-cup-yy', {'pattern': 'cup'}) is None  # a pattern searches, unanchored
    assert violation(True, {'minimum': 5}) is None  # minimum and maximum bound numbers only
    assert violation('a', {'minItems': 2, 'required': ['x']}) is None  # array and object keywords bound their own types
    assert violation((1, 2), {'type': 'array'})  # a tuple is not a JSON array


# The cross-check the protocol asks for (§12 A2): the built-in validator and jsonschema (Draft 2020-12, a test dependency
# only, never on the node) give the same verdict on every schema and instance of a corpus, plus seeded random instances.
CORPUS = [
    (PROBE, [{'port': 1}, {'port': 65535, 'mode': 'observe'}, {}, {'port': 0}, {'port': 1.0}, {'port': 2.5}, {'port': True},
             {'port': 1, 'x': 1}, {'port': 1, 'server': {'host': 'h'}}, {'port': 1, 'server': {'host': 1}},
             {'port': 1, 'objects': ['a']}, {'port': 1, 'objects': []}, {'port': 1, 'objects': ['a', 'b', 'c', 'd']},
             {'port': 1, 'name': 'ok_1'}, {'port': 1, 'name': '1bad'}, {'port': 1, 'version': 1.0}, {'port': 1, 'version': True},
             {'port': 1, 'a/b~c': True}, [], None, 'port', 3]),
    ({'type': ['object', 'null'], 'additionalProperties': False}, [None, {}, {'x': 1}, [], False, 0, '', {'': None}]),
    ({'type': ['integer', 'string'], 'minimum': 0, 'maximum': 10, 'pattern': '^a'},
     [0, 10, -1, 11, 5.0, 5.5, 'abc', 'bcd', '', True, None, [1]]),
    ({'enum': [1, 'a', None, [1, 2], {'k': False}, True]},
     [1, 1.0, 'a', None, [1, 2], [1.0, 2.0], [2, 1], {'k': False}, {'k': 0}, True, False, 0, 'b']),
    ({'const': {'a': [1, {'b': None}]}}, [{'a': [1, {'b': None}]}, {'a': [1.0, {'b': None}]}, {'a': [1, {'b': False}]},
                                          {'a': [1, {'b': None}], 'c': 1}, {}]),
    ({'type': 'array', 'items': {'type': 'object', 'properties': {'id': {'type': 'string'}}, 'required': ['id'],
                                 'additionalProperties': {'type': 'number'}}, 'maxItems': 2},
     [[], [{'id': 'a'}], [{'id': 'a', 'w': 1.5}], [{'id': 'a', 'w': 'x'}], [{'w': 1}], [{'id': 'a'}] * 3, [1], {}]),
    ({'type': 'object', 'properties': {'n': {'type': 'number', 'minimum': -1.5, 'maximum': 1.5}}, 'additionalProperties': True},
     [{'n': -1.5}, {'n': 1.5}, {'n': 1.6}, {'n': -2}, {'n': True}, {'n': '1'}, {'m': 'free'}]),
    ({'description': 'annotations only', 'title': 't', '$comment': 'c'}, [None, 1, 'x', [], {}]),
]


def _random_value(rng, depth=0):
    choice = rng.randrange(9 if depth < 2 else 6)
    if choice == 0:
        return None
    if choice == 1:
        return rng.choice([True, False])
    if choice == 2:
        return rng.choice([0, 1, -1, 3, 10, 11, 65535, 70000])
    if choice == 3:
        return rng.choice([0.0, 1.0, 1.5, -1.5, 2.5, 10.0])
    if choice == 4:
        return rng.choice(['', 'a', 'abc', 'ok_1', 'Cup', '1bad', 'observe', 'act', 'h'])
    if choice == 5:
        return rng.choice(['port', 'mode', 'x'])
    if choice == 6:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(5))]
    keys = ['port', 'mode', 'version', 'name', 'objects', 'server', 'host', 'id', 'w', 'n', 'k', 'a', 'x', 'a/b~c']
    return {rng.choice(keys): _random_value(rng, depth + 1) for _ in range(rng.randrange(5))}


def test_the_builtin_validator_agrees_with_jsonschema_on_the_corpus():
    jsonschema = pytest.importorskip('jsonschema')
    rng = random.Random(20261111)
    compared = 0
    for schema, instances in CORPUS:
        check_schema(schema)
        jsonschema.Draft202012Validator.check_schema(schema)
        reference = jsonschema.Draft202012Validator(schema)
        for instance in instances + [_random_value(rng) for _ in range(400)]:
            assert (violation(instance, schema) is None) == reference.is_valid(instance), (schema, instance, violation(instance, schema))
            compared += 1
    assert compared > 3000


def test_the_subset_is_the_one_decided():
    assert set(KEYWORDS) == {'type', 'properties', 'required', 'additionalProperties', 'enum', 'const', 'minimum', 'maximum',
                             'items', 'minItems', 'maxItems', 'pattern'}
