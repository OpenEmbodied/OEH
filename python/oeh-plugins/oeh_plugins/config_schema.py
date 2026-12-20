"""A plugin row's `config` against its plugin's `config_schema` (docs/plugin-protocol.md R5.8, §12 A2).

The validator is built in and has no dependency on purpose. The node's launch Python takes its PYTHONPATH by override, so a
third-party package such as jsonschema is not guaranteed to import there, and adding one would change the lock and the
identity. It covers the part of JSON Schema 2020-12 the manifests need:

    type  properties  required  additionalProperties  enum  const  minimum  maximum  items  minItems  maxItems  pattern

with the 2020-12 meaning of each (an integer is a number without a fractional part, a boolean is never a number, `pattern`
searches without anchors). `title`, `description` and `$comment` are accepted as annotations: they constrain nothing. Every
other keyword is refused when the manifest is built, never ignored: a schema the host cannot fully check must not look
checked. `default` is refused too, because the host applies no default (R5.8): only the plugin's own validator fills one,
so a default written in the schema would be read as applied and never be. A schema is a JSON object; the boolean schemas
`true` and `false` are not in the subset (`additionalProperties` still takes a boolean).

Errors name where they are as a JSON pointer (RFC 6901). The host reports the first violation, in document order.
"""
from __future__ import annotations

import json
import math
import re

KEYWORDS = ('type', 'properties', 'required', 'additionalProperties', 'enum', 'const', 'minimum', 'maximum', 'items',
            'minItems', 'maxItems', 'pattern')
ANNOTATIONS = ('title', 'description', '$comment')
TYPES = ('object', 'array', 'string', 'integer', 'number', 'boolean', 'null')


def check_schema(schema, pointer=''):
    """Raise ValueError('config_schema<pointer>: <reason>') unless `schema` is a schema of the subset."""
    def refuse(where, reason):
        raise ValueError(f'config_schema{where}: {reason}')

    if not isinstance(schema, dict):
        refuse(pointer, f'a schema is a JSON object, not {_name(schema)}')
    for key in schema:
        if key == 'default':
            refuse(pointer, "default is not allowed: the host applies no default, the plugin's validator fills it")
        if key not in KEYWORDS and key not in ANNOTATIONS:
            refuse(pointer, f'unsupported keyword {key!r} (the subset: {", ".join(KEYWORDS)})')
    for key in ANNOTATIONS:
        if key in schema and not isinstance(schema[key], str):
            refuse(f'{pointer}/{_escape(key)}', 'an annotation is a string')
    if 'type' in schema:
        names = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        if not names or not all(isinstance(name, str) and name in TYPES for name in names) or len(set(names)) != len(names):
            refuse(f'{pointer}/type', f'a type is one of {list(TYPES)}, or a non-empty list of distinct ones')
    if 'properties' in schema:
        if not isinstance(schema['properties'], dict):
            refuse(f'{pointer}/properties', 'properties is an object of schemas')
        for name, sub in schema['properties'].items():
            if not isinstance(name, str):
                refuse(f'{pointer}/properties', f'a key name is a string, not {_name(name)}')
            check_schema(sub, f'{pointer}/properties/{_escape(name)}')
    if 'required' in schema:
        required = schema['required']
        if not isinstance(required, list) or not all(isinstance(name, str) for name in required) or len(set(required)) != len(required):
            refuse(f'{pointer}/required', 'required is a list of distinct key names')
    if 'additionalProperties' in schema and not isinstance(schema['additionalProperties'], bool):
        check_schema(schema['additionalProperties'], f'{pointer}/additionalProperties')
    if 'enum' in schema and (not isinstance(schema['enum'], list) or not schema['enum'] or not all(map(_json, schema['enum']))):
        refuse(f'{pointer}/enum', 'enum is a non-empty list of JSON values')
    if 'const' in schema and not _json(schema['const']):
        refuse(f'{pointer}/const', 'const is a JSON value')
    for key in ('minimum', 'maximum'):
        if key in schema and not _number(schema[key]):
            refuse(f'{pointer}/{key}', f'{key} is a number')
    if 'items' in schema:
        check_schema(schema['items'], f'{pointer}/items')
    for key in ('minItems', 'maxItems'):
        if key in schema and not (type(schema[key]) is int and schema[key] >= 0):
            refuse(f'{pointer}/{key}', f'{key} is a non-negative integer')
    if 'pattern' in schema:
        if not isinstance(schema['pattern'], str):
            refuse(f'{pointer}/pattern', 'pattern is a string')
        try:
            re.compile(schema['pattern'])
        except re.error as exc:
            refuse(f'{pointer}/pattern', f'not a regular expression: {exc}')


def violation(instance, schema, pointer=''):
    """The first place where `instance` breaks `schema` (one check_schema accepted), as (JSON pointer, reason); None when it
    holds. Order: the value's own keywords, then an object's required keys, then its keys in the order the instance lists
    them (each against its property schema, or additionalProperties), then an array's length, then its items."""
    if 'type' in schema:
        names = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        if not any(_is(instance, name) for name in names):
            return pointer, f'expected {" or ".join(names)}, got {_name(instance)}'
    if 'const' in schema and not _equal(instance, schema['const']):
        return pointer, f'must be {_show(schema["const"])}'
    if 'enum' in schema and not any(_equal(instance, value) for value in schema['enum']):
        return pointer, f'{_show(instance)} is not one of {_show(schema["enum"])}'
    if _number(instance):
        if 'minimum' in schema and instance < schema['minimum']:
            return pointer, f'{_show(instance)} is less than the minimum {_show(schema["minimum"])}'
        if 'maximum' in schema and instance > schema['maximum']:
            return pointer, f'{_show(instance)} is greater than the maximum {_show(schema["maximum"])}'
    if isinstance(instance, str) and 'pattern' in schema and not re.search(schema['pattern'], instance):
        return pointer, f'{_show(instance)} does not match the pattern {_show(schema["pattern"])}'
    if isinstance(instance, dict):
        for name in schema.get('required', ()):
            if name not in instance:
                return pointer, f'missing required key {name!r}'
        properties = schema.get('properties', {})
        extra = schema.get('additionalProperties', True)
        for name, value in instance.items():
            where = f'{pointer}/{_escape(str(name))}'
            if name in properties:
                found = violation(value, properties[name], where)
            elif extra is False:
                found = where, f'unknown key (the schema allows {sorted(properties) or "no key"})'
            elif isinstance(extra, dict):
                found = violation(value, extra, where)
            else:
                found = None
            if found:
                return found
    if isinstance(instance, list):
        if 'minItems' in schema and len(instance) < schema['minItems']:
            return pointer, f'{len(instance)} items, fewer than the minimum {schema["minItems"]}'
        if 'maxItems' in schema and len(instance) > schema['maxItems']:
            return pointer, f'{len(instance)} items, more than the maximum {schema["maxItems"]}'
        if 'items' in schema:
            for index, value in enumerate(instance):
                found = violation(value, schema['items'], f'{pointer}/{index}')
                if found:
                    return found
    return None


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is(value, name):
    if name == 'null':
        return value is None
    if name == 'boolean':
        return isinstance(value, bool)
    if name == 'integer':
        return _number(value) and (isinstance(value, int) or (math.isfinite(value) and value.is_integer()))
    if name == 'number':
        return _number(value)
    if name == 'string':
        return isinstance(value, str)
    if name == 'array':
        return isinstance(value, list)
    return isinstance(value, dict)  # object


def _name(value):
    """The JSON type of a value, for messages (a float is a number even when it has no fractional part)."""
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    for name, kind in (('integer', int), ('number', float), ('string', str), ('array', list), ('object', dict)):
        if isinstance(value, kind):
            return name
    return type(value).__name__


def _json(value):
    if value is None or isinstance(value, (bool, str)):
        return True
    if _number(value):
        return isinstance(value, int) or math.isfinite(value)
    if isinstance(value, list):
        return all(map(_json, value))
    if isinstance(value, dict):
        return all(isinstance(key, str) and _json(item) for key, item in value.items())
    return False


def _equal(a, b):
    """JSON equality: numbers by value (1 equals 1.0), a boolean equals only a boolean, containers element by element."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _number(a) and _number(b):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[key], b[key]) for key in a)
    return type(a) is type(b) and a == b


def _escape(name):
    return name.replace('~', '~0').replace('/', '~1')


def _show(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)
