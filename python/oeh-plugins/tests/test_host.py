"""The shared host: dispatch modes, service lookup, what a composition refuses, and plugins from other packages."""
from types import SimpleNamespace

import pytest

from oeh_plugins import BAIL, COLLECT, EMIT, WATERFALL, Host, Manifest

EVENTS = {'test/emit': EMIT, 'test/pipe': WATERFALL, 'test/first': BAIL, 'test/all': COLLECT}


@pytest.fixture
def composed(monkeypatch):
    calls = []
    module = SimpleNamespace(
        on=lambda cfg: cfg.get('a', False), off=lambda cfg: False, always=lambda cfg: True,
        note=lambda *args: calls.append(args), add=lambda value: value + 1, nothing=lambda: None, answer=lambda: 'a',
        late=lambda: 'b', check=lambda cfg: calls.append(('checked', cfg)))
    monkeypatch.setattr(Manifest, 'imported', lambda self, package: module)
    rows = (Manifest('a', 'a', provide=('a.service',), enabled='on', validate='check',
                     on={'test/emit': 'note', 'test/pipe': 'add', 'test/first': 'nothing', 'test/all': 'answer'}),
            Manifest('b', 'b', inject=('a.service',), enabled='always', validate=None,
                     on={'test/pipe': 'add', 'test/first': 'answer', 'test/all': 'late'}))
    return Host('pkg', EVENTS, lambda: rows), calls


def test_an_event_has_one_dispatch_mode(composed):
    host, _ = composed
    with pytest.raises(ValueError, match='dispatches by'):
        host.bail({}, 'test/emit')


def test_a_manifest_cannot_name_an_unknown_event():
    host = Host('pkg', EVENTS, lambda: (Manifest('x', 'x', on={'no/such': 'f'}),))
    with pytest.raises(ValueError, match='unknown events'):
        host.plugins()


def test_a_manifest_has_a_known_kind():
    with pytest.raises(ValueError, match='unknown plugin kind'):
        Manifest('x', 'x', kind='widget')


def test_dispatch_reaches_active_plugins_only(composed):
    host, calls = composed
    host.emit({}, 'test/emit', 1)
    assert calls == []
    host.emit({'a': True}, 'test/emit', 1)
    assert calls == [(1,)]
    assert host.waterfall({}, 'test/pipe', 0) == 1
    assert host.waterfall({'a': True}, 'test/pipe', 0) == 2
    assert host.bail({'a': True}, 'test/first') == 'a' and host.bail({}, 'test/first') == 'a'
    assert host.collect({'a': True}, 'test/all') == ['a', 'b'] and host.collect({}, 'test/all') == ['b']


def test_validators_run_for_inactive_plugins_too(composed):
    host, calls = composed
    host.validate({})
    assert calls == [('checked', {})]


def test_a_missing_service_is_refused_not_left_pending(composed):
    host, _ = composed
    with pytest.raises(ValueError, match=r"plugin b needs \['a.service'\]"):
        host.check({})
    host.check({'a': True})


def test_a_plugin_from_another_package_imports_by_its_absolute_module():
    row = Manifest('ext', 'json', package='', kind='backend', provide=('x',))
    host = Host('pkg', EVENTS, lambda: (row,))
    assert host.provider('x').__name__ == 'json'
    assert [plugin.id for plugin in host.providers('x', kind='backend')] == ['ext']
    assert host.providers('x', kind='method') == []


def test_duplicate_ids_are_refused():
    rows = (Manifest('a', 'a'), Manifest('a', 'b'))
    with pytest.raises(ValueError, match='registered twice'):
        Host('pkg', EVENTS, lambda: rows).names()
