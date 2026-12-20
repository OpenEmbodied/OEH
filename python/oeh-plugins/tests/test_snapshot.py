"""Host addition A3 (docs/plugin-protocol.md R3.2, R5.10, §12 A3) on a stub host: check() refuses two active providers of one
service before start; snapshot() lists rows, services, missing injects and listeners without running anything; redact() and
dumps() as the bindings use them. oeh_policy's real composition: python/oeh-policy/tests/test_plugin_snapshot.py."""
import json
from types import SimpleNamespace

import pytest

from oeh_plugins import COLLECT, EMIT, WATERFALL, Host, Manifest
from oeh_plugins.snapshot import REDACTED, SCHEMA, dumps, redact

EVENTS = {'test/emit': EMIT, 'test/pipe': WATERFALL, 'test/all': COLLECT}


@pytest.fixture
def stub(monkeypatch):
    """Rows a (provides a.service when cfg['a']), b (injects a.service, always on), c (a second provider of a.service, on
    when cfg['c']), d (injects d.missing when cfg['d']). Every validator and listener records its call."""
    calls = []
    module = SimpleNamespace(
        on_a=lambda cfg: cfg.get('a', False), on_c=lambda cfg: cfg.get('c', False), on_d=lambda cfg: cfg.get('d', False),
        always=lambda cfg: True, check=lambda cfg: calls.append('validate'), note=lambda *args: calls.append('listener'))
    monkeypatch.setattr(Manifest, 'imported', lambda self, package: module)
    rows = (Manifest('a', 'a', provide=('a.service',), enabled='on_a', validate='check', on={'test/emit': 'note', 'test/all': 'note'}),
            Manifest('b', 'b', inject=('a.service',), enabled='always', validate='check', on={'test/all': 'note'}),
            Manifest('c', 'c', kind='perception', provide=('a.service',), enabled='on_c', validate=None, on={'test/emit': 'note'}),
            Manifest('d', 'd', inject=('d.missing', 'a.service'), enabled='on_d', validate=None))
    return Host('pkg', EVENTS, lambda: rows), calls


# R3.2: one service, one active provider, refused before start

def test_two_active_providers_of_one_service_are_refused(stub):
    host, _ = stub
    host.check({'a': True})
    host.check({'c': True})
    with pytest.raises(ValueError) as refused:
        host.check({'a': True, 'c': True})
    assert str(refused.value) == ("service a.service has 2 active providers ['a', 'c']; a service takes one active provider "
                                  "(R3.2)")


def test_a_missing_inject_is_still_reported_first(stub):
    host, _ = stub
    with pytest.raises(ValueError, match=r"plugin d needs \['d.missing'\]"):
        host.check({'a': True, 'c': True, 'd': True})


def test_registered_providers_that_are_not_active_are_allowed(stub):
    host, _ = stub
    assert [plugin.id for plugin in host.providers('a.service')] == ['a', 'c']
    host.check({'a': True})


def test_a_provider_listing_a_key_twice_is_one_provider(monkeypatch):
    module = SimpleNamespace(always=lambda cfg: True)
    monkeypatch.setattr(Manifest, 'imported', lambda self, package: module)
    host = Host('pkg', {}, lambda: (Manifest('x', 'x', provide=('x.service', 'x.service'), enabled='always', validate=None),))
    host.check({})


def test_activate_refuses_two_active_providers_before_any_apply(stub):
    host, calls = stub
    with pytest.raises(ValueError, match='service a.service has 2 active providers'):
        host.activate({'a': True, 'c': True})
    assert host.activations() == () and calls == []


# The snapshot

def test_the_snapshot_lists_rows_services_missing_injects_and_listeners(stub):
    host, calls = stub
    snapshot = host.snapshot({'a': True, 'd': True})
    assert snapshot['schema'] == SCHEMA and snapshot['host'] == 'pkg'
    assert snapshot['rows'] == [{'id': 'a', 'kind': 'method', 'active': True}, {'id': 'b', 'kind': 'method', 'active': True},
                                {'id': 'c', 'kind': 'perception', 'active': False}, {'id': 'd', 'kind': 'method', 'active': True}]
    assert snapshot['services'] == {'a.service': {'active': ['a'], 'registered': ['a', 'c']},
                                    'd.missing': {'active': [], 'registered': []}}
    assert snapshot['missing_injects'] == [{'plugin': 'd', 'service': 'd.missing'}]
    assert snapshot['events'] == {'test/emit': {'mode': 'emit', 'listeners': ['a']}, 'test/pipe': {'mode': 'waterfall', 'listeners': []},
                                  'test/all': {'mode': 'collect', 'listeners': ['a', 'b']}}
    assert [document['id'] for document in snapshot['manifests']] == ['a', 'b', 'c', 'd']
    assert calls == []  # no validator, no listener ran


def test_the_snapshot_lists_what_check_refuses(stub):
    host, _ = stub
    snapshot = host.snapshot({'a': True, 'c': True})
    assert snapshot['services']['a.service']['active'] == ['a', 'c']  # R3.2: check refuses it; the snapshot shows both
    assert snapshot['events']['test/emit']['listeners'] == ['a', 'c']  # dispatch order is registry order
    snapshot = host.snapshot({})  # b injects a.service and nothing provides it
    assert snapshot['missing_injects'] == [{'plugin': 'b', 'service': 'a.service'}]


def test_listeners_and_providers_keep_registry_order_not_name_order(monkeypatch):
    module = SimpleNamespace(always=lambda cfg: True, note=lambda *args: None)
    monkeypatch.setattr(Manifest, 'imported', lambda self, package: module)
    rows = (Manifest('z.late', 'z', provide=('s.key',), enabled='always', validate=None, on={'test/all': 'note'}),
            Manifest('a.early', 'a', provide=('s.key',), enabled='always', validate=None, on={'test/all': 'note'}))
    host = Host('pkg', EVENTS, lambda: rows)
    snapshot = host.snapshot({})
    assert snapshot['events']['test/all']['listeners'] == ['z.late', 'a.early']  # what collect() calls, in that order
    assert snapshot['services']['s.key'] == {'active': ['z.late', 'a.early'], 'registered': ['z.late', 'a.early']}
    assert [row['id'] for row in snapshot['rows']] == ['z.late', 'a.early']
    assert host.service({}, 's.key') is module  # active[0] is what service() answers


def test_the_snapshot_holds_no_registration_and_changes_no_input(stub):
    host, _ = stub
    cfg = {'a': True, 'nested': {'x': [1, 2]}}
    before = json.dumps(cfg, sort_keys=True)
    host.snapshot(cfg)
    assert json.dumps(cfg, sort_keys=True) == before and host.activations() == ()


def test_the_snapshot_bytes_are_deterministic(stub):
    host, _ = stub
    assert dumps(host.snapshot({'a': True, 'd': True})) == dumps(host.snapshot({'d': True, 'a': True}))
    text = dumps(host.snapshot({'a': True}))
    assert text.endswith('}\n') and json.loads(text)['rows'][0]['id'] == 'a'


def test_a_manifest_document_maps_every_field():
    manifest = Manifest('decision.probe', 'probe', package='', inject=('policy.backend',), provide=('decision.probe',),
                        queries={'look': ('look_at', 'image')}, modes=('probe_mode',), client='wrap', on={'test/emit': 'note'},
                        apply='apply', dispose='dispose', config_schema={'type': 'object'})
    assert manifest.document() == {
        'schema': 'oeh.plugin_manifest.v1', 'id': 'decision.probe', 'side': 'python', 'kind': 'method', 'module': 'probe',
        'package': '', 'inject': ['policy.backend'], 'provide': ['decision.probe'], 'enabled': 'enabled',
        'validate': 'validate_config', 'phase': 'review', 'queries': {'look': ['look_at', 'image']}, 'modes': ['probe_mode'],
        'client': 'wrap', 'events': {'test/emit': 'note'}, 'apply': 'apply', 'dispose': 'dispose',
        'config_schema': {'type': 'object'}}
    assert 'config_schema' not in Manifest('x', 'x').document()
    document = manifest.document()
    document['config_schema']['type'] = 'array'
    assert manifest.config_schema == {'type': 'object'}  # a copy


# Redaction

def test_secrets_are_redacted_at_any_depth_and_nothing_else_changes():
    value = {'url': 'ws://x', 'api_key': 'k1', 'API-KEY': 'k2', 'apikey': 'k3', 'token': 't', 'max_output_tokens': 9,
             'headers': {'Authorization': 'Bearer b', 'Accept': 'json'}, 'logins': [{'password': 'p', 'user': 'u'}],
             'Cookie': 'c', 'client_secret': 's', 'passwd': 'w', 'credentials_file': '/x', 'n': 3, 'list': [1, 'two']}
    assert redact(value) == {'url': 'ws://x', 'api_key': REDACTED, 'API-KEY': REDACTED, 'apikey': REDACTED, 'token': REDACTED,
                             'max_output_tokens': REDACTED, 'headers': {'Authorization': REDACTED, 'Accept': 'json'},
                             'logins': [{'password': REDACTED, 'user': 'u'}], 'Cookie': REDACTED, 'client_secret': REDACTED,
                             'passwd': REDACTED, 'credentials_file': REDACTED, 'n': 3, 'list': [1, 'two']}
    assert value['api_key'] == 'k1'  # the input is not changed
    assert redact(None) is None and redact('token') == 'token'  # a value is never matched, only a key
