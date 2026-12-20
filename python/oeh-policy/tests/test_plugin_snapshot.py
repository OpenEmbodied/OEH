"""Host addition A3 on oeh_policy's real composition (docs/plugin-protocol.md R3.2, R5.10, §12 A3).

explain(value) validates a configuration as `oeh_policy.cli check` does and describes it: every registered row, whether it
is active and where its state comes from (a row, a bundle, a flat key, or the default), each service's active and registered
providers, the missing injects, each event's listeners, the identities; secrets in row configs are redacted. A
configuration validate_config refuses fails explain with the same error; Host.snapshot still lists a missing inject or a
second provider for it. Two active providers of one service are refused before start (R3.2, G5). A configuration without
plugin rows validates exactly as before (G1); the snapshot of a frozen configuration is the same after reload (G3); a real
WallX composition explains and disposes to nothing (G6, G7). The host-level rules: python/oeh-plugins/tests/test_snapshot.py.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from oeh_plugins import Manifest
from oeh_plugins.snapshot import REDACTED, SCHEMA, dumps
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.plugins import registry
from oeh_policy.plugins.effective import main
from test_backend_plugins import stub_backend
from test_review_mode import review_config
from test_review_rescue_cell import GUARD

TRUTH = {'id': 'truth.sim_probe', 'config': {'objects': ['cup']}}
LOCATE = {'id': 'perception.locate', 'config': {'provider': 'perception', 'socket': '/tmp/oeh-locate-test.sock'}}
WALLX = {'id': 'backend.wallx', 'config': {'url': 'ws://127.0.0.1:9/wallx'}}
NOTHING = {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
DEFAULT = {'layer': 'default', 'source': None, 'overridden': []}
# The review teacher's tool steps (E7, tool.schema): one row per step, each active for every configuration.
TOOL_STEPS = ('tool.schema.review', 'tool.schema.decision_refs', 'tool.schema.review_judgement', 'tool.schema.review_rescue_cell',
        'tool.schema.general_neutral')
# The view rows (context.views), each active for every configuration: the scene metadata views (F8), the spatial memory
# view (F9), the scene images view (F10) and the semantic memory views (F11).
VIEWS = ('context.views.scene_metadata', 'context.views.spatial_memory', 'context.views.scene_images',
         'context.views.semantic_memory')


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def rescue_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True, guard=GUARD,
                         rescue_skills={'enabled': True, 'primitives': ['locate']})


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.delitem(registry.DISCOVERED, 'backend.wallx', raising=False)
    registry.external_backends.cache_clear()
    yield
    registry.external_backends.cache_clear()


def probe_row(monkeypatch, plugin_id, *, inject=(), provide=()):
    """A method plugin, on when a row composes it, recording when its validator and its apply run."""
    module = ModuleType(f'oeh_test_snapshot_{plugin_id.replace(".", "_")}')
    calls = []
    module.enabled = lambda cfg: plugin_id in ((cfg.get('plugins') or {}).get('composed') or ())
    module.validate_config = lambda cfg: calls.append('validate')
    module.apply = lambda ctx, cfg: (calls.append('apply'), [ctx.provide(key, 'probe') for key in provide])
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest(plugin_id, module.__name__, package='', inject=inject, provide=provide, validate='validate_config',
                   phase='backend', apply='apply')
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    return calls


def stub_package(monkeypatch, tmp_path):
    """stub_backend's distribution, with a source file: plugins_sha256 reads the sources of a composed row's package."""
    stub_backend(monkeypatch)
    source = tmp_path / 'oeh_backend_stub' / '__init__.py'
    source.parent.mkdir()
    source.write_text('# the stub backend\n', encoding='utf-8')
    monkeypatch.setattr(sys.modules['oeh_backend_stub'], '__file__', str(source), raising=False)


def with_rows(cfg, *rows, **spec):
    return {**copy.deepcopy(cfg), 'plugins': {**spec, 'rows': list(rows)}}


def by_id(snapshot):
    return {row['id']: row for row in snapshot['rows']}


def reordered(value):
    """The same JSON value with every object's keys in reverse order."""
    if isinstance(value, dict):
        return {key: reordered(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [reordered(item) for item in value]
    return value


# G1: without plugin rows, nothing changes; the snapshot is empty of composition

def test_a_configuration_without_plugins_snapshots_empty_and_keeps_its_identity(config):
    before = json.dumps(config, sort_keys=True)
    configuration_sha256 = digest(validate_config(config))
    snapshot = plugins.explain(config)
    assert json.dumps(config, sort_keys=True) == before and 'plugins' not in validate_config(config)
    assert snapshot['schema'] == SCHEMA and snapshot['host'] == 'oeh_policy'
    assert (snapshot['profile'], snapshot['bundles'], snapshot['composed']) == ('development', [], [])
    assert snapshot['plugins_sha256'] is None and snapshot['configuration_sha256'] == configuration_sha256
    rows = by_id(snapshot)
    assert [row['id'] for row in snapshot['rows']] == [plugin.id for plugin in registry.plugins()]
    # the default backend, the frozen contract's prompt sections (E6: the default Provider of every slot, active always),
    # the review teacher's tool steps (E7: every step required, its row active always) and the view rows (F8-F11: every
    # view required, each row active always)
    assert {plugin for plugin, row in rows.items() if row['active']} == {'backend.openwam', 'decision.prompt.llm_contract',
                                                                         *TOOL_STEPS, *VIEWS}
    assert all(row['origin'] == DEFAULT and row['config'] is None and row['lowered_to'] == [] and row['disabled'] is False
               for row in rows.values())
    assert snapshot['missing_injects'] == []
    assert snapshot['services']['policy.backend']['active'] == ['backend.openwam']
    assert set(snapshot['events']) == set(plugins.EVENTS)


def test_the_snapshot_is_deterministic(review_cfg):
    value = with_rows(review_cfg, TRUTH, {'id': 'memory.clock'}, {'id': 'memory.store', 'disabled': True})
    first = dumps(plugins.explain(value))
    assert dumps(plugins.explain(reordered(value))) == first
    assert dumps(plugins.explain(json.loads(json.dumps(value)))) == first


# Origins: rows, bundles, flat keys, the default

def test_each_row_names_its_origin_and_what_it_overrode(review_cfg, monkeypatch):
    monkeypatch.setitem(plugins.bundles.BUNDLES, 'dev-truth', ({'id': 'truth.sim_probe', 'config': {'objects': ['cup']}},
                                                               {'id': 'memory.clock'}))
    value = with_rows(review_cfg, {'id': 'truth.sim_probe', 'config': {'objects': ['bowl']}},
                      {'id': 'memory.store', 'config': None}, {'id': 'memory.store', 'disabled': True}, bundles=['dev-truth'])
    snapshot = plugins.explain(value)
    rows = by_id(snapshot)
    assert snapshot['bundles'] == ['dev-truth'] and snapshot['composed'] == ['memory.clock', 'truth.sim_probe']
    assert rows['truth.sim_probe'] == {
        'id': 'truth.sim_probe', 'kind': 'truth', 'active': True, 'disabled': False, 'config': {'objects': ['bowl']},
        'origin': {'layer': 'rows', 'source': 'plugins.rows[0]', 'overridden': ['dev-truth']}, 'lowered_to': ['review.sim_truth']}
    assert rows['memory.clock']['origin'] == {'layer': 'bundle', 'source': 'dev-truth', 'overridden': []}
    assert rows['memory.clock']['active'] and rows['memory.clock']['lowered_to'] == []
    assert rows['memory.store']['origin'] == {'layer': 'rows', 'source': 'plugins.rows[2]', 'overridden': ['plugins.rows[1]']}
    assert rows['memory.store']['disabled'] and not rows['memory.store']['active'] and rows['memory.store']['config'] is None
    # nothing names them: the default (with `plugins`, the locate switch's key belongs to composition, so it is no flat key)
    for plugin in ('backend.openwam', 'perception.pose_provider', 'perception.locate'):
        assert rows[plugin]['origin'] == DEFAULT and rows[plugin]['lowered_to'] == []
    assert rows['backend.openwam']['active'] and not rows['perception.locate']['active']


def test_a_flat_key_is_named_as_the_origin(review_cfg, config, monkeypatch, tmp_path):
    value = {**copy.deepcopy(review_cfg), 'review': {**review_cfg['review'], 'sim_truth': {'objects': ['cup']}}}
    rows = by_id(plugins.explain(value))
    assert rows['truth.sim_probe']['origin'] == {'layer': 'flat_key', 'source': 'review.sim_truth', 'overridden': []}
    assert rows['truth.sim_probe']['active'] and rows['truth.sim_probe']['lowered_to'] == []
    assert rows['truth.sim_probe']['config'] == validate_config(value)['review']['sim_truth']  # the effective value
    stub_package(monkeypatch, tmp_path)
    by_key = by_id(plugins.explain({**copy.deepcopy(config), 'backend': {'plugin': 'stub', 'url': 'ws://x'}}))
    assert by_key['backend.stub']['origin'] == {'layer': 'flat_key', 'source': 'backend', 'overridden': []}
    assert by_key['backend.stub']['config'] == {'plugin': 'stub', 'url': 'ws://x'} and by_key['backend.stub']['active']
    assert by_key['backend.openwam']['origin'] == DEFAULT and not by_key['backend.openwam']['active']
    by_row = by_id(plugins.explain(with_rows(config, {'id': 'backend.stub', 'config': {'url': 'ws://x'}})))
    assert by_row['backend.stub']['origin']['layer'] == 'rows' and by_row['backend.stub']['lowered_to'] == ['backend']
    assert by_row['backend.stub']['config'] == {'url': 'ws://x'}


# Services: the provider actually chosen, and the registered ones

def test_actual_providers_are_listed_per_service(review_cfg):
    snapshot = plugins.explain(with_rows(review_cfg, TRUTH))
    services = snapshot['services']
    assert services['scene.poses'] == {'active': ['truth.sim_probe'], 'registered': ['truth.sim_probe', 'perception.pose_provider']}
    assert services['scene.locate'] == {'active': [], 'registered': ['perception.locate', 'perception.locate.ttt',
                                                                 'perception.locate.pour', 'perception.locate.garment',
                                                                 'perception.locate.block', 'perception.locate.store',
                                                                 'perception.locate.fasten', 'perception.locate.digit',
                                                                 'perception.locate.arrange', 'perception.locate.hang']}
    assert services['policy.backend']['active'] == ['backend.openwam']
    assert services['memory.clock'] == {'active': [], 'registered': ['memory.clock']}
    assert [document['id'] for document in snapshot['manifests']] == [row['id'] for row in snapshot['rows']]


def test_the_builtin_manifest_documents_validate_against_the_shared_schema():
    jsonschema = pytest.importorskip('jsonschema')
    schema = json.loads((Path(__file__).resolve().parents[3] / 'crates/oeh-proto/schemas/plugin-manifest.v1.schema.json')
                        .read_text(encoding='utf-8'))
    validator = jsonschema.Draft202012Validator(schema)
    for plugin in registry.BUILTIN:
        assert not list(validator.iter_errors(plugin.document())), plugin.id


# Missing injects: listed by the snapshot, refused by validate_config and by explain

def test_a_missing_inject_is_listed_while_validate_config_still_refuses(review_cfg, monkeypatch):
    calls = probe_row(monkeypatch, 'decision.probe', inject=('decision.missing',), provide=('decision.probe',))
    value = with_rows(review_cfg, {'id': 'decision.probe'})
    message = "plugin decision.probe needs ['decision.missing'], which no active plugin provides"
    with pytest.raises(ValueError) as refused:
        validate_config(value)
    assert str(refused.value) == message
    with pytest.raises(ValueError) as explained:
        plugins.explain(value)
    assert str(explained.value) == message
    composed = copy.deepcopy(value)
    plugins.compose(composed)
    snapshot = plugins.snapshot(composed)
    assert snapshot['missing_injects'] == [{'plugin': 'decision.probe', 'service': 'decision.missing'}]
    assert snapshot['services']['decision.missing'] == {'active': [], 'registered': []}
    assert 'apply' not in calls and plugins.HOST.activations() == ()


# R3.2: two active providers of one service, refused before start (G5)

def test_two_active_providers_of_one_service_are_refused_before_start(review_cfg, monkeypatch):
    calls = probe_row(monkeypatch, 'decision.second_clock', provide=('memory.clock',))
    value = with_rows(review_cfg, {'id': 'memory.clock'}, {'id': 'decision.second_clock'})
    message = ("service memory.clock has 2 active providers ['memory.clock', 'decision.second_clock']; a service takes one "
               "active provider (R3.2)")
    with pytest.raises(ValueError) as refused:
        validate_config(value)
    assert str(refused.value) == message
    assert calls == ['validate'] and plugins.HOST.activations() == ()  # refused after the validators, before any apply
    composed = copy.deepcopy(value)
    plugins.compose(composed)
    assert plugins.snapshot(composed)['services']['memory.clock']['active'] == ['memory.clock', 'decision.second_clock']
    with pytest.raises(ValueError, match='service memory.clock has 2 active providers'):
        plugins.activate(composed)
    assert 'apply' not in calls and plugins.HOST.activations() == ()
    # either alone composes, and so does the second one registered but off
    assert validate_config(with_rows(review_cfg, {'id': 'decision.second_clock'}))['plugins']['composed'] == ['decision.second_clock']
    validate_config(with_rows(review_cfg, {'id': 'memory.clock'}, {'id': 'decision.second_clock', 'disabled': True}))


# Secrets

def test_secrets_are_omitted(config, monkeypatch, tmp_path):
    stub_package(monkeypatch, tmp_path)
    secret = {'url': 'ws://x', 'api_key': 'sk-SECRET-ONE', 'token': 'tok-SECRET-TWO',
              'headers': {'Authorization': 'Bearer SECRET-THREE', 'Accept': 'json'}, 'logins': [{'password': 'SECRET-FOUR'}]}
    for value in (with_rows(config, {'id': 'backend.stub', 'config': secret}),
                  {**copy.deepcopy(config), 'backend': {'plugin': 'stub', **secret}}):
        snapshot = plugins.explain(value)
        text = dumps(snapshot)
        assert 'SECRET' not in text
        row = by_id(snapshot)['backend.stub']['config']
        assert row['api_key'] == row['token'] == row['headers']['Authorization'] == row['logins'][0]['password'] == REDACTED
        assert row['url'] == 'ws://x' and row['headers']['Accept'] == 'json'


# The command line

def test_an_invalid_configuration_fails_explain_with_the_validate_error(review_cfg, tmp_path, capsys):
    bad = with_rows(review_cfg, {'id': 'nope'})
    with pytest.raises(ValueError) as refused:
        validate_config(bad)
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(bad), encoding='utf-8')
    assert main(['explain', str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == '' and err == f'ValueError: {refused.value}\n' and str(refused.value) == 'unknown plugin nope'
    good = tmp_path / 'good.json'
    good.write_text(json.dumps(with_rows(review_cfg, TRUTH)), encoding='utf-8')
    assert main(['explain', str(good)]) == 0
    out, err = capsys.readouterr()
    assert err == '' and out == dumps(plugins.explain(with_rows(review_cfg, TRUTH)))


def test_the_module_runs_as_a_command(review_cfg, tmp_path):
    path = tmp_path / 'cfg.json'
    path.write_text(json.dumps(with_rows(review_cfg, TRUTH)), encoding='utf-8')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}
    done = subprocess.run([sys.executable, '-m', 'oeh_policy.plugins', 'explain', str(path)], capture_output=True, text=True,
                          env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)['configuration_sha256'] == digest(validate_config(with_rows(review_cfg, TRUTH)))


# G3: frozen, then reloaded

def test_a_frozen_configuration_explains_the_same_after_reload(review_cfg):
    value = with_rows(review_cfg, TRUTH, {'id': 'memory.clock'})
    frozen = json.loads(json.dumps(validate_config(value)))
    assert dumps(plugins.explain(frozen)) == dumps(plugins.explain(value))
    assert plugins.explain(frozen)['configuration_sha256'] == digest(frozen)


# G6 + G7: a real composition, explained; an activation leaves nothing behind

def test_a_wallx_composition_explains_and_the_snapshot_survives_a_dispose(rescue_cfg, clean_registry):
    before = [plugin.id for plugin in registry.plugins()]
    value = with_rows(rescue_cfg, {**TRUTH, 'config': {'objects': ['cup'], 'scene': True}}, WALLX, LOCATE,
                      {'id': 'memory.clock', 'config': {}}, {'id': 'memory.store', 'config': None})
    snapshot = plugins.explain(value)
    rows = by_id(snapshot)
    assert snapshot['composed'] == ['backend.wallx', 'memory.clock', 'memory.store', 'perception.locate', 'truth.sim_probe']
    # active: the composed rows, and the transport row review.teacher.api selects (validate_review writes the default
    # transport into the block; a transport row is active by the flat key, composed or not, E1/E2), and the frozen contract's
    # prompt sections (E6, active always), the tool steps (E7, active always) and the view rows (F8-F11, active always)
    assert {plugin for plugin, row in rows.items() if row['active']} == set(snapshot['composed']) | {
        'decision.transport.openai_responses', 'decision.prompt.llm_contract', *TOOL_STEPS, *VIEWS}
    assert snapshot['services']['decision.transport']['active'] == ['decision.transport.openai_responses']
    assert rows['backend.wallx']['lowered_to'] == ['backend'] and rows['perception.locate']['lowered_to'] == ['review.rescue_skills.locate']
    assert snapshot['services']['policy.backend']['active'] == ['backend.wallx']
    assert snapshot['services']['scene.locate']['active'] == ['perception.locate']
    assert snapshot['missing_injects'] == [] and isinstance(snapshot['plugins_sha256'], str)
    cfg = validate_config(value)
    activation = plugins.activate(cfg)
    assert dumps(plugins.explain(value)) == dumps(snapshot)  # an activation changes nothing the snapshot reads
    activation.dispose()
    assert activation.registrations() == NOTHING and plugins.HOST.activations() == ()
    assert dumps(plugins.explain(value)) == dumps(snapshot)  # the discovered WallX row comes back for the snapshot too
    assert plugins.HOST.activations() == ()
    assert set(before) <= {plugin.id for plugin in registry.plugins()}
