"""Composing plugins (decoupling charter step 3): rows lower to flat keys, the truth whitelist, the shared scene service, the
identity key. A configuration without `plugins` is untouched: gate 1."""
import copy
import json
from types import SimpleNamespace

import pytest

from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.plugins import registry
from oeh_policy.plugins.bundles import SWITCHES
from test_backend_plugins import stub_backend
from test_review_mode import review_config


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def truth_row(objects=('cup',), **more):
    return {'id': 'truth.sim_probe', 'config': {'objects': list(objects), **more}}


def test_without_plugins_the_configuration_is_untouched(config):
    before = json.dumps(config, sort_keys=True)
    cfg = validate_config(config)
    assert 'plugins' not in cfg and json.dumps(config, sort_keys=True) == before


def test_every_switch_is_a_registered_plugin_of_its_kind():
    kinds = {plugin.id: plugin.kind for plugin in registry.plugins()}
    assert set(SWITCHES) <= set(kinds)
    assert {kinds[plugin] for plugin in SWITCHES} == {'truth', 'perception'}
    providers = {plugin.id for plugin in plugins.providers(registry.SCENE)}
    assert providers == {'truth.sim_probe', 'perception.pose_provider'}
    assert {plugin.kind for plugin in plugins.providers(registry.SCENE)} == {'truth', 'perception'}


def test_a_truth_row_lowers_to_review_sim_truth_and_composes_the_same_hash_as_the_flat_key(review_cfg):
    by_key = validate_config({**copy.deepcopy(review_cfg), 'review': {**review_cfg['review'], 'sim_truth': {'objects': ['cup']}}})
    by_row = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [truth_row()]}})
    assert by_row['review']['sim_truth'] == by_key['review']['sim_truth'] == {'objects': ['cup']}
    assert by_row['plugins'] == {'rows': [truth_row()], 'composed': ['truth.sim_probe']}
    assert plugins.active(by_row, 'truth.sim_probe') and not plugins.active(by_key, 'perception.pose_provider')
    # the flat key alone records no composition: its hash is the one it always had
    assert 'plugins' not in by_key


def test_a_frozen_composition_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [truth_row()]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


def test_a_part_set_both_ways_is_refused(review_cfg):
    with pytest.raises(ValueError, match='belongs to plugin truth.sim_probe'):
        validate_config({**copy.deepcopy(review_cfg), 'review': {**review_cfg['review'], 'sim_truth': {'objects': ['cup']}},
                         'plugins': {'rows': [truth_row()]}})
    with pytest.raises(ValueError, match='needs a config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'truth.sim_probe'}]}})
    with pytest.raises(ValueError, match='unknown plugin nope'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'nope'}]}})
    with pytest.raises(ValueError, match='plugins takes'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'extra': 1}})


def test_an_evaluation_profile_admits_no_truth_by_row_bundle_or_flat_key(review_cfg, monkeypatch):
    with pytest.raises(ValueError, match='admits no truth plugin'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'profile': 'evaluation', 'rows': [truth_row()]}})
    with pytest.raises(ValueError, match='admits no review.sim_truth'):
        validate_config({**copy.deepcopy(review_cfg), 'review': {**review_cfg['review'], 'sim_truth': {'objects': ['cup']}},
                         'plugins': {'profile': 'evaluation'}})
    monkeypatch.setitem(plugins.bundles.BUNDLES, 'dev-truth', ({'id': 'truth.sim_probe', 'config': {'objects': ['cup']}},))
    with pytest.raises(ValueError, match='admits no bundle dev-truth'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'profile': 'evaluation', 'bundles': ['dev-truth']}})
    # the same bundle composes under development, and a disabled row is not a truth row
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'bundles': ['dev-truth']}})
    assert cfg['review']['sim_truth'] == {'objects': ['cup']}
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'profile': 'evaluation', 'rows': [{'id': 'truth.sim_probe', 'disabled': True}]}})
    assert cfg['plugins']['composed'] == [] and 'sim_truth' not in cfg['review']
    with pytest.raises(ValueError, match='plugins.profile is one of'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'profile': 'prod'}})


def test_an_active_truth_plugin_is_refused_whatever_lowered_it(review_cfg, monkeypatch):
    # The last check is by kind on the active rows: a validator that re-adds review.sim_truth after compose is caught too.
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'profile': 'evaluation'}})
    cfg['review']['sim_truth'] = {'objects': ['cup']}
    with pytest.raises(ValueError, match='truth.sim_probe is active'):
        plugins.check_profile(cfg)


def test_a_backend_row_lowers_to_the_backend_block(config, monkeypatch):
    stub_backend(monkeypatch)
    cfg = validate_config({**config, 'plugins': {'rows': [{'id': 'backend.stub', 'config': {'url': 'ws://x'}}]}})
    assert cfg['backend'] == {'plugin': 'stub', 'url': 'ws://x'} and cfg['plugins']['composed'] == ['backend.stub']
    # backend.plugin is the formal key (charter §9.3.3): the same configuration written that way composes nothing
    direct = validate_config({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}})
    assert direct['backend'] == cfg['backend'] and 'plugins' not in direct
    with pytest.raises(ValueError, match='belongs to plugin backend.stub'):
        validate_config({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'},
                         'plugins': {'rows': [{'id': 'backend.stub', 'config': {'url': 'ws://x'}}]}})
    with pytest.raises(ValueError, match='compose one backend'):
        validate_config({**config, 'plugins': {'rows': [{'id': 'backend.stub', 'config': {'url': 'ws://x'}}, {'id': 'backend.openwam'}]}})
    with pytest.raises(ValueError, match='without `plugin`'):
        validate_config({**config, 'plugins': {'rows': [{'id': 'backend.stub', 'config': {'plugin': 'stub', 'url': 'ws://x'}}]}})


def test_plugins_sha256_exists_only_with_a_plugins_key(review_cfg, monkeypatch, tmp_path):
    from oeh_policy import runtime as runtime_module
    recorded = {}

    class Runtime(runtime_module.Runtime):
        def __init__(self, cfg):  # the identity block alone
            self.cfg = cfg
            self.identity = {}
            if 'plugins' in self.cfg:
                self.identity['plugins_sha256'] = plugins.identity(self.cfg)

    assert 'plugins_sha256' not in Runtime(validate_config(copy.deepcopy(review_cfg))).identity
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [truth_row()]}})
    first = Runtime(cfg).identity['plugins_sha256']
    assert len(first) == 64 and first == Runtime(cfg).identity['plugins_sha256']
    other = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [truth_row(objects=('cup', 'lid'))]}})
    assert Runtime(other).identity['plugins_sha256'] != first


def test_the_gateway_builds_the_truth_probe_through_the_host(review_cfg, tmp_path, monkeypatch):
    from oeh_policy import deploy, sim_truth
    frozen = tmp_path / 'frozen.json'
    environ = {'OEH_POLICY_CONFIG': str(frozen)}
    log = SimpleNamespace(entries=[], append=lambda name, row: log.entries.append((name, row)))
    frozen.write_text(json.dumps(validate_config(copy.deepcopy(review_cfg))))
    assert deploy.sim_truth_spec(environ) is None and deploy.sim_truth_probe(None, log, environ) is None
    frozen.write_text(json.dumps(validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [truth_row()]}})))
    assert deploy.sim_truth_spec(environ) == {'objects': ['cup']}
    built = []
    monkeypatch.setattr(sim_truth, 'probe', lambda env, spec: built.append((env, spec)) or SimpleNamespace(describe=lambda: {'ok': 1}))
    assert deploy.sim_truth_probe('env', log, environ).describe() == {'ok': 1}
    assert built == [('env', {'objects': ['cup']})] and log.entries == [('sim_truth_probe', {'spec': {'objects': ['cup']}, 'ok': 1})]
    # a perception provider of the same service builds no truth probe
    assert deploy.truth_row({'review': {'rescue_skills': {'pose_provider': 'perception'}}}) is None


# Host files build a provider through the host: no direct import of a provider's module. Consumers of what a provider
# produced (the trigger evaluation and the tool-centre geometry in sim_truth) are listed, with the file that imports them.
PROVIDER_MODULES = {'oeh_policy.sim_truth', 'oeh_policy.rescue_locate', 'oeh_policy.perception.pose_provider', 'oeh_policy.perception.providers',
                    'oeh_policy.perception.locate', 'oeh_policy.perception.locate_ttt', 'oeh_policy.perception.locate_pour',
                    'oeh_policy.perception.locate_garment', 'oeh_policy.perception.locate_block',
                    'oeh_policy.perception.locate_store', 'oeh_policy.perception.locate_fasten',
                    'oeh_policy.perception.locate_digit', 'oeh_policy.perception.locate_arrange',
                    'oeh_policy.perception.locate_hang', 'oeh_policy.perception.stmem_evidence', 'oeh_policy.memory.spatial'}
HOST_FILES = ('deploy.py', 'contracts.py', 'runtime.py', 'model.py', 'review.py', 'teacher.py')
ALLOWED = {('runtime.py', 'oeh_policy.rescue_locate', 'prime_once')}  # the perception locate's first look, at the packet; a seam of step 4


def test_host_files_build_providers_through_the_host():
    import ast
    from pathlib import Path
    import oeh_policy
    package = Path(oeh_policy.__file__).parent
    found = set()
    for name in HOST_FILES:
        for node in ast.walk(ast.parse((package / name).read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.level:
                module = 'oeh_policy.' + (node.module or '')
                if module in PROVIDER_MODULES:
                    found |= {(name, module, alias.name) for alias in node.names}
    assert found == ALLOWED
