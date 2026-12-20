"""Plugin `memory.store` (L6, F2): Service Definition `memory.store_service`, Provider `memory.store`, row `memory.store`.
Gates G1, G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md."""
import ast
import copy
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.memory import action_history, episode_memory, records, state_registry, store, store_service
from oeh_policy.plugins import registry
from oeh_plugins import Host, Manifest
from test_review_mode import review_config

ROW = {'id': 'memory.store'}
PACKAGE = Path(oeh_policy.__file__).parent


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def test_the_row_is_registered_and_provides_the_service():
    row = plugins.HOST.manifest('memory.store')
    assert row.provide == ('memory.store',) and row.kind == 'method' and row.inject == ()
    assert [p.id for p in plugins.providers('memory.store')] == ['memory.store']
    assert any(m.id == 'memory.store' for m in registry.BUILTIN)
    assert store_service.check_provider(plugins.HOST.module(row)) is store


# G1: no row, no change
def test_without_the_row_the_configuration_is_untouched_and_the_service_is_inactive(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert not plugins.active(cfg, 'memory.store') and plugins.service(cfg, 'memory.store') is None
    other = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': []}})
    assert other['plugins'] == {'rows': [], 'composed': []} and not plugins.active(other, 'memory.store')


def test_the_row_adds_only_its_record_to_the_configuration(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': ['memory.store']}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.active(rowed, 'memory.store') and plugins.service(rowed, 'memory.store') is store


def test_the_two_memory_rows_compose_side_by_side(review_cfg):
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clock'}, ROW]}})
    assert both['plugins']['composed'] == ['memory.clock', 'memory.store']


# G3
def test_a_frozen_composition_with_the_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# G4
STORE_MODULES = {'oeh_policy.memory.records', 'oeh_policy.memory.episode_memory', 'oeh_policy.memory.action_history',
                 'oeh_policy.memory.state_registry'}
STORE_FILES = {'memory/records.py', 'memory/episode_memory.py', 'memory/action_history.py', 'memory/state_registry.py',
               'memory/store.py'}
# (file relative to the package, imported module, name) -> why it stays and which layer removes it
ALLOWED = {
    ('runtime.py', 'oeh_policy.memory.episode_memory', 'EpisodeMemory'): 'runtime.py frozen until lane G',
    ('context/offline_check.py', 'oeh_policy.memory.episode_memory', 'EpisodeMemory'): 'offline replay tool of the context lane; moves with the F-context PRs',
    ('memory/task_desc.py', 'oeh_policy.memory.records', 'RecordStore'): 'memory sibling: TaskDesc is a RecordStore not yet in the locked API; joins memory.store in a later PR',
}
DEFINITION_ONLY = {'oeh_policy.memory.store_service'}


def _imports(path, module_name):
    """Every import of the store modules in a file: (module, name), relative imports resolved against `module_name`."""
    found = set()
    parts = module_name.split('.')
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            for alias in node.names:
                if module in STORE_MODULES:
                    found.add((module, alias.name))
                elif f'{module}.{alias.name}' in STORE_MODULES:
                    found.add((f'{module}.{alias.name}', '*'))
        elif isinstance(node, ast.Import):
            found |= {(alias.name, '*') for alias in node.names if alias.name in STORE_MODULES}
    return found


def test_importers_of_the_store_modules_are_the_listed_ones():
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel in STORE_FILES:
            continue
        module_name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        found |= {(rel, *item) for item in _imports(path, module_name)}
    assert found == set(ALLOWED), sorted(found ^ set(ALLOWED))
    assert all(ALLOWED.values())  # every entry carries its reason and the lane that removes it


def test_teacher_py_imports_no_store_module():
    # teacher.py is a lock file held for lane E: the whitelist for it is empty because it has no such import today
    assert not any(rel == 'teacher.py' for rel, *_ in ALLOWED)
    assert not _imports(PACKAGE / 'teacher.py', 'oeh_policy.teacher')


def test_the_eval_package_does_not_import_the_store_modules():
    root = PACKAGE.parents[1] / 'oeh-eval' / 'oeh_eval'
    if not root.is_dir():
        pytest.skip('oeh-eval is not in this checkout')
    found = {(p.name, *i) for p in sorted(root.rglob('*.py'))
             for i in _imports(p, 'oeh_eval.' + p.relative_to(root).with_suffix('').as_posix().replace('/', '.'))}
    assert not found, found


def test_the_definition_imports_nothing_of_the_package():
    nodes = [n for n in ast.walk(ast.parse((PACKAGE / 'memory/store_service.py').read_text())) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert nodes == []


# G5
def test_an_unknown_row_is_refused_before_start(review_cfg):
    with pytest.raises(ValueError, match='unknown plugin memory.stores'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.stores'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(review_cfg):
    # refused by the row's config_schema (registry.NO_CONFIG) before any validator: the host names the row and the key
    with pytest.raises(ValueError, match=r'plugin memory\.store: config/dir: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.store', 'config': {'dir': 'x'}}]}})
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.store', 'config': {}}]}})
    off = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.store', 'disabled': True}]}})
    assert off['plugins']['composed'] == [] and not plugins.active(off, 'memory.store')


def test_the_same_row_twice_composes_once_and_the_last_one_is_validated(review_cfg):
    twice = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW, ROW]}})
    assert twice['plugins']['composed'] == ['memory.store']
    with pytest.raises(ValueError, match=r'plugin memory\.store: config/x: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW, {'id': 'memory.store', 'config': {'x': 1}}]}})


def test_a_consumer_of_the_service_without_an_active_provider_is_refused_before_start():
    consumer = Manifest('memory.consumer', 'builtins', package='', inject=('memory.store',), enabled='bool', validate=None)
    host = Host('oeh_policy', plugins.EVENTS, lambda: (consumer, plugins.HOST.manifest('memory.store')))
    with pytest.raises(ValueError, match=r"plugin memory.consumer needs \['memory.store'\]"):
        host.check({'plugins': {'composed': []}})
    host.check({'plugins': {'composed': ['memory.store']}})


def test_a_provider_lacking_part_of_the_locked_api_is_refused():
    broken = type('Broken', (), {k: None for k in store_service.LIFECYCLE + store_service.PROVIDER_API if k != 'EpisodeMemory'})
    broken.ACTION_STAGES, broken.DECISION_SCHEMA = store_service.ACTION_STAGES, store_service.DECISION_SCHEMA
    broken.MEMORY_FIELDS = store_service.MEMORY_FIELDS
    with pytest.raises(ValueError, match=r"missing \['EpisodeMemory'\]"):
        store_service.check_provider(broken)
    other = type('Other', (), {**vars(broken), 'EpisodeMemory': None, 'DECISION_SCHEMA': 'oeh.memory.decision.v2'})
    with pytest.raises(ValueError, match='disagrees'):
        store_service.check_provider(other)


# G6: the host loads a frozen configuration; the bytes the stores write and read are those of the direct path
def _drive(module, directory):
    memory = module.EpisodeMemory(directory)
    packet = {'request_id': 'r1', 'observation_id': 'o1', 'sim_time_s': .04, 'instruction': 'stack', 'native_step': 3,
              'images': ['bytes'], 'spatial_context': {}, 'scene_frame': {'frame_id': 'f', 'sim_time': .04, 'pose': [1]}}
    memory.observe(packet, {'state': {'left_ee_pose': [1, 2, 3], 'private_simulator_truth': 42}})
    for stage in sorted(module.ACTION_STAGES):
        memory.action_history.record(stage, request_id='r1', time_s=.08, note=stage, value=[1, 2])
    with pytest.raises(ValueError, match='unknown action history stage'):
        memory.action_history.record('guess', request_id='r1')
    out = {'files': {p.name: p.read_bytes().decode() for p in sorted(Path(directory).iterdir())},
           'state': memory.query('state_registry'), 'history': memory.query('action_history', stage='receipt'),
           'task': memory.query('task_desc'), 'snapshot': memory.state_registry.read_snapshot()}
    store_ = module.RecordStore()
    store_.append({'a': 1}, time_s=1.0)
    out['plain'] = store_.query()
    return json.dumps(out, sort_keys=True, ensure_ascii=False)


def test_model_visible_store_bytes_are_the_same_through_the_host_as_through_the_direct_imports(review_cfg, tmp_path):
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})))
    cfg = validate_config(json.loads(frozen.read_text()))
    served = plugins.service(cfg, 'memory.store')
    assert served is store
    for name, direct in (('RecordStore', records.RecordStore), ('ActionHistory', action_history.ActionHistory),
                         ('StateRegistry', state_registry.StateRegistry), ('EpisodeMemory', episode_memory.EpisodeMemory)):
        assert getattr(served, name) is direct
    direct = type('Direct', (), {'EpisodeMemory': episode_memory.EpisodeMemory, 'RecordStore': records.RecordStore,
                                 'ACTION_STAGES': action_history.ActionHistory.STAGES})
    assert _drive(served, tmp_path / 'a') == _drive(direct, tmp_path / 'b')
    # the vocabulary is the one the implementations ran before the definition owned it
    assert store_service.ACTION_STAGES == {'candidate', 'admitted', 'receipt', 'interrupted', 'operation'}
    assert store_service.DECISION_SCHEMA == 'oeh.memory.decision.v1'
    assert store_service.MEMORY_FIELDS == {'spatial_context', 'semantic_context', 'state_context', 'images', 'scene_frame'}
    assert state_registry.MEMORY_FIELDS == store_service.MEMORY_FIELDS
    snap = json.loads((tmp_path / 'a' / 'state-registry.jsonl').read_text().splitlines()[0])
    assert snap['decision_snapshot_schema'] == 'oeh.memory.decision.v1' and 'images' not in snap['framework']
    assert snap['machine_state'] == {'left_ee_pose': [1, 2, 3]} and snap['time_s'] == .04 and snap['sequence'] == 0


def test_the_row_has_an_identity_of_its_own_and_only_with_the_plugins_key(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    bare = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': []}})
    assert 'plugins' not in plain and len(plugins.identity(rowed)) == 64
    assert plugins.identity(rowed) != plugins.identity(bare) and digest(rowed) != digest(plain)


def test_memory_migration_takes_the_clock_through_its_provider_module():
    from oeh_policy.memory import clock, memory_migration, memory_time
    assert memory_migration.validate_clock is clock.validate_clock is memory_time.validate_clock
    assert memory_migration.TIME_DOMAIN == memory_time.TIME_DOMAIN


# G7: activate the frozen composition, dispose it, and no registration of the row remains
def test_disposing_the_activation_leaves_no_registration_of_the_row(review_cfg):
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clock'}, ROW]}})
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'memory.store' in held['plugins'] and 'memory.clock' in held['plugins']
    assert held['services']['memory.store'] == ['memory.store'] and activation.service('memory.store') is store
    assert plugins.HOST.activations() == (activation,)
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']
    # the Provider module is plain code: disposing the row does not unimport or alter the classes
    assert store.EpisodeMemory is episode_memory.EpisodeMemory


# G8
def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'memory' / 'README.md').read_text(encoding='utf-8')
    assert '## memory.store' in text
    section = text.split('## memory.store', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
