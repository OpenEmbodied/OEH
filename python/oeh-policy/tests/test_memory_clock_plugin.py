"""Plugin `memory.clock` (L6, F1): Service Definition `memory.clock_service`, Provider `memory.clock`, row `memory.clock`.
Gates G1, G3, G4, G5, G6, G8 of docs/plugin-gates.md; G7 waits for the host's dispose (A1)."""
import ast
import copy
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.memory import clock, clock_service, event_tree_time, memory_time
from oeh_policy.plugins import registry
from oeh_plugins import Host, Manifest
from test_event_tree import event
from test_event_tree_time import apply, history, new
from test_review_mode import review_config

ROW = {'id': 'memory.clock'}
PACKAGE = Path(oeh_policy.__file__).parent


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def test_the_row_is_registered_and_provides_the_service():
    row = plugins.HOST.manifest('memory.clock')
    assert row.provide == ('memory.clock',) and row.kind == 'method' and row.inject == ()
    assert [p.id for p in plugins.providers('memory.clock')] == ['memory.clock']
    assert row in registry.BUILTIN  # append-only: later rows follow it
    assert clock_service.check_provider(plugins.HOST.module(row)) is clock


# G1: no row, no change
def test_without_the_row_the_configuration_is_untouched_and_the_service_is_inactive(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert not plugins.active(cfg, 'memory.clock') and plugins.service(cfg, 'memory.clock') is None
    # another composition (not naming the row) leaves the row off too
    other = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': []}})
    assert other['plugins'] == {'rows': [], 'composed': []} and not plugins.active(other, 'memory.clock')


# G2 (local half): the row lowers to no flat key, so the flat configuration is the one without the row
def test_the_row_adds_only_its_record_to_the_configuration(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': ['memory.clock']}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.active(rowed, 'memory.clock') and plugins.service(rowed, 'memory.clock') is clock


# G3
def test_a_frozen_composition_with_the_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# G4
MEMORY_TIME = {'oeh_policy.memory.memory_time', 'oeh_policy.memory.event_tree_time'}
# (file relative to the package, imported module, name) -> why it stays and which layer removes it
ALLOWED = {
    ('runtime.py', 'oeh_policy.memory.memory_time', 'EpisodeClock'): 'runtime.py frozen until lane G',
    ('robodojo_clock.py', 'oeh_policy.memory.memory_time', 'CLOCK_SCHEMA'): 'RoboDojo clock sampler (L1 side); moves with the bench lane (B8)',
    ('robodojo_clock.py', 'oeh_policy.memory.memory_time', 'validate_clock'): 'RoboDojo clock sampler (L1 side); moves with the bench lane (B8)',
    ('event_tree_steps.py', 'oeh_policy.memory.event_tree_time', 'begin'): 'task-tree step helpers, a memory sibling at the package root; moves with F4 (memory.tasktree)',
    ('event_tree_steps.py', 'oeh_policy.memory.event_tree_time', 'finish'): 'same',
    ('event_tree_steps.py', 'oeh_policy.memory.event_tree_time', 'interval'): 'same',
    ('event_tree_steps.py', 'oeh_policy.memory.event_tree_time', 'leaf_history'): 'same',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'TIME_DOMAIN'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'seconds'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'source_time'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'interval'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'begin'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'finish'): 'memory sibling (memory.tasktree, F4)',
    ('memory/task_tree.py', 'oeh_policy.memory.event_tree_time', 'leaf_history'): 'memory sibling (memory.tasktree, F4)',
    ('memory/stmem.py', 'oeh_policy.memory.memory_time', 'seconds'): 'memory sibling (memory.spatial, F5)',
    ('memory/stmem_frames.py', 'oeh_policy.memory.memory_time', 'TIME_DOMAIN'): 'memory sibling (memory.spatial, F5)',
    ('memory/stmem_frames.py', 'oeh_policy.memory.memory_time', 'seconds'): 'memory sibling (memory.spatial, F5)',
    ('memory/spatial_service.py', 'oeh_policy.memory.memory_time', 'seconds'): 'memory sibling (memory.spatial, F5)',
}
# An oeh_eval Consumer cannot be listed by a policy test file's package walk; see ALLOWED_EVAL.
ALLOWED_EVAL = {('oeh_eval/direct_bridge.py', 'oeh_policy.memory.memory_time', 'validate_clock'): 'runtime-adjacent deploy instrumentation; moves with the bench lane (B8)'}
DEFINITION_ONLY = {'oeh_policy.memory.clock_service'}


def _imports(path, module_name):
    """Every import of the Provider modules in a file: (module, name), relative imports resolved against `module_name`."""
    found = set()
    parts = module_name.split('.')
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            for alias in node.names:
                target = module if module in MEMORY_TIME else f'{module}.{alias.name}'
                if target in MEMORY_TIME:
                    found.add((target, alias.name if module in MEMORY_TIME else '*'))
                elif module == 'oeh_policy' and alias.name in {'memory_time', 'event_tree_time'}:
                    found.add((f'oeh_policy.memory.{alias.name}', '*'))  # the root shim is the same module
        elif isinstance(node, ast.Import):
            found |= {(alias.name, '*') for alias in node.names if alias.name in MEMORY_TIME}
    return found


def test_importers_of_the_time_modules_are_the_listed_ones():
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel in {'memory/memory_time.py', 'memory/event_tree_time.py', 'memory/clock.py', 'memory_time.py', 'event_tree_time.py'}:
            continue
        module_name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        found |= {(rel, *item) for item in _imports(path, module_name)}
    assert found == set(ALLOWED), sorted(found ^ set(ALLOWED))
    assert all(ALLOWED.values())  # every entry carries its reason and the lane that removes it


def test_eval_importers_of_the_time_modules_are_the_listed_ones():
    root = PACKAGE.parents[1] / 'oeh-eval' / 'oeh_eval'
    if not root.is_dir():
        pytest.skip('oeh-eval is not in this checkout')
    found = set()
    for path in sorted(root.rglob('*.py')):
        rel = 'oeh_eval/' + path.relative_to(root).as_posix()
        text = path.read_text(encoding='utf-8')
        if 'memory_time' not in text and 'event_tree_time' not in text:
            continue
        found |= {(rel, *item) for item in _imports(path, 'oeh_eval.' + path.relative_to(root).with_suffix('').as_posix().replace('/', '.'))}
    assert found == set(ALLOWED_EVAL), sorted(found ^ set(ALLOWED_EVAL))


def test_the_provider_modules_import_no_other_provider():
    for name, forbidden in (('memory/memory_time.py', ('event_tree_time', 'task_tree', 'stmem')), ('memory/event_tree_time.py', ('task_tree', 'stmem'))):
        imported = {n for node in ast.walk(ast.parse((PACKAGE / name).read_text())) if isinstance(node, ast.ImportFrom)
                    for n in [node.module or ''] + [a.name for a in node.names]}
        assert not any(part in imp for imp in imported for part in forbidden), (name, imported)
    # the definition imports nothing of the package
    nodes = [n for n in ast.walk(ast.parse((PACKAGE / 'memory/clock_service.py').read_text())) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert nodes == []


# G5
def test_an_unknown_row_is_refused_before_start(review_cfg):
    with pytest.raises(ValueError, match='unknown plugin memory.clocks'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clocks'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(review_cfg):
    # refused by the row's config_schema (registry.NO_CONFIG) before any validator: the host names the row and the key
    with pytest.raises(ValueError, match=r'plugin memory\.clock: config/tick: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clock', 'config': {'tick': 1}}]}})
    # an empty config and a disabled row are fine
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clock', 'config': {}}]}})
    off = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'memory.clock', 'disabled': True}]}})
    assert off['plugins']['composed'] == [] and not plugins.active(off, 'memory.clock')


def test_a_consumer_of_the_service_without_an_active_provider_is_refused_before_start():
    consumer = Manifest('memory.consumer', 'builtins', package='', inject=('memory.clock',), enabled='bool', validate=None)
    host = Host('oeh_policy', plugins.EVENTS, lambda: (consumer, plugins.HOST.manifest('memory.clock')))
    with pytest.raises(ValueError, match=r"plugin memory.consumer needs \['memory.clock'\]"):
        host.check({'plugins': {'composed': []}})
    host.check({'plugins': {'composed': ['memory.clock']}})


def test_a_provider_lacking_part_of_the_locked_api_is_refused():
    broken = type('Broken', (), {k: None for k in clock_service.LIFECYCLE + clock_service.PROVIDER_API if k != 'leaf_history'})
    broken.TIME_DOMAIN, broken.CLOCK_SCHEMA = clock_service.TIME_DOMAIN, clock_service.CLOCK_SCHEMA
    with pytest.raises(ValueError, match=r"missing \['leaf_history'\]"):
        clock_service.check_provider(broken)
    other = type('Other', (), {**vars(broken), 'leaf_history': None, 'TIME_DOMAIN': 'wall_clock_seconds'})
    with pytest.raises(ValueError, match='disagrees'):
        clock_service.check_provider(other)


# G6: the host loads a frozen configuration; the model-visible time bytes are those of the direct path
def _tree_bytes(module, tmp_path):
    tree = new(tmp_path)
    apply(tree, .004, event('first'))
    apply(tree, .008, event('second'))
    node = {'start_time_s': None, 'end_time_s': None, 'interval_state': 'pending'}
    module.begin(node, .5)
    module.finish(node, 1.25)
    queried = module.leaf_history(tree, 0, 10)
    assert queried == history(tree, 0, 10)
    return json.dumps({'history': queried, 'context': tree.context(full=True), 'node': node,
                       'domain': module.TIME_DOMAIN, 'schema': module.CLOCK_SCHEMA}, sort_keys=True, ensure_ascii=False)


def test_model_visible_time_bytes_are_the_same_through_the_host_as_through_the_direct_imports(review_cfg, tmp_path):
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})))
    cfg = validate_config(json.loads(frozen.read_text()))
    served = plugins.service(cfg, 'memory.clock')
    assert served is clock
    for name in clock_service.CLOCK_API:
        assert getattr(served, name) is getattr(memory_time, name)
    for name in clock_service.INTERVAL_API:
        assert getattr(served, name) is getattr(event_tree_time, name)
    direct = type('Direct', (), {k: getattr(memory_time, k, None) or getattr(event_tree_time, k) for k in clock_service.PROVIDER_API})
    assert _tree_bytes(served, tmp_path / 'a') == _tree_bytes(direct, tmp_path / 'b')
    # the stamps themselves: timestamp fields, the clock record and its wire bytes
    stamp = {'schema': 'oeh.simulation-clock.v1', 'source': 'robodojo.physics_counter', 'epoch': 'e', 'origin_tick': 500,
             'physics_tick': 750, 'physics_dt_s': .004, 'sim_time_s': 1.0}
    assert served.validate_clock(stamp) == memory_time.validate_clock(stamp)
    box = served.EpisodeClock(tmp_path / 'c', 'ep')
    box.accept({**stamp, 'physics_tick': 500, 'sim_time_s': 0.0})
    assert box.accept(stamp) == 1.0 and (tmp_path / 'c' / 'memory-clock.json').read_text() == json.dumps(
        {'episode_id': 'ep', 'clock': stamp}, allow_nan=False)
    assert clock_service.TIME_DOMAIN == 'episode_simulation_seconds' and clock_service.CLOCK_SCHEMA == 'oeh.simulation-clock.v1'


def test_the_row_has_an_identity_of_its_own_and_only_with_the_plugins_key(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    bare = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': []}})
    assert 'plugins' not in plain and len(plugins.identity(rowed)) == 64
    assert plugins.identity(rowed) != plugins.identity(bare) and digest(rowed) != digest(plain)


# G8
def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'memory' / 'README.md').read_text(encoding='utf-8')
    assert '## memory.clock' in text
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in text, heading
