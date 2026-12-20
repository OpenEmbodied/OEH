"""Host addition A4: the generated plugin module graph and decision.transport table, and their freshness check
(docs/plugin-protocol.md §12 A4, R1.3, R1.4, R13.4).

scripts/plugins/gen-plugin-graph.py writes scripts/plugins/plugin-graph.json, docs/plugin-graph.md and
crates/oeh-proto/generated/decision-transports.json from the tree; `--check` exits 1 and names each stale file. CI runs
`--check` in the eval job, and this suite runs it too.
The committed files must be what the code generates (fresh), the same bytes on every run and hash seed (deterministic),
list every registered manifest once (BUILTIN, the repository's entry points, oeh_eval's benchmark rows), go stale when a
manifest changes, refuse a cycle among Service Definition modules, and carry decision.transport's vocabulary and
capabilities as the definition reads them. The Rust twin compiles that table in (oeh-proto, include_str!; A4b) and tests it
itself, so no Python test reads Rust source any more; the shared fixture both sides test is in
test_decision_transport_fixtures.py.
"""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from oeh_plugins import Host, Manifest
from oeh_policy import plugins
from oeh_policy.decision import transport_service
from oeh_policy.plugins import registry

ROOT = Path(__file__).parents[3]
SCRIPT = ROOT / 'scripts' / 'plugins' / 'gen-plugin-graph.py'
_spec = importlib.util.spec_from_file_location('gen_plugin_graph', SCRIPT)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def committed(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def test_the_committed_graph_is_fresh():
    assert gen.stale(ROOT, gen.generate(ROOT)) == [], f'run python3 {gen.GENERATOR} and commit'


@pytest.mark.parametrize('seed', ['0', '1'])
def test_the_check_command_passes_on_the_tree_whatever_the_hash_seed(seed):
    env = {**os.environ, 'PYTHONHASHSEED': seed}
    done = subprocess.run([sys.executable, str(SCRIPT), '--check'], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == f'fresh: {", ".join(gen.OUTPUTS)}\n'


def test_generation_is_deterministic():
    first, second = gen.generate(ROOT), gen.generate(ROOT)
    assert first == second
    assert sorted(first) == sorted(gen.OUTPUTS)
    for path in (gen.GRAPH_JSON, gen.TRANSPORTS_JSON):
        assert gen.dumps(json.loads(first[path])) == first[path]  # canonical: sorted keys, one trailing newline
        assert str(ROOT) not in first[path]  # no absolute path
    assert str(ROOT) not in first[gen.GRAPH_MD]


@pytest.fixture
def tree(tmp_path):
    """A tree whose code is this one (python/ linked) and whose generated files are copies."""
    (tmp_path / 'python').symlink_to(ROOT / 'python', target_is_directory=True)
    for path in gen.OUTPUTS:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    return tmp_path


def test_check_fails_when_a_manifest_changes(tree, monkeypatch, capsys):
    before = {path: (ROOT / path).read_bytes() for path in gen.OUTPUTS}
    assert gen.main(['--check', '--root', str(tree)]) == 0
    changed = tuple(dataclasses.replace(row, inject=('memory.clock',)) if row.id == 'memory.store' else row
                    for row in registry.BUILTIN)
    monkeypatch.setattr(registry, 'BUILTIN', changed)
    capsys.readouterr()
    assert gen.main(['--check', '--root', str(tree)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == ['stale: scripts/plugins/plugin-graph.json', 'stale: docs/plugin-graph.md', gen.STALE]
    assert gen.main(['--root', str(tree)]) == 0  # regenerating makes it fresh again
    assert gen.main(['--check', '--root', str(tree)]) == 0
    row = next(row for row in json.loads((tree / gen.GRAPH_JSON).read_text())['hosts'][0]['rows'] if row['id'] == 'memory.store')
    assert row['manifest']['inject'] == ['memory.clock']
    assert {path: (ROOT / path).read_bytes() for path in gen.OUTPUTS} == before  # the real tree was not touched


def test_check_fails_when_a_committed_file_is_edited_or_missing(tree, capsys):
    path = tree / gen.TRANSPORTS_JSON
    path.write_text(path.read_text().replace('"brain_channel": false', '"brain_channel": true', 1))
    (tree / gen.GRAPH_MD).unlink()
    assert gen.main(['--check', '--root', str(tree)]) == 1
    assert capsys.readouterr().out.splitlines() == ['stale: docs/plugin-graph.md',
                                                    'stale: crates/oeh-proto/generated/decision-transports.json', gen.STALE]


def test_a_retired_copy_of_the_transport_table_fails_the_check_and_generation_removes_it(tree, capsys):
    """A4 and E5 wrote the table to scripts/plugins/; A4b moved it next to the crate that compiles it in. A copy left at
    the old path (a rebase that kept it) would be a second table nothing checks against the code."""
    assert gen.RETIRED == {'scripts/plugins/decision-transports.json': gen.TRANSPORTS_JSON}
    assert gen.TRANSPORTS_JSON == 'crates/oeh-proto/generated/decision-transports.json'
    old = tree / 'scripts/plugins/decision-transports.json'
    old.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tree / gen.TRANSPORTS_JSON, old)
    assert gen.main(['--check', '--root', str(tree)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        'retired: scripts/plugins/decision-transports.json (the generator writes '
        'crates/oeh-proto/generated/decision-transports.json; delete it)', gen.STALE]
    assert gen.main(['--root', str(tree)]) == 0
    assert not old.exists()
    assert gen.main(['--check', '--root', str(tree)]) == 0
    assert not (ROOT / 'scripts/plugins/decision-transports.json').exists()


def test_every_registered_manifest_appears_once(monkeypatch):
    graph = committed(gen.GRAPH_JSON)
    hosts = {entry['host']: entry for entry in graph['hosts']}
    assert list(hosts) == ['oeh_policy', 'oeh_eval']
    points = gen.repo_entry_points(ROOT, registry.BACKEND_GROUP)
    assert [(name, value) for name, value, _ in points] == [('wallx', 'oeh_backend_wallx:WallXBackend')]
    monkeypatch.setattr(registry, 'DISCOVERED', {})
    with gen.declared_entry_points(registry, points):
        expected = registry.plugins()  # what the registry answers when the installed entry points are the tree's
    rows = hosts['oeh_policy']['rows']
    assert [row['id'] for row in rows] == [row.id for row in expected]
    assert len({row['id'] for row in rows}) == len(rows)
    assert [row['manifest'] for row in rows] == [row.document() for row in expected]
    assert {row['id']: row['origin']['source'] for row in rows} == {
        **{row.id: 'builtin' for row in registry.BUILTIN}, 'backend.wallx': 'entry_point'}
    from oeh_eval import plugins as evaluation
    assert [row['id'] for row in hosts['oeh_eval']['rows']] == [row.id for row in evaluation.HOST.plugins()]
    for entry in graph['hosts']:
        assert set(entry['events']) == set({'oeh_policy': plugins.EVENTS, 'oeh_eval': evaluation.EVENTS}[entry['host']])
        for row in entry['rows']:
            assert row['file'] is not None and (ROOT / row['file']).is_file(), row['id']
            for key in row['manifest']['provide']:
                assert row['id'] in entry['services'][key]['providers']


def test_the_entry_point_rows_are_restored_after_generation():
    registry.external_backends.cache_clear()
    installed = registry.external_backends()
    gen.generate(ROOT)
    assert registry.external_backends() == installed  # the installed distributions' rows, not the tree's


def write(root, files):
    for name, text in files.items():
        path = root / 'python' / 'fake-dist' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_a_definition_cycle_fails_generation(tmp_path):
    write(tmp_path, {'fakepkg/__init__.py': '', 'fakepkg/a.py': 'SERVICE = "memory.a"\n\ndef f():\n    from . import b\n',
                     'fakepkg/b.py': 'from .a import SERVICE as A\nSERVICE = "decision.b"\n'})
    with pytest.raises(ValueError, match=r'cycle: fakepkg\.a -> fakepkg\.b -> fakepkg\.a \(docs/plugin-protocol\.md R1\.4'):
        gen.definitions(tmp_path, ['fakepkg'])
    (tmp_path / 'python/fake-dist/fakepkg/a.py').write_text('SERVICE = "memory.a"\n')
    found = gen.definitions(tmp_path, ['fakepkg'])
    assert [(entry['service'], entry['module'], entry['layer'], entry['imports']) for entry in found] == [
        ('decision.b', 'fakepkg.b', 'L5', ['fakepkg.a']), ('memory.a', 'fakepkg.a', 'L6', [])]


def test_one_key_two_definition_modules_and_a_key_without_a_layer_fail_generation(tmp_path):
    write(tmp_path, {'fakepkg/__init__.py': '', 'fakepkg/a.py': 'SERVICE = "memory.a"\n',
                     'fakepkg/sub/__init__.py': 'SERVICE = "memory.a"\n'})
    with pytest.raises(ValueError, match='service memory.a has two Service Definition modules: fakepkg.a and fakepkg.sub'):
        gen.definitions(tmp_path, ['fakepkg'])
    with pytest.raises(ValueError, match=r"service key 'nowhere.x' has no layer: add 'nowhere' to LAYERS"):
        gen.layer('nowhere.x')


def test_a_provider_importing_another_provider_or_a_higher_definition_is_a_finding(tmp_path):
    write(tmp_path, {'fakepkg/__init__.py': '', 'fakepkg/one.py': 'from . import two\nfrom .later import SERVICE\n',
                     'fakepkg/two.py': 'import json\n', 'fakepkg/later.py': 'SERVICE = "experience.later"\n'})
    rows = (Manifest('memory.one', 'one', package='fakepkg', provide=('memory.one',), validate=None),
            Manifest('memory.two', 'two', package='fakepkg', provide=('memory.two',), validate=None))
    host = Host('fakepkg', {}, lambda: rows)
    defs = gen.definitions(tmp_path, ['fakepkg'])
    assert gen.findings(tmp_path, [(host, {})], defs) == [
        {'rule': 'R1.3', 'from': 'fakepkg.one', 'to': 'fakepkg.two', 'what': 'a Provider module imports another Provider module'},
        {'rule': 'R1.4', 'from': 'fakepkg.one', 'to': 'fakepkg.later', 'what': 'L6 imports the L7 definition'}]


# A6: the R1.4 scan covers every module of the package, not only the rows' and definitions' modules. A fixture package
# with two layered packages (low: L3, high: L6), a mixed one, root modules and alias shells in the three forms the tree
# has (`import sys as _sys`; `import sys`; and runnable under `python -m`).
SHELL = '"""Old name."""\nimport sys as _sys\nfrom {package} import {name} as _implementation\n' \
        '_sys.modules[__name__] = _implementation\n'
PLAIN_SHELL = '"""Old name."""\nimport sys\nfrom {package} import {name} as _implementation\n' \
              'sys.modules[__name__] = _implementation\n'
RUNNABLE_SHELL = '"""Old name."""\nimport sys as _sys\nfrom {package} import {name} as _implementation\n' \
                 'if __name__ == "__main__":\n    _implementation.{call}()\nelse:\n    _sys.modules[__name__] = _implementation\n'
LAYERED = {
    'fakepkg/__init__.py': '',
    'fakepkg/core.py': 'from .high import helper\nfrom .high.definition import SERVICE\n',  # a root module: no layer
    'fakepkg/high_alias.py': RUNNABLE_SHELL.format(package='.low', name='shell', call='main'),  # root -> low -> high
    'fakepkg/low/__init__.py': '',
    'fakepkg/low/definition.py': 'SERVICE = "scene.low"\n',
    'fakepkg/low/provider.py': 'from .definition import SERVICE\n',
    'fakepkg/low/helper.py': ('import json\n'
                              'from fakepkg.high.definition import SERVICE\n'  # upward, top level: the definition
                              'from fakepkg import high_alias\n'  # upward through two shells
                              'from . import definition, shell, old_helper\n'  # own layer; two shells naming L6 modules
                              '\n\ndef lazy():\n'
                              '    from ..high import helper\n'  # upward, lazy and relative: a module, not a definition
                              '    return helper\n'),
    'fakepkg/low/shell.py': PLAIN_SHELL.format(package='..high', name='moved'),
    'fakepkg/low/old_helper.py': SHELL.format(package='..high', name='helper'),
    'fakepkg/low/not_a_shell.py': SHELL.format(package='..high', name='moved') + 'EXTRA = 1\n',
    'fakepkg/low/runs_more.py': RUNNABLE_SHELL.format(package='..high', name='moved', call='other'),  # not a shell
    'fakepkg/high/__init__.py': '',
    'fakepkg/high/definition.py': 'from fakepkg.low.definition import SERVICE as LOW\nSERVICE = "memory.high"\n',
    'fakepkg/high/provider.py': 'from ..low import definition\nfrom ..low.helper import lazy\n',  # down: fine, not fine
    'fakepkg/high/helper.py': '',
    'fakepkg/high/moved.py': 'VALUE = 1\n',
    'fakepkg/mixed/__init__.py': '',
    'fakepkg/mixed/a.py': '',
    'fakepkg/mixed/b.py': '',
    'fakepkg/mixed/other.py': 'from ..high import helper\n',  # mixed package: no layer
}


def layered_host():
    rows = (Manifest('scene.low', 'low.provider', package='fakepkg', provide=('scene.low',), validate=None),
            Manifest('memory.high', 'high.provider', package='fakepkg', provide=('memory.high',), validate=None),
            Manifest('scene.mixed', 'mixed.a', package='fakepkg', provide=('scene.mixed',), validate=None),
            Manifest('memory.mixed', 'mixed.b', package='fakepkg', provide=('memory.mixed',), validate=None))
    return [(Host('fakepkg', {}, lambda: rows), {})]


def test_alias_shells_are_resolved_through_chains_and_only_exact_shells_count(tmp_path):
    write(tmp_path, LAYERED)
    base = tmp_path / 'python/fake-dist/fakepkg'
    assert gen.alias_target(base / 'low/shell.py', 'fakepkg.low.shell', False) == 'fakepkg.high.moved'
    assert gen.alias_target(base / 'low/old_helper.py', 'fakepkg.low.old_helper', False) == 'fakepkg.high.helper'
    assert gen.alias_target(base / 'high_alias.py', 'fakepkg.high_alias', False) == 'fakepkg.low.shell'
    assert gen.alias_target(base / 'low/not_a_shell.py', 'fakepkg.low.not_a_shell', False) is None  # code after it
    assert gen.alias_target(base / 'low/runs_more.py', 'fakepkg.low.runs_more', False) is None  # runs something else
    assert gen.alias_target(base / 'high/moved.py', 'fakepkg.high.moved', False) is None
    assert gen.resolved(tmp_path, 'fakepkg.high_alias') == 'fakepkg.high.moved'
    assert gen.resolved(tmp_path, 'fakepkg.low.helper') == 'fakepkg.low.helper'
    (base / 'high/moved.py').write_text(SHELL.format(package='..', name='high_alias'))
    with pytest.raises(ValueError, match=r'cycle: fakepkg\.high_alias -> fakepkg\.low\.shell -> fakepkg\.high\.moved -> '
                                         r'fakepkg\.high_alias'):
        gen.resolved(tmp_path, 'fakepkg.high_alias')


def test_every_module_takes_its_rows_definitions_or_packages_layer(tmp_path):
    write(tmp_path, LAYERED)
    hosts = layered_host()
    defs = gen.definitions(tmp_path, gen.scanned_packages(hosts))
    layer_of, packages = gen.layers(hosts, defs, gen.tree_modules(tmp_path, gen.scanned_packages(hosts)))
    assert packages == {'fakepkg.high': ['L6'], 'fakepkg.low': ['L3'], 'fakepkg.mixed': ['L3', 'L6']}
    assert {module: value for module, value in layer_of.items() if not module.startswith('fakepkg.mixed')} == {
        'fakepkg.low': 'L3', 'fakepkg.low.definition': 'L3', 'fakepkg.low.provider': 'L3', 'fakepkg.low.helper': 'L3',
        'fakepkg.low.shell': 'L3', 'fakepkg.low.old_helper': 'L3', 'fakepkg.low.not_a_shell': 'L3',
        'fakepkg.low.runs_more': 'L3', 'fakepkg.high': 'L6', 'fakepkg.high.definition': 'L6',
        'fakepkg.high.provider': 'L6', 'fakepkg.high.helper': 'L6', 'fakepkg.high.moved': 'L6'}
    assert {module: layer_of.get(module) for module in ('fakepkg', 'fakepkg.core', 'fakepkg.high_alias', 'fakepkg.mixed',
                                                         'fakepkg.mixed.a', 'fakepkg.mixed.other')} == {
        'fakepkg': None, 'fakepkg.core': None, 'fakepkg.high_alias': None, 'fakepkg.mixed': None,
        'fakepkg.mixed.a': 'L3', 'fakepkg.mixed.other': None}


def test_the_r14_scan_covers_every_module_lazy_relative_and_through_shells(tmp_path):
    """Upward imports from a module that is no row and no definition are found (top level, lazy, relative, through a
    chain of shells of all three forms, through files that only look like shells), and so is a cross-layer import of a
    lower module that
    is not a definition; shells, root modules, the mixed package and imports of a lower definition are not findings."""
    write(tmp_path, LAYERED)
    hosts = layered_host()
    defs = gen.definitions(tmp_path, gen.scanned_packages(hosts))
    where = [(item['file'].split('fakepkg/')[1], item['line'], item['imported'], item['to'], item['what'])
             for item in gen.layer_imports(tmp_path, hosts, defs)]
    assert where == [
        ('high/provider.py', 2, 'fakepkg.low.helper', 'fakepkg.low.helper', 'L6 imports an L3 module that is not a Service Definition'),
        ('low/helper.py', 2, 'fakepkg.high.definition', 'fakepkg.high.definition', 'L3 imports the L6 definition'),
        ('low/helper.py', 4, 'fakepkg.low.old_helper', 'fakepkg.high.helper', 'L3 imports an L6 module'),
        ('low/helper.py', 8, 'fakepkg.high.helper', 'fakepkg.high.helper', 'L3 imports an L6 module'),
        ('low/helper.py', 3, 'fakepkg.high_alias', 'fakepkg.high.moved', 'L3 imports an L6 module'),
        ('low/helper.py', 4, 'fakepkg.low.shell', 'fakepkg.high.moved', 'L3 imports an L6 module'),
        ('low/not_a_shell.py', 3, 'fakepkg.high.moved', 'fakepkg.high.moved', 'L3 imports an L6 module'),
        ('low/runs_more.py', 3, 'fakepkg.high.moved', 'fakepkg.high.moved', 'L3 imports an L6 module')]
    assert [item for item in gen.findings(tmp_path, hosts, defs) if item['rule'] == 'R1.4'] == [
        {'rule': 'R1.4', 'from': 'fakepkg.high.provider', 'to': 'fakepkg.low.helper',
         'what': 'L6 imports an L3 module that is not a Service Definition'},
        {'rule': 'R1.4', 'from': 'fakepkg.low.helper', 'to': 'fakepkg.high.definition', 'what': 'L3 imports the L6 definition'},
        {'rule': 'R1.4', 'from': 'fakepkg.low.helper', 'to': 'fakepkg.high.helper', 'what': 'L3 imports an L6 module'},
        {'rule': 'R1.4', 'from': 'fakepkg.low.helper', 'to': 'fakepkg.high.moved', 'what': 'L3 imports an L6 module'},
        {'rule': 'R1.4', 'from': 'fakepkg.low.not_a_shell', 'to': 'fakepkg.high.moved', 'what': 'L3 imports an L6 module'},
        {'rule': 'R1.4', 'from': 'fakepkg.low.runs_more', 'to': 'fakepkg.high.moved', 'what': 'L3 imports an L6 module'}]


def test_the_trees_r14_findings_are_the_scan_of_the_whole_package():
    """On this tree: the committed R1.4 findings are the scan's, the scan reads every module of oeh_policy and oeh_eval
    (rows and definitions are a small part), and the alias shells under perception/ are names, not findings."""
    hosts = gen.bindings(ROOT)
    defs = gen.definitions(ROOT, gen.scanned_packages(hosts))
    modules = gen.tree_modules(ROOT, gen.scanned_packages(hosts))
    assert gen.scanned_packages(hosts) == {'oeh_policy', 'oeh_eval'}
    assert len(modules) > 300 and {'oeh_policy.runtime', 'oeh_policy.perception.stmem_perception', 'oeh_eval.matrix'} <= set(modules)
    pairs = {(item['from'], item['to'], item['what']) for item in gen.layer_imports(ROOT, hosts, defs)}
    assert pairs == {(item['from'], item['to'], item['what']) for item in committed(gen.GRAPH_JSON)['findings']
                     if item['rule'] == 'R1.4'}
    shells = {module for module, (path, is_package) in modules.items() if gen.alias_target(path, module, is_package)}
    assert {'oeh_policy.perception.stmem_confirmation', 'oeh_policy.perception.stmem_semantics',  # import sys as _sys
            'oeh_policy.memory.memory_context', 'oeh_policy.stmem_events',  # import sys
            'oeh_policy.stmem_perception', 'oeh_policy.stmem_inference'} <= shells  # runnable under python -m
    assert not {source for source, _, _ in pairs} & shells
    assert gen.resolved(ROOT, 'oeh_policy.stmem_confirmation') == 'oeh_policy.memory.stmem_confirmation'
    assert gen.resolved(ROOT, 'oeh_policy.memory.memory_context') == 'oeh_policy.context.memory_context'
    assert gen.resolved(ROOT, 'oeh_policy.stmem_perception') == 'oeh_policy.perception.stmem_perception'


def test_the_transport_table_is_the_definition_read_through_the_registry():
    table = committed(gen.TRANSPORTS_JSON)
    assert table['schema'] == 'oeh.decision_transports.v2'  # E5: every transport is a row, no `source` field
    assert table['service'] == transport_service.SERVICE and table['default'] == transport_service.DEFAULT
    assert table['capability_keys'] == list(transport_service.CAPABILITY_KEYS)
    assert table['boolean_capabilities'] == list(transport_service.BOOLEAN_CAPABILITIES)
    assert {scale: set(values) for scale, values in table['effort_scales'].items()} == transport_service.EFFORT_SCALES
    assert table['unknown'] == transport_service.UNKNOWN
    assert [entry['name'] for entry in table['transports']] == list(transport_service.names(plugins.HOST))
    rows = transport_service.registered(plugins.HOST)
    assert list(rows) == list(transport_service.names(plugins.HOST))  # every transport is a row: no fallback
    for entry in table['transports']:
        assert set(entry) == {'name', 'row', 'module', 'capabilities'}
        assert entry['capabilities'] == transport_service.capabilities(plugins.HOST, entry['name'])
        assert entry['capabilities'] == transport_service.provider(plugins.HOST, entry['name']).CAPABILITIES
        assert entry['row'] == rows[entry['name']].id == transport_service.ROW_PREFIX + entry['name']
        assert entry['module'] == transport_service.provider(plugins.HOST, entry['name']).__name__
