"""Benchmark adapters as bench rows (decoupling charter step 4): the registry's data, reached through the host."""
import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from oeh_eval import plugins, registry
from oeh_eval.benchmarks import REGISTRY, Benchmark
from oeh_eval.plugins import CAPABILITY_KEYS


def test_every_registered_benchmark_is_a_bench_row_and_nothing_else_provides_the_adapter():
    rows = {row.id: row for row in plugins.HOST.plugins()}
    assert set(rows) == {f'bench.{name}' for name in REGISTRY}
    assert all(row.kind == 'bench' and row.provide == ('bench.adapter',) for row in rows.values())
    assert plugins.HOST.names() == tuple(rows)


def test_the_adapter_comes_through_the_row_as_before():
    for item in REGISTRY.values():
        if item.status == 'wired':
            cls = registry.adapter_class(item.name)
            assert f'{cls.__module__}:{cls.__name__}' == item.adapter
            assert plugins.adapter(item.name) is cls
    with pytest.raises(ValueError, match='unsupported'):
        registry.adapter_class('libero-plus')
    with pytest.raises(ValueError, match='unsupported'):
        plugins.capabilities(None)


def test_rows_follow_the_registry_and_a_pending_adapter_is_refused():
    pending = Benchmark(**{**REGISTRY['libero'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'libero': pending}):
        with pytest.raises(ValueError, match='not wired yet'):
            registry.adapter_class('libero')
    with patch.dict(REGISTRY, {'libero': pending}, clear=True):
        assert [row.id for row in plugins.HOST.plugins()] == ['bench.libero']


def test_a_row_is_active_for_the_campaign_config_that_names_it():
    assert plugins.HOST.active({'adapter': 'robotwin'}, 'bench.robotwin')
    assert plugins.HOST.active({'benchmark': 'robodojo'}, 'bench.robodojo')  # schema v2 keys the benchmark
    assert not plugins.HOST.active({'adapter': 'robotwin'}, 'bench.robodojo')
    # Every benchmark's Provider is a module of its own since B8 (oeh_eval.robotwin_provider, oeh_eval.libero_provider,
    # oeh_eval.robocasa365_provider, ..., oeh_eval.robodojo_provider); the shared module serves none of the registry's.
    assert plugins.HOST.service({'adapter': 'robotwin'}, 'bench.adapter').__name__ == 'oeh_eval.robotwin_provider'
    assert plugins.HOST.service({'adapter': 'libero'}, 'bench.adapter').__name__ == 'oeh_eval.libero_provider'
    assert plugins.HOST.service({'adapter': 'robocasa365'}, 'bench.adapter').__name__ == 'oeh_eval.robocasa365_provider'
    assert plugins.HOST.service({'benchmark': 'robodojo'}, 'bench.adapter').__name__ == 'oeh_eval.robodojo_provider'
    assert set(plugins.PROVIDERS) == set(REGISTRY)
    assert plugins.HOST.service({}, 'bench.adapter') is None


def test_capabilities_are_declared_facts_of_the_registry_with_a_locked_key_set():
    for item in REGISTRY.values():
        declared = plugins.capabilities(item.name)
        assert set(declared) == set(CAPABILITY_KEYS)
        # The registry entry's facts, and the two a Provider module declares (B8): RoboDojo's row declares both.
        assert declared == {'success_semantics': 'official', 'scored': item.scored, 'review': item.review,
                            'campaign_schema': item.campaign_schema, 'embodiment': item.embodiment,
                            'unbounded_wall': item.name == 'robodojo', 'gpu_binding': item.name == 'robodojo'}
    with patch('oeh_eval.robodojo_provider.capabilities_of', lambda name: {'scored': 1}):
        with pytest.raises(ValueError, match='declares'):
            plugins.capabilities('robodojo')


def test_importing_the_plugins_imports_no_adapter(tmp_path):
    import subprocess, sys
    code = ("import sys, oeh_eval.plugins, oeh_eval.plugins.bench; "
            "print(sorted(m for m in sys.modules if m in {'oeh_eval.robodojo', 'oeh_eval.libero', 'oeh_eval.robotwin', 'oeh_eval.ebench'}))")
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip() == '[]'


# Host files reach an adapter class through the row. What they still import from adapter modules directly are emit-time
# constants and helpers (listed here by file); moving them is a later seam, each move removes a line.
HOST_FILES = ('registry.py', 'cli.py', 'matrix.py', 'matrix_emit.py', 'campaign.py', 'serving.py')
ADAPTERS = {'oeh_eval.' + item.adapter.partition(':')[0].rpartition('.')[2] for item in REGISTRY.values()}
# Empty since B8: cli.py reaches RoboDojo's official summarizer through the row (plugins.official_summary), and the
# compiler's RoboDojo section, with its import of oeh_eval.robodojo, is robodojo_emit's.
ALLOWED_FILES = {}


def test_host_files_reach_adapters_through_the_row():
    import oeh_eval
    package = Path(oeh_eval.__file__).parent
    found = {}
    for name in HOST_FILES:
        for node in ast.walk(ast.parse((package / name).read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.level:
                module = 'oeh_eval.' + (node.module or '')
                if module in ADAPTERS:
                    found.setdefault(name, set()).add(module)
    assert found == ALLOWED_FILES


# G4 for the benchmark Providers (plugin protocol R1.3): no benchmark's module imports another benchmark's module. What
# several benchmarks share lives in oeh_eval.bench_common, owned by the bench.adapter definition, and that package imports
# no benchmark module. A benchmark's modules are its adapter's family in both packages (oeh_eval.<family>*,
# oeh_policy.<family>*); every import counts, function-level and relative ones too.
PYTHON = Path(__file__).resolve().parents[2]
PACKAGES = {'oeh_eval': PYTHON / 'oeh-eval/oeh_eval', 'oeh_policy': PYTHON / 'oeh-policy/oeh_policy'}
FAMILIES = tuple(sorted({item.adapter.partition(':')[0].rpartition('.')[2] for item in REGISTRY.values()}))
# What still crosses, each with its reason and the PR that removes it. The set only shrinks.
CROSS_FAMILY_ALLOWED = {
    ('oeh_policy.robocasa_gr1_runner', 'oeh_eval.libero_official'):
        'split_argv through the libero_official re-export: any edit to an oeh_policy module changes every fresh policy '
        'freeze (identity_files hashes oeh_policy/*.py) and the LIBERO family\'s configuration_sha256 '
        '(libero_config.freeze digests oeh_policy/*.py), so B5 plugin/l1-bench-robocasa-gr1 made no policy-side '
        'change and left it; repointing it to oeh_eval.bench_common.argv is a declared identity migration of its own, '
        'with libero_official then leaving RoboCasa GR1\'s EXECUTION_MODULES and EVALUATOR_MODULES',
}


def family(module):
    """The benchmark a module belongs to: oeh_eval.robotwin_launch -> robotwin; None for a module of no benchmark."""
    package, _, rest = module.partition('.')
    if package not in PACKAGES or not rest:
        return None
    leaf = rest.split('.')[0]
    matches = [name for name in FAMILIES if leaf == name or leaf.startswith(name + '_')]
    return max(matches, key=len) if matches else None


def imported_modules(path, package, roots=PACKAGES):
    """The top-level modules of `roots` that a file imports, by any import statement anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')
                base = '.'.join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
            names = [base, *(f'{base}.{alias.name}' for alias in node.names)]  # `from . import x` names module x
        else:
            continue
        for name in names:
            top, _, rest = name.partition('.')
            leaf = rest.split('.')[0]
            if top in roots and leaf and ((roots[top] / f'{leaf}.py').is_file() or (roots[top] / leaf).is_dir()):
                found.add(f'{top}.{leaf}')
    return found


def cross_family_imports(files, roots=PACKAGES):
    """{(importer, imported)} for every file {module: path} whose import lands in another benchmark's module."""
    crossings = set()
    for module, path in files.items():
        own = family(module)
        package = module.rpartition('.')[0] if Path(path).name != '__init__.py' else module
        for target in imported_modules(path, package, roots):
            if family(target) is not None and family(target) != own:
                crossings.add((module, target))
    return crossings


def benchmark_files():
    files = {}
    for package, root in PACKAGES.items():
        for path in sorted(root.glob('*.py')):
            if family(f'{package}.{path.stem}') is not None:
                files[f'{package}.{path.stem}'] = path
    return files


def test_no_benchmark_module_imports_another_benchmarks_module():
    assert set(FAMILIES) == {'ebench', 'libero', 'robocasa365', 'robocasa_gr1', 'robodojo', 'robotwin', 'vlabench'}
    files = benchmark_files()
    assert {family(module) for module in files} == set(FAMILIES)
    assert cross_family_imports(files) == set(CROSS_FAMILY_ALLOWED)


def test_the_common_layer_imports_no_benchmark_module():
    common = PACKAGES['oeh_eval'] / 'bench_common'
    files = {f'oeh_eval.bench_common.{path.stem}' if path.stem != '__init__' else 'oeh_eval.bench_common': path
             for path in sorted(common.glob('*.py'))}
    assert set(files) == {'oeh_eval.bench_common', 'oeh_eval.bench_common.argv', 'oeh_eval.bench_common.evidence',
                          'oeh_eval.bench_common.launch', 'oeh_eval.bench_common.openwam_server'}
    imported = set().union(*(imported_modules(path, module.rpartition('.')[0] if path.stem != '__init__' else module)
                             for module, path in files.items()))
    assert {target for target in imported if family(target) is not None} == set()
    assert imported == {'oeh_eval.record', 'oeh_eval.runtime_config', 'oeh_eval.serving', 'oeh_eval.bench_common'}


def test_the_check_sees_a_crossing_however_it_is_written(tmp_path):
    """The guard reports what it is for (R11.1): relative, absolute, `from . import`, and inside a function."""
    root = tmp_path / 'oeh_eval'
    root.mkdir()
    for name in ('robotwin_launch', 'libero_official', 'vlabench_client', 'record'):
        (root / f'{name}.py').write_text('', encoding='utf-8')
    (root / 'vlabench_launch.py').write_text(
        'from .robotwin_launch import spawn\nfrom .record import atomic_json\nfrom . import vlabench_client\n'
        'def main():\n    from oeh_eval import libero_official\n', encoding='utf-8')
    found = cross_family_imports({'oeh_eval.vlabench_launch': root / 'vlabench_launch.py'}, {'oeh_eval': root})
    assert found == {('oeh_eval.vlabench_launch', 'oeh_eval.robotwin_launch'),
                     ('oeh_eval.vlabench_launch', 'oeh_eval.libero_official')}


# --- RoboTwin, the first benchmark whose bench.adapter Provider is a module of its own (B2 plugin/l1-bench-robotwin) ---------
# The keys trunk's matrix_emit.REQUIRED["robotwin"] held: the move keeps the block's contract as it was.
ROBOTWIN_REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
                     "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds", "asset_fingerprint", "templates",
                     "control_hz", "inputs", "gpt_inputs")
NOTHING = {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}


def module_files(roots=PACKAGES):
    """{module: path} for every .py file of both packages, subpackages included."""
    files = {}
    for package, root in roots.items():
        for path in sorted(root.rglob('*.py')):
            parts = [package, *path.relative_to(root).with_suffix('').parts]
            files['.'.join(parts[:-1]) if parts[-1] == '__init__' else '.'.join(parts)] = path
    return files


def test_host_files_import_no_module_of_a_benchmark_whose_provider_is_its_row():
    """G4 (R1.2): the compiler, the campaign and the host reach RoboTwin, the LIBERO family, RoboCasa365, RoboCasa GR1,
    VLABench, EBench and RoboDojo by their rows only, any import anywhere counted."""
    assert plugins.PROVIDERS == {'robotwin': 'robotwin_provider', 'libero': 'libero_provider',
                                 'libero_plus': 'libero_provider', 'libero_pro': 'libero_provider',
                                 'robocasa365': 'robocasa365_provider', 'robocasa_gr1': 'robocasa_gr1_provider',
                                 'vlabench': 'vlabench_provider', 'ebench': 'ebench_provider',
                                 'robodojo': 'robodojo_provider'}
    files = {f'oeh_eval.{Path(name).stem}': PACKAGES['oeh_eval'] / name for name in HOST_FILES}
    files.update({'oeh_eval.plugins': PACKAGES['oeh_eval'] / 'plugins/__init__.py',
                  'oeh_eval.plugins.bench': PACKAGES['oeh_eval'] / 'plugins/bench.py'})
    for module, path in files.items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        assert {target for target in imported_modules(path, package) if family(target) in plugins.PROVIDERS} == set(), module


def test_only_the_row_module_imports_robotwins_compiler_part():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.robotwin_emit', 'oeh_eval.robotwin_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.robotwin_emit': {'oeh_eval.robotwin_provider'}}


def test_robotwin_is_compiled_through_its_row_and_the_compiler_tables_hold_no_robotwin_entry():
    from oeh_eval import matrix_emit, robotwin_provider
    assert plugins.compiler('robotwin') == {member: getattr(robotwin_provider, member) for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('robotwin') is robotwin_provider.emit
    assert matrix_emit.freezer_for('robotwin') is robotwin_provider.freeze
    assert matrix_emit.spec_check_for('robotwin') is robotwin_provider.spec_check
    assert matrix_emit.block_keys('robotwin') == (frozenset(ROBOTWIN_REQUIRED),
                                                  matrix_emit._COMMON_OPTIONAL | {'kept_seeds'})
    for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
        assert 'robotwin' not in table
    for name in REGISTRY:  # every other benchmark is still compiled from the compiler's own tables
        if name not in plugins.PROVIDERS:
            assert plugins.compiler(name) is None
            assert matrix_emit.spec_check_for(name) is None


def test_the_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit)."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.robotwin', 'oeh_eval.robotwin_emit', 'oeh_eval.matrix_emit'}; "
            "import oeh_eval.robotwin_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('robotwin', {'adapter': 'robotwin'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.robotwin']"


def test_g5_an_unknown_gone_pending_or_half_declared_robotwin_row_is_refused_before_anything_runs():
    from oeh_eval import matrix_emit, robotwin_provider
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('robotwin2'), ValueError), (lambda: registry.adapter_class('robotwin2'),
                        ValueError), (lambda: matrix_emit.emitter_for('robotwin2'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'robotwin'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'robotwin'"):
            matrix_emit.emitter_for('robotwin')
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('robotwin', {'adapter': 'robotwin'})
    pending = Benchmark(**{**REGISTRY['robotwin'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'robotwin': pending}):
        with pytest.raises(CompileError, match='not wired yet'):
            matrix_emit.emitter_for('robotwin')
    with patch.object(robotwin_provider, 'spec_check', None):  # half the surface: neither the row nor the tables compile it
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('robotwin')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.emitter_for('robotwin')
    # Two forms of one Provider: the row's surface and a compiler-table entry for the same benchmark.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys)):
        with patch.dict(table, {'robotwin': object()}):
            with pytest.raises(CompileError, match="'robotwin' is compiled two ways"):
                accessor('robotwin')
    with patch.object(robotwin_provider, 'enabled', lambda cfg: False):  # the row's switch off for a robotwin campaign
        with pytest.raises(ValueError, match=r'bench.robotwin is off for this campaign config \(robotwin_provider.enabled\)'):
            registry.adapter_class('robotwin', {'adapter': 'robotwin'})
        assert plugins.HOST.service({'adapter': 'robotwin'}, 'bench.adapter') is None


def test_g7_dispose_removes_the_robotwin_rows_registration():
    from oeh_eval import robotwin_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'adapter': 'robotwin'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.robotwin'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is robotwin_provider
    assert activation.service('bench.adapter').adapter_of('robotwin') is registry.adapter_class('robotwin')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]


# --- The LIBERO family: one Provider module (oeh_eval.libero_provider), three rows (B3 plugin/l1-bench-libero) -------------
LIBERO_FAMILY = ('libero', 'libero_plus', 'libero_pro')
# The keys trunk's matrix_emit.REQUIRED["libero"] (and so ["libero_plus"], ["libero_pro"]) held: the block's contract as it was.
LIBERO_REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
                   "policy_freeze", "checkpoint", "endpoint", "server_device", "server_ready_seconds", "templates",
                   "control_hz", "inputs", "gpt_inputs")


def test_the_libero_family_is_compiled_through_its_rows_and_the_compiler_tables_hold_no_libero_entry():
    from oeh_eval import libero_provider, matrix_emit
    for name in LIBERO_FAMILY:
        row = plugins.manifest(name)
        assert (row.module, row.enabled) == ('libero_provider', f'enabled_{name}')
        assert plugins.compiler(name) == {member: getattr(libero_provider, member) for member in plugins.COMPILE_SURFACE}
        assert matrix_emit.emitter_for(name) is libero_provider.emit
        assert matrix_emit.spec_check_for(name) is libero_provider.spec_check
        assert matrix_emit.block_keys(name) == (frozenset(LIBERO_REQUIRED), matrix_emit._COMMON_OPTIONAL)
        for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
            assert name not in table
    assert matrix_emit.freezer_for('libero') is libero_provider.freeze  # the policy schema all three freeze with
    assert libero_provider.spec_check({}, {}, [], 'libero') is None  # nothing beyond the keys, as before the move


def test_a_libero_family_config_activates_its_own_row_only():
    """One module serves three rows, so each row has a switch of its own (enabled_<name>) and a campaign config activates
    exactly one of them: one Provider of bench.adapter (R3.2)."""
    from oeh_eval import libero_provider
    for name in LIBERO_FAMILY:
        cfg = {'adapter': name}
        assert [row.id for row in plugins.HOST.plugins() if plugins.HOST.active(cfg, row.id)] == [f'bench.{name}']
        assert plugins.HOST.service(cfg, 'bench.adapter') is libero_provider
        assert registry.adapter_class(name, cfg) is plugins.adapter_of(name)
    assert not hasattr(libero_provider, 'enabled')  # no switch shared by the three rows
    # RoboDojo's row has a module of its own since B8; a benchmark the shared oeh_eval.plugins.bench serves (one registered
    # before its Provider PR) still has enabled_<name>.
    assert (plugins.switch('robotwin'), plugins.switch('libero_plus'), plugins.switch('robodojo'),
            plugins.switch('newbench')) == ('enabled', 'enabled_libero_plus', 'enabled', 'enabled_newbench')


def test_only_the_row_module_imports_the_libero_compiler_part_and_the_compiler_imports_no_libero_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.libero_emit', 'oeh_eval.libero_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.libero_emit': {'oeh_eval.libero_provider'}}
    import oeh_eval
    compiler = Path(oeh_eval.__file__).parent / 'matrix_emit.py'
    assert {target for target in imported_modules(compiler, 'oeh_eval') if family(target) == 'libero'} == set()


def test_the_libero_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit)."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.libero', 'oeh_eval.libero_emit', 'oeh_eval.libero_official', "
            "'oeh_eval.libero_openwam', 'oeh_eval.matrix_emit'}; "
            "import oeh_eval.libero_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('libero_plus', {'adapter': 'libero_plus'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.libero', 'oeh_eval.libero_official', 'oeh_eval.libero_openwam']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_libero_row_is_refused_before_anything_runs():
    from oeh_eval import libero_provider, matrix_emit
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('libero_max'), ValueError),
                        (lambda: registry.adapter_class('libero_max'), ValueError),
                        (lambda: matrix_emit.emitter_for('libero_max'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'libero_plus'}
    with patch.dict(REGISTRY, without, clear=True):  # one row gone: its benchmark neither compiles nor runs, its siblings do
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'libero_plus'"):
            matrix_emit.emitter_for('libero_plus')
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('libero_plus', {'adapter': 'libero_plus'})
        assert matrix_emit.emitter_for('libero') is libero_provider.emit
    pending = Benchmark(**{**REGISTRY['libero_pro'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'libero_pro': pending}):
        with pytest.raises(CompileError, match='not wired yet'):
            matrix_emit.emitter_for('libero_pro')
    with patch.object(libero_provider, 'block_keys', None):  # half the surface: neither the rows nor the tables compile it
        for name in LIBERO_FAMILY:
            with pytest.raises(CompileError, match='of the compile surface'):
                matrix_emit.emitter_for(name)
    # Two forms of one Provider: the row's surface and a compiler-table entry for the same benchmark (or policy schema).
    for table, accessor, name in ((matrix_emit.EMITTERS, matrix_emit.emitter_for, 'libero_plus'),
                                  (matrix_emit.REQUIRED, matrix_emit.block_keys, 'libero_pro'),
                                  (matrix_emit.FREEZERS, matrix_emit.freezer_for, 'libero')):
        with patch.dict(table, {name: object()}):
            with pytest.raises(CompileError, match=f"'{name}' is compiled two ways"):
                accessor(name)
    with patch.object(libero_provider, 'enabled_libero_pro', lambda cfg: False):  # one row's switch off: only its own
        with pytest.raises(ValueError, match=r'bench.libero_pro is off for this campaign config '
                                             r'\(libero_provider.enabled_libero_pro\)'):
            registry.adapter_class('libero_pro', {'adapter': 'libero_pro'})
        assert plugins.HOST.service({'adapter': 'libero_pro'}, 'bench.adapter') is None
        assert registry.adapter_class('libero', {'adapter': 'libero'}) is plugins.adapter_of('libero')


def test_g7_dispose_removes_each_libero_rows_registration():
    from oeh_eval import libero_provider
    before = plugins.HOST.activations()
    for name in LIBERO_FAMILY:
        activation = plugins.HOST.activate({'adapter': name})
        held = activation.registrations()
        assert held['plugins'] == [f'bench.{name}'] and list(held['services']) == ['bench.adapter']
        assert activation.service('bench.adapter') is libero_provider
        assert activation.service('bench.adapter').adapter_of(name) is registry.adapter_class(name)
        activation.dispose()
        assert activation.registrations() == NOTHING
        assert plugins.HOST.activations() == before
        with pytest.raises(RuntimeError, match='disposed'):
            activation.service('bench.adapter')
        activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]



# --- RoboCasa365: a Provider module of its own (B4 plugin/l1-bench-robocasa365). Its compile part used to register itself
# into the compiler's tables when matrix_emit imported it for that side effect; now the compiler asks the row ------------
# The keys trunk's matrix_emit.REQUIRED["robocasa365"] held (robocasa365_emit set them at import): the block's contract as
# it was.
ROBOCASA365_REQUIRED = ("root", "robosuite_root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze",
                        "simulator", "policy_env", "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds",
                        "asset_fingerprint", "templates", "control_hz", "inputs")


def test_robocasa365_is_compiled_through_its_row_and_the_compiler_tables_hold_no_robocasa365_entry():
    from oeh_eval import matrix_emit, robocasa365_provider
    row = plugins.manifest('robocasa365')
    assert (row.module, row.enabled) == ('robocasa365_provider', 'enabled')
    assert plugins.compiler('robocasa365') == {member: getattr(robocasa365_provider, member)
                                               for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('robocasa365') is robocasa365_provider.emit
    assert matrix_emit.freezer_for('robocasa365') is robocasa365_provider.freeze
    assert matrix_emit.spec_check_for('robocasa365') is robocasa365_provider.spec_check
    # Optional keys: the ones every block may set, as robocasa365_emit's OPTIONAL entry (_COMMON_OPTIONAL) was.
    assert matrix_emit.block_keys('robocasa365') == (frozenset(ROBOCASA365_REQUIRED), matrix_emit._COMMON_OPTIONAL)
    for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
        assert 'robocasa365' not in table
    # At spec load the row checks nothing beyond the keys, as the compiler did: the block's conditions and template
    # (robocasa365_emit.robocasa365_spec_check) are still checked per case, in emit.
    assert robocasa365_provider.spec_check({}, {}, ['oeh_fast'], 'robocasa365') is None


def test_only_the_row_module_imports_robocasa365s_compiler_part_and_the_compiler_imports_no_robocasa365_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.robocasa365_emit', 'oeh_eval.robocasa365_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.robocasa365_emit': {'oeh_eval.robocasa365_provider'}}
    import oeh_eval
    compiler = Path(oeh_eval.__file__).parent / 'matrix_emit.py'
    assert {target for target in imported_modules(compiler, 'oeh_eval') if family(target) == 'robocasa365'} == set()


def test_the_robocasa365_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit). The
    lookup imports none of the modules B4 took out of RoboCasa365's campaign identity either."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.robocasa365', 'oeh_eval.robocasa365_client', 'oeh_eval.robocasa365_emit', "
            "'oeh_eval.matrix_emit', 'oeh_eval.libero_official', 'oeh_eval.libero_openwam', 'oeh_eval.robotwin_launch'}; "
            "import oeh_eval.robocasa365_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('robocasa365', {'adapter': 'robocasa365'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.robocasa365', 'oeh_eval.robocasa365_client']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_robocasa365_row_is_refused_before_anything_runs():
    from oeh_eval import matrix_emit, robocasa365_provider
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('robocasa366'), ValueError),
                        (lambda: registry.adapter_class('robocasa366'), ValueError),
                        (lambda: matrix_emit.emitter_for('robocasa366'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'robocasa365'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile (no table entry left)
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'robocasa365'"):
            matrix_emit.emitter_for('robocasa365')
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('robocasa365', {'adapter': 'robocasa365'})
    pending = Benchmark(**{**REGISTRY['robocasa365'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'robocasa365': pending}):
        with pytest.raises(CompileError, match='not wired yet'):
            matrix_emit.emitter_for('robocasa365')
    with patch.object(robocasa365_provider, 'freeze', None):  # half the surface: neither the row nor the tables compile it
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('robocasa365')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.freezer_for('robocasa365')
    # Two forms of one Provider: the row's surface and an entry in a table robocasa365_emit filled at import before B4.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys), (matrix_emit.OPTIONAL, matrix_emit.block_keys)):
        with patch.dict(table, {'robocasa365': object()}):
            with pytest.raises(CompileError, match="'robocasa365' is compiled two ways"):
                accessor('robocasa365')
    with patch.object(robocasa365_provider, 'enabled', lambda cfg: False):  # the row's switch off for its own campaign
        with pytest.raises(ValueError, match=r'bench.robocasa365 is off for this campaign config '
                                             r'\(robocasa365_provider.enabled\)'):
            registry.adapter_class('robocasa365', {'adapter': 'robocasa365'})
        assert plugins.HOST.service({'adapter': 'robocasa365'}, 'bench.adapter') is None


def test_g7_dispose_removes_the_robocasa365_rows_registration():
    from oeh_eval import robocasa365_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'adapter': 'robocasa365'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.robocasa365'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is robocasa365_provider
    assert activation.service('bench.adapter').adapter_of('robocasa365') is registry.adapter_class('robocasa365')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]

# --- RoboCasa GR1 (B5 plugin/l1-bench-robocasa-gr1): its compile part, robocasa_gr1_matrix, was reached through two
# forwarding functions and four table entries in matrix_emit, and its spec check through a branch on its name in
# matrix.load_spec (R2.2). Now both go through the row.
# The keys trunk's matrix_emit.REQUIRED["robocasa_gr1"] held: the block's contract as it was.
ROBOCASA_GR1_REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator",
                         "policy_env", "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds",
                         "asset_fingerprint", "templates", "control_hz", "inputs")


def test_robocasa_gr1_is_compiled_through_its_row_and_the_compiler_tables_hold_no_robocasa_gr1_entry():
    from oeh_eval import matrix_emit, robocasa_gr1_provider
    from oeh_eval.matrix_emit import CompileError
    row = plugins.manifest('robocasa_gr1')
    assert (row.module, row.enabled) == ('robocasa_gr1_provider', 'enabled')
    assert plugins.compiler('robocasa_gr1') == {member: getattr(robocasa_gr1_provider, member)
                                                for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('robocasa_gr1') is robocasa_gr1_provider.emit
    assert matrix_emit.freezer_for('robocasa_gr1') is robocasa_gr1_provider.freeze
    assert matrix_emit.spec_check_for('robocasa_gr1') is robocasa_gr1_provider.spec_check
    # Optional keys: the ones every block may set, as its OPTIONAL entry (_COMMON_OPTIONAL) was.
    assert matrix_emit.block_keys('robocasa_gr1') == (frozenset(ROBOCASA_GR1_REQUIRED), matrix_emit._COMMON_OPTIONAL)
    for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
        assert 'robocasa_gr1' not in table
    # The row's check is GR1's own (robocasa_gr1_matrix.spec_check), the one load_spec called by name before B5.
    with pytest.raises(CompileError, match=r"benchmarks.gr1: RoboCasa GR1 runs \['direct', 'oeh_review'\] only, "
                                           r"not \['oeh_fast'\]"):
        robocasa_gr1_provider.spec_check({}, {}, ['direct', 'oeh_fast'], 'gr1')


def test_load_spec_runs_robocasa_gr1s_block_check_only_through_its_row():
    """R2.2: the load-time check of a block is its row's (spec_check_for); matrix.load_spec names no benchmark to run
    one. B2 left the robocasa_gr1 branch; B5 removed it."""
    import oeh_eval
    source = (Path(oeh_eval.__file__).parent / 'matrix.py').read_text(encoding='utf-8')
    assert 'robocasa_gr1' not in source
    assert source.count('spec_check_for(adapter)') == 1


def test_only_the_row_module_imports_robocasa_gr1s_compiler_part_and_the_compiler_imports_no_robocasa_gr1_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.robocasa_gr1_matrix',
                                                          'oeh_eval.robocasa_gr1_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.robocasa_gr1_matrix': {'oeh_eval.robocasa_gr1_provider'}}
    import oeh_eval
    for host in ('matrix_emit.py', 'matrix.py'):
        path = Path(oeh_eval.__file__).parent / host
        assert {target for target in imported_modules(path, 'oeh_eval') if family(target) == 'robocasa_gr1'} == set()


def test_the_robocasa_gr1_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit). The
    lookup imports none of the modules B5 took out of RoboCasa GR1's campaign identity either."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.robocasa_gr1', 'oeh_eval.robocasa_gr1_client', "
            "'oeh_eval.robocasa_gr1_matrix', 'oeh_eval.matrix_emit', 'oeh_eval.libero_openwam', "
            "'oeh_eval.robotwin_launch', 'oeh_eval.robotwin_evidence'}; "
            "import oeh_eval.robocasa_gr1_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('robocasa_gr1', {'adapter': 'robocasa_gr1'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.robocasa_gr1', 'oeh_eval.robocasa_gr1_client']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_robocasa_gr1_row_is_refused_before_anything_runs():
    from oeh_eval import matrix_emit, robocasa_gr1_provider
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('robocasa_gr2'), ValueError),
                        (lambda: registry.adapter_class('robocasa_gr2'), ValueError),
                        (lambda: matrix_emit.emitter_for('robocasa_gr2'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'robocasa_gr1'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile (no table entry left)
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'robocasa_gr1'"):
            matrix_emit.emitter_for('robocasa_gr1')
        assert matrix_emit.spec_check_for('robocasa_gr1') is None
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('robocasa_gr1', {'adapter': 'robocasa_gr1'})
    pending = Benchmark(**{**REGISTRY['robocasa_gr1'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'robocasa_gr1': pending}):
        for accessor in (matrix_emit.emitter_for, matrix_emit.spec_check_for):
            with pytest.raises(CompileError, match='not wired yet'):
                accessor('robocasa_gr1')
    with patch.object(robocasa_gr1_provider, 'spec_check', None):  # half the surface: neither the row nor the tables
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('robocasa_gr1')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.spec_check_for('robocasa_gr1')
    # Two forms of one Provider: the row's surface and an entry in a table matrix_emit held for GR1 before B5.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys), (matrix_emit.OPTIONAL, matrix_emit.block_keys),
                            (matrix_emit.EMITTERS, matrix_emit.spec_check_for)):
        with patch.dict(table, {'robocasa_gr1': object()}):
            with pytest.raises(CompileError, match="'robocasa_gr1' is compiled two ways"):
                accessor('robocasa_gr1')
    with patch.object(robocasa_gr1_provider, 'enabled', lambda cfg: False):  # the row's switch off for its own campaign
        with pytest.raises(ValueError, match=r'bench.robocasa_gr1 is off for this campaign config '
                                             r'\(robocasa_gr1_provider.enabled\)'):
            registry.adapter_class('robocasa_gr1', {'adapter': 'robocasa_gr1'})
        assert plugins.HOST.service({'adapter': 'robocasa_gr1'}, 'bench.adapter') is None


def test_g7_dispose_removes_the_robocasa_gr1_rows_registration():
    from oeh_eval import robocasa_gr1_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'adapter': 'robocasa_gr1'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.robocasa_gr1'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is robocasa_gr1_provider
    assert activation.service('bench.adapter').adapter_of('robocasa_gr1') is registry.adapter_class('robocasa_gr1')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]

# --- VLABench (B6 plugin/l1-bench-vlabench): its compile part was the compiler's own "VLABench (review mode only)" section
# (emit_vlabench, its readers, the freezer, two constants) with four table entries in matrix_emit. It moved unchanged into
# oeh_eval.vlabench_emit, which only the row module imports.
# The keys trunk's matrix_emit.REQUIRED["vlabench"] held: the block's contract as it was.
VLABENCH_REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
                     "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds", "asset_fingerprint", "templates",
                     "control_hz", "inputs")


def test_vlabench_is_compiled_through_its_row_and_the_compiler_holds_no_vlabench_entry_or_code():
    from oeh_eval import matrix_emit, vlabench_emit, vlabench_provider
    row = plugins.manifest('vlabench')
    assert (row.module, row.enabled) == ('vlabench_provider', 'enabled')
    assert plugins.compiler('vlabench') == {member: getattr(vlabench_provider, member)
                                            for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('vlabench') is vlabench_provider.emit
    assert matrix_emit.freezer_for('vlabench') is vlabench_provider.freeze
    assert matrix_emit.spec_check_for('vlabench') is vlabench_provider.spec_check
    # Optional keys: the ones every block may set, as its OPTIONAL entry (_COMMON_OPTIONAL) was.
    assert matrix_emit.block_keys('vlabench') == (frozenset(VLABENCH_REQUIRED), matrix_emit._COMMON_OPTIONAL)
    for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
        assert 'vlabench' not in table
    # The section moved whole: none of its names is left in the compiler.
    moved = ('emit_vlabench', '_freeze_vlabench', 'VLABENCH_TEACHER_INPUTS', 'VLABENCH_CLIENT_SETS',
             '_vlabench_step_limit', '_vlabench_episode', '_vlabench_assets', 'vlabench_request_timeout',
             '_vlabench_weights', '_vlabench_policy')
    assert [name for name in moved if hasattr(matrix_emit, name)] == []
    assert (vlabench_emit.TEACHER_INPUTS[:3], vlabench_emit.CLIENT_SETS['MUJOCO_GL']) == (['forward', 'wrist', 'right'],
                                                                                         'egl')
    # At spec load the row checks nothing beyond the keys, as the compiler did: the block's roles and its review template
    # are still checked per case, at the top of emit.
    assert vlabench_provider.spec_check({}, {}, ['direct', 'oeh_fast'], 'vlabench') is None


def test_only_the_row_module_imports_vlabenchs_compiler_part_and_the_host_imports_no_vlabench_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.vlabench_emit', 'oeh_eval.vlabench_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.vlabench_emit': {'oeh_eval.vlabench_provider'}}
    import oeh_eval
    for host in ('matrix_emit.py', 'matrix.py'):
        path = Path(oeh_eval.__file__).parent / host
        assert {target for target in imported_modules(path, 'oeh_eval') if family(target) == 'vlabench'} == set()
        # No table key, branch or call on the benchmark's name is left (R2.2): the string 'vlabench' is no constant there.
        constants = {node.value for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                     if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert 'vlabench' not in constants, host


def test_the_vlabench_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit). The
    lookup imports none of the modules B6 took out of VLABench's campaign identity either."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.vlabench', 'oeh_eval.vlabench_client', 'oeh_eval.vlabench_emit', "
            "'oeh_eval.matrix_emit', 'oeh_eval.libero_official', 'oeh_eval.libero_openwam', 'oeh_eval.robotwin_launch'}; "
            "import oeh_eval.vlabench_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('vlabench', {'adapter': 'vlabench'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.vlabench', 'oeh_eval.vlabench_client']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_vlabench_row_is_refused_before_anything_runs():
    from oeh_eval import matrix_emit, vlabench_provider
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('vlabench2'), ValueError),
                        (lambda: registry.adapter_class('vlabench2'), ValueError),
                        (lambda: matrix_emit.emitter_for('vlabench2'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'vlabench'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile (no table entry left)
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'vlabench'"):
            matrix_emit.emitter_for('vlabench')
        assert matrix_emit.spec_check_for('vlabench') is None
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('vlabench', {'adapter': 'vlabench'})
    pending = Benchmark(**{**REGISTRY['vlabench'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'vlabench': pending}):
        for accessor in (matrix_emit.emitter_for, matrix_emit.spec_check_for, matrix_emit.freezer_for):
            with pytest.raises(CompileError, match='not wired yet'):
                accessor('vlabench')
    with patch.object(vlabench_provider, 'block_keys', None):  # half the surface: neither the row nor the tables
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('vlabench')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.block_keys('vlabench')
    # Two forms of one Provider: the row's surface and an entry in a table matrix_emit held for VLABench before B6.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys), (matrix_emit.OPTIONAL, matrix_emit.block_keys),
                            (matrix_emit.EMITTERS, matrix_emit.spec_check_for)):
        with patch.dict(table, {'vlabench': object()}):
            with pytest.raises(CompileError, match="'vlabench' is compiled two ways"):
                accessor('vlabench')
    with patch.object(vlabench_provider, 'enabled', lambda cfg: False):  # the row's switch off for its own campaign
        with pytest.raises(ValueError, match=r'bench.vlabench is off for this campaign config '
                                             r'\(vlabench_provider.enabled\)'):
            registry.adapter_class('vlabench', {'adapter': 'vlabench'})
        assert plugins.HOST.service({'adapter': 'vlabench'}, 'bench.adapter') is None


def test_g7_dispose_removes_the_vlabench_rows_registration():
    from oeh_eval import vlabench_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'adapter': 'vlabench'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.vlabench'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is vlabench_provider
    assert activation.service('bench.adapter').adapter_of('vlabench') is registry.adapter_class('vlabench')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]


# --- EBench (B7 plugin/l1-bench-ebench): its compile part was the compiler's own "EBench (oeh_eval.ebench)" section
# (emit_ebench, its spec check and readers, the freezer, four constants) with four table entries in matrix_emit. It moved
# unchanged into oeh_eval.ebench_emit, which only the row module imports.
# The keys trunk's matrix_emit.REQUIRED["ebench"] held, and its OPTIONAL["ebench"] over the keys every block may set: the
# block's contract as it was.
EBENCH_REQUIRED = ("root", "openwam_root", "client_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator",
                   "bridge_env", "bridge_freeze", "policy_env", "policy_freeze", "checkpoint", "endpoint",
                   "server_ready_seconds", "sim_ready_seconds", "asset_fingerprint", "templates", "inputs")


def test_ebench_is_compiled_through_its_row_and_the_compiler_holds_no_ebench_entry_or_code():
    from oeh_eval import ebench_emit, ebench_provider, matrix_emit
    from oeh_eval.matrix_emit import CompileError
    row = plugins.manifest('ebench')
    assert (row.module, row.enabled) == ('ebench_provider', 'enabled')
    assert plugins.compiler('ebench') == {member: getattr(ebench_provider, member)
                                          for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('ebench') is ebench_provider.emit
    assert matrix_emit.freezer_for('ebench') is ebench_provider.freeze
    assert matrix_emit.spec_check_for('ebench') is ebench_provider.spec_check
    # Optional keys: the ones every block may set but the per-case control rate, plus GenManip's launch variables, as its
    # OPTIONAL entry was.
    assert matrix_emit.block_keys('ebench') == (
        frozenset(EBENCH_REQUIRED),
        frozenset(matrix_emit._COMMON_OPTIONAL - {'control_hz', 'control_hz_source'}) | {'genmanip_environment'})
    assert {'control_hz', 'control_hz_source'} <= matrix_emit._COMMON_OPTIONAL
    for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
        assert 'ebench' not in table
    # The section moved whole: none of its names is left in the compiler.
    moved = ('emit_ebench', '_freeze_ebench', 'ebench_spec_check', 'EBENCH_ROLES', 'EBENCH_PINS',
             'EBENCH_TEACHER_INPUTS', 'EBENCH_CASE_KEYS', '_ebench_review_model', '_ebench_task', '_ebench_assets',
             '_ebench_checkpoint', '_ebench_policy')
    assert [name for name in moved if hasattr(matrix_emit, name)] == []
    assert (ebench_emit.ROLES, sorted(ebench_emit.PINS), ebench_emit.TEACHER_INPUTS[:3]) == (
        ('direct', 'oeh_review'), ['ebench', 'genmanip', 'genmanip_client', 'xpolicylab'],
        ['cam_overlook', 'cam_left_wrist', 'cam_right_wrist'])
    # At spec load the row checks nothing beyond the keys, as the compiler did: the block's roles, its review template
    # and the RoboDojo-only review settings (ebench_emit.ebench_spec_check) are still checked per case, at the top of emit.
    assert ebench_provider.spec_check({}, {}, ['direct', 'oeh_fast'], 'ebench') is None
    with pytest.raises(CompileError, match=r"benchmarks.ebench: EBench runs \['direct', 'oeh_review'\] only \(OEH "
                                           r"review mode\), not \['oeh_fast'\]"):
        ebench_emit.ebench_spec_check({}, {}, ['direct', 'oeh_fast'], 'ebench')
    # The one private compiler helper the section used has its own copy here: the same refusal.
    with pytest.raises(CompileError, match='^official EBench source not found: /nowhere/x$'):
        ebench_emit._existing('/nowhere/x', 'official EBench source')


def test_only_the_row_module_imports_ebenchs_compiler_part_and_the_host_imports_no_ebench_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.ebench_emit', 'oeh_eval.ebench_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.ebench_emit': {'oeh_eval.ebench_provider'}}
    import oeh_eval
    for host in ('matrix_emit.py', 'matrix.py'):
        path = Path(oeh_eval.__file__).parent / host
        assert {target for target in imported_modules(path, 'oeh_eval') if family(target) == 'ebench'} == set()
        # No table key, branch or call on the benchmark's name is left (R2.2): the string 'ebench' is no constant there.
        constants = {node.value for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                     if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert 'ebench' not in constants, host


def test_the_ebench_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit). The
    lookup imports none of the modules B7 took out of EBench's campaign identity either."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.ebench', 'oeh_eval.ebench_client', 'oeh_eval.ebench_emit', "
            "'oeh_eval.matrix_emit', 'oeh_eval.libero_official', 'oeh_eval.libero_openwam', 'oeh_eval.robotwin_launch'}; "
            "import oeh_eval.ebench_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import registry; registry.adapter_class('ebench', {'adapter': 'ebench'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.ebench', 'oeh_eval.ebench_client']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_ebench_row_is_refused_before_anything_runs():
    from oeh_eval import ebench_provider, matrix_emit
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('ebench2'), ValueError),
                        (lambda: registry.adapter_class('ebench2'), ValueError),
                        (lambda: matrix_emit.emitter_for('ebench2'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'ebench'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile (no table entry left)
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'ebench'"):
            matrix_emit.emitter_for('ebench')
        assert matrix_emit.spec_check_for('ebench') is None
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('ebench', {'adapter': 'ebench'})
    pending = Benchmark(**{**REGISTRY['ebench'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'ebench': pending}):
        for accessor in (matrix_emit.emitter_for, matrix_emit.spec_check_for, matrix_emit.freezer_for):
            with pytest.raises(CompileError, match='not wired yet'):
                accessor('ebench')
    with patch.object(ebench_provider, 'block_keys', None):  # half the surface: neither the row nor the tables
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('ebench')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.block_keys('ebench')
    # Two forms of one Provider: the row's surface and an entry in a table matrix_emit held for EBench before B7.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys), (matrix_emit.OPTIONAL, matrix_emit.block_keys),
                            (matrix_emit.EMITTERS, matrix_emit.spec_check_for)):
        with patch.dict(table, {'ebench': object()}):
            with pytest.raises(CompileError, match="'ebench' is compiled two ways"):
                accessor('ebench')
    with patch.object(ebench_provider, 'enabled', lambda cfg: False):  # the row's switch off for its own campaign
        with pytest.raises(ValueError, match=r'bench.ebench is off for this campaign config '
                                             r'\(ebench_provider.enabled\)'):
            registry.adapter_class('ebench', {'adapter': 'ebench'})
        assert plugins.HOST.service({'adapter': 'ebench'}, 'bench.adapter') is None


def test_g7_dispose_removes_the_ebench_rows_registration():
    from oeh_eval import ebench_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'adapter': 'ebench'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.ebench'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is ebench_provider
    assert activation.service('bench.adapter').adapter_of('ebench') is registry.adapter_class('ebench')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]


# --- RoboDojo (B8 plugin/l1-bench-robodojo): its compile part was the compiler's last section, "RoboDojo (final)", with
# four table entries (EMITTERS, FREEZERS as the "openwam" schema, REQUIRED, OPTIONAL), a module-level import of
# oeh_eval.robodojo, and four private helpers only that section used (_fmt, _existing, _official_sources,
# check_providers). It moved into oeh_eval.robodojo_emit, which only the row module imports; the three names other emitters
# use stayed in the kit. matrix.py's two branches on the name (a null wall_seconds, a GPU-bound runner) read the row's
# declared capabilities instead, and cli.py's `report --official` reaches the summarizer through the row.
# The keys trunk's matrix_emit.REQUIRED["robodojo"] held, and its OPTIONAL["robodojo"] beyond the keys every block may set.
ROBODOJO_REQUIRED = ("root", "xpolicylab_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
                     "policy_freeze", "checkpoint", "policy_dirs", "oeh_endpoint", "templates", "asset_manifest",
                     "identity_files", "control_hz", "env_cfg", "action_type", "max_chunk_steps", "inputs", "gpt_inputs")
ROBODOJO_OPTIONAL = {"assets_revision", "openwam_reference", "step_limit", "layout_selection", "observation_evidence",
                     "backend", "step_limit_override"}


def test_robodojo_is_compiled_through_its_row_and_the_compiler_holds_no_robodojo_entry_or_code():
    from oeh_eval import matrix_emit, robodojo_emit, robodojo_provider
    from oeh_eval.matrix_emit import CompileError
    row = plugins.manifest('robodojo')
    assert (row.module, row.enabled) == ('robodojo_provider', 'enabled')
    assert plugins.compiler('robodojo') == {member: getattr(robodojo_provider, member)
                                            for member in plugins.COMPILE_SURFACE}
    assert matrix_emit.emitter_for('robodojo') is robodojo_provider.emit
    assert matrix_emit.freezer_for('robodojo') is robodojo_provider.freeze
    assert matrix_emit.spec_check_for('robodojo') is robodojo_provider.spec_check
    assert matrix_emit.block_keys('robodojo') == (frozenset(ROBODOJO_REQUIRED),
                                                  frozenset(matrix_emit._COMMON_OPTIONAL | ROBODOJO_OPTIONAL))
    # The compiler's tables are empty: every benchmark is compiled by its row, and the "openwam" freezer RoboDojo froze
    # with is the row's freeze (the schema it is asked for is the row's name).
    assert (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL) == ({}, {}, {}, {})
    with pytest.raises(KeyError):
        matrix_emit.freezer_for('openwam')
    # The section moved whole: none of its names is left in the compiler; the kit keeps the three others use.
    moved = ('emit_robodojo', '_robodojo_policy', '_openwam_reference', 'robodojo_openwam_launch', '_openwam_block',
             'BACKEND_KEYS', '_backend_model', '_backend_launch_environment', 'robodojo_request_timeout', '_step_limit',
             'STEP_LIMIT_LABEL', 'step_limit_override', 'DEFAULT_OBSERVATION_EVIDENCE', '_fmt', '_existing',
             '_official_sources', 'check_providers', '_freeze_openwam')
    assert [name for name in moved if hasattr(matrix_emit, name)] == []
    assert [name for name in moved[:-1] if not hasattr(robodojo_emit, name)] == []
    assert {'CLIENT_MARGIN_SECONDS', 'check_first_decision', 'model_call_seconds'} <= set(matrix_emit.EMIT_KIT)
    assert robodojo_emit.CLIENT_MARGIN_SECONDS is matrix_emit.CLIENT_MARGIN_SECONDS
    assert robodojo_provider.spec_check({}, {}, ['direct', 'oeh_fast'], 'robodojo') is None
    with pytest.raises(CompileError, match='^official source not found: /nowhere/x$'):
        robodojo_emit._existing('/nowhere/x', 'official source')


def test_the_robodojo_freezer_keeps_the_check_the_compiler_made_for_the_openwam_freezer(tmp_path):
    """freeze_policy refused a frozen file whose hash is not the configuration hash the "openwam" freezer reported, for
    that freezer alone; the check is the row's freezer's now, with the same refusal at the same point (and a missing
    frozen file still fails where freeze_policy reads it)."""
    from oeh_eval import robodojo_emit
    from oeh_eval.matrix_emit import CompileError
    template, output = tmp_path / 'fast.template.json', tmp_path / 'fast.frozen.json'

    def frozen(reported, write=True):
        def freeze(template, output):
            if write:
                Path(output).write_text('{}\n', encoding='utf-8')
            return {} if reported is None else {'configuration_sha256': reported}
        return freeze

    from oeh_eval.record import sha_file
    with patch('oeh_policy.cli.freeze', frozen('0' * 64)):
        with pytest.raises(CompileError, match=f'^{output}: frozen file hash differs from the reported configuration hash$'):
            robodojo_emit.freeze_robodojo(template, output, tmp_path / 'python')
    output.unlink()
    with patch('oeh_policy.cli.freeze', frozen(None)):
        assert robodojo_emit.freeze_robodojo(template, output, tmp_path / 'python') == {}
    with patch('oeh_policy.cli.freeze', frozen(sha_file(output))):
        assert robodojo_emit.freeze_robodojo(template, output, tmp_path / 'python') == {
            'configuration_sha256': sha_file(output)}
    output.unlink()
    with patch('oeh_policy.cli.freeze', frozen('0' * 64, write=False)):  # left to freeze_policy's read
        assert robodojo_emit.freeze_robodojo(template, output, tmp_path / 'python') == {'configuration_sha256': '0' * 64}


def test_only_the_row_module_imports_robodojos_compiler_part_and_the_host_imports_no_robodojo_module():
    importers = {}
    for module, path in module_files().items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        for target in imported_modules(path, package) & {'oeh_eval.robodojo_emit', 'oeh_eval.robodojo_provider'}:
            importers.setdefault(target, set()).add(module)
    assert importers == {'oeh_eval.robodojo_emit': {'oeh_eval.robodojo_provider'}}
    import oeh_eval
    for host in ('matrix_emit.py', 'matrix.py', 'cli.py'):
        path = Path(oeh_eval.__file__).parent / host
        assert {target for target in imported_modules(path, 'oeh_eval') if family(target) == 'robodojo'} == set(), host
        # No table key, branch or call on the benchmark's name is left (R2.2): the string 'robodojo' is no constant there.
        constants = {node.value for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                     if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert 'robodojo' not in constants, host


def test_the_robodojo_row_module_is_light_and_a_campaign_lookup_imports_no_compiler():
    """The campaign loads the row to reach the adapter class; only a compile imports the emitter (and matrix_emit), and
    only `report --official` the summarizer."""
    import subprocess, sys
    code = ("import sys; heavy = {'oeh_eval.robodojo', 'oeh_eval.robodojo_emit', 'oeh_eval.robodojo_summary', "
            "'oeh_eval.matrix_emit', 'oeh_eval.matrix'}; "
            "import oeh_eval.robodojo_provider; first = sorted(heavy & set(sys.modules)); "
            "from oeh_eval import plugins, registry; plugins.capabilities('robodojo'); "
            "registry.adapter_class('robodojo', {'benchmark': 'robodojo'}); "
            "print(first, sorted(heavy & set(sys.modules)))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip()
    assert result == "[] ['oeh_eval.robodojo']"


def test_g5_an_unknown_gone_pending_switched_off_or_half_declared_robodojo_row_is_refused_before_anything_runs():
    from oeh_eval import matrix_emit, robodojo_provider
    from oeh_eval.matrix_emit import CompileError
    for call, error in ((lambda: plugins.compiler('robodojo2'), ValueError),
                        (lambda: registry.adapter_class('robodojo2'), ValueError),
                        (lambda: matrix_emit.emitter_for('robodojo2'), CompileError)):
        with pytest.raises(error, match='unsupported|no matrix emitter'):
            call()
    without = {name: item for name, item in REGISTRY.items() if name != 'robodojo'}
    with patch.dict(REGISTRY, without, clear=True):  # the row is gone: no campaign, no compile (no table entry left)
        with pytest.raises(CompileError, match="no matrix emitter for adapter 'robodojo'"):
            matrix_emit.emitter_for('robodojo')
        assert matrix_emit.spec_check_for('robodojo') is None
        with pytest.raises(ValueError, match='unsupported'):
            registry.adapter_class('robodojo', {'benchmark': 'robodojo'})
        assert plugins.declaring('gpu_binding') == plugins.declaring('unbounded_wall') == ()
    pending = Benchmark(**{**REGISTRY['robodojo'].__dict__, 'status': 'adapter_pending'})
    with patch.dict(REGISTRY, {'robodojo': pending}):
        for accessor in (matrix_emit.emitter_for, matrix_emit.spec_check_for, matrix_emit.freezer_for):
            with pytest.raises(CompileError, match='not wired yet'):
                accessor('robodojo')
    with patch.object(robodojo_provider, 'block_keys', None):  # half the surface: neither the row nor the tables
        with pytest.raises(ValueError, match=r'declares \[.*\] of the compile surface'):
            plugins.compiler('robodojo')
        with pytest.raises(CompileError, match='of the compile surface'):
            matrix_emit.block_keys('robodojo')
    # Two forms of one Provider: the row's surface and an entry in a table matrix_emit held for RoboDojo before B8.
    for table, accessor in ((matrix_emit.EMITTERS, matrix_emit.emitter_for), (matrix_emit.FREEZERS, matrix_emit.freezer_for),
                            (matrix_emit.REQUIRED, matrix_emit.block_keys), (matrix_emit.OPTIONAL, matrix_emit.block_keys),
                            (matrix_emit.EMITTERS, matrix_emit.spec_check_for)):
        with patch.dict(table, {'robodojo': object()}):
            with pytest.raises(CompileError, match="'robodojo' is compiled two ways"):
                accessor('robodojo')
    with patch.object(robodojo_provider, 'enabled', lambda cfg: False):  # the row's switch off for its own campaign
        with pytest.raises(ValueError, match=r'bench.robodojo is off for this campaign config '
                                             r'\(robodojo_provider.enabled\)'):
            registry.adapter_class('robodojo', {'benchmark': 'robodojo'})
        assert plugins.HOST.service({'benchmark': 'robodojo'}, 'bench.adapter') is None
    # A declared capability outside its type is refused where it is read, before a spec loads or a runner starts.
    with patch.object(robodojo_provider, 'GPU_BINDING', 1):
        with pytest.raises(ValueError, match='bench.robodojo: capability gpu_binding must be bool'):
            plugins.declaring('gpu_binding')
    with pytest.raises(ValueError, match="unknown bench capability 'gpu'"):
        plugins.declaring('gpu')


def test_g7_dispose_removes_the_robodojo_rows_registration():
    from oeh_eval import robodojo_provider
    before = plugins.HOST.activations()
    activation = plugins.HOST.activate({'benchmark': 'robodojo'})
    held = activation.registrations()
    assert held['plugins'] == ['bench.robodojo'] and list(held['services']) == ['bench.adapter']
    assert activation.service('bench.adapter') is robodojo_provider
    assert activation.service('bench.adapter').adapter_of('robodojo') is registry.adapter_class('robodojo')
    activation.dispose()
    assert activation.registrations() == NOTHING
    assert plugins.HOST.activations() == before
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('bench.adapter')
    activation.dispose()  # idempotent
    assert [row.id for row in plugins.HOST.plugins()] == [f'bench.{name}' for name in REGISTRY]


def test_the_matrix_reads_robodojos_two_facts_from_its_row_not_its_name():
    """matrix.py named RoboDojo twice until B8: a null defaults.wall_seconds only for a RoboDojo-only spec, and
    GPU_BINDING = frozenset({"robodojo"}). Both read the row's declared capabilities now, with the same refusal texts;
    with the declaration moved to another row, the same checks follow it (R11.1: a check that reads the name instead
    turns this red; trunk's lines put back verbatim also turn the host-constant check red, test_only_the_row_module_...)."""
    from oeh_eval import matrix, robodojo_provider, robotwin_provider
    from oeh_eval.matrix import CompileError, _unbounded_wall, check_gpu_binding
    assert plugins.declaring('unbounded_wall') == plugins.declaring('gpu_binding') == ('robodojo',)
    assert matrix.GPU_BINDING == 'gpu_binding' and matrix.GPU_BINDING in CAPABILITY_KEYS
    assert _unbounded_wall({'robodojo'}) and not _unbounded_wall(set())
    assert not _unbounded_wall({'robodojo', 'robotwin'}) and not _unbounded_wall({'RoboDojo'})  # spec keys as written
    lock = {'benchmarks': {'robodojo': {'adapter': 'robodojo'}, 'robotwin': {'adapter': 'robotwin'}}}
    one = {'gpu_model': 'NVIDIA L40S', 'driver_version': '580.126.09', 'gpus': [{}]}
    check_gpu_binding(lock, [{'benchmark': 'robodojo'}], 0, live=lambda: one)
    with pytest.raises(ValueError, match=r"^--gpu binds a runner to one GPU for \['robodojo'\] only; \['robotwin'\] "
                                         r"would still run on the lock's policy_gpu/env_gpu$"):
        check_gpu_binding(lock, [{'benchmark': 'robotwin'}], 0, live=lambda: one)
    with patch.object(robodojo_provider, 'GPU_BINDING', False), patch.object(robodojo_provider, 'UNBOUNDED_WALL', False), \
            patch.object(robotwin_provider, 'GPU_BINDING', True, create=True), \
            patch.object(robotwin_provider, 'UNBOUNDED_WALL', True, create=True):
        assert not _unbounded_wall({'robodojo'}) and _unbounded_wall({'robotwin'})
        check_gpu_binding(lock, [{'benchmark': 'robotwin'}], 0, live=lambda: one)
        with pytest.raises(ValueError, match=r"for \['robotwin'\] only; \['robodojo'\] would still run"):
            check_gpu_binding(lock, [{'benchmark': 'robodojo'}], 0, live=lambda: one)
    assert issubclass(CompileError, ValueError)


def test_report_official_reaches_robodojos_summarizer_through_the_row(tmp_path):
    """cli.py imported oeh_eval.robodojo and robodojo_summary to run `report --official` on a RoboDojo config; it asks the
    config's row for its optional official_summary now (registry.official_summary), with the same refusal for every
    other benchmark."""
    from oeh_eval import robodojo_provider
    robodojo, robotwin = tmp_path / 'robodojo.json', tmp_path / 'robotwin.json'
    robodojo.write_text('{"benchmark": "robodojo"}', encoding='utf-8')
    robotwin.write_text('{"adapter": "robotwin"}', encoding='utf-8')
    assert registry.official_summary(robodojo) is robodojo_provider.official_summary
    assert registry.official_summary(robotwin) is None
    assert [name for name in REGISTRY if plugins.official_summary(name) is not None] == ['robodojo']
    assert plugins.official_summary('nowhere') is None
    calls = []
    with patch('oeh_eval.robodojo_summary.run_official_summary', lambda root, campaign: calls.append((root, campaign))
               or tmp_path / 'summary.json'):
        config = type('Config', (), {'root': tmp_path / 'RoboDojo'})()
        assert robodojo_provider.official_summary(config, tmp_path / 'campaign') == tmp_path / 'summary.json'
    assert calls == [(tmp_path / 'RoboDojo', tmp_path / 'campaign')]


def test_no_bench_row_module_imports_another_rows_module():
    """R1.3 (A4's import finding oeh_eval.robotwin_provider -> oeh_eval.plugins.bench, fixed in B3): what every row serves
    from the registry's data (named, adapter_of, capabilities_of) is the definition's, oeh_eval.plugins; no row's module
    imports another row's module, any import statement anywhere counted."""
    import importlib
    import oeh_eval
    root = Path(oeh_eval.__file__).parent
    modules = {f'oeh_eval.{row.module}' for row in plugins.HOST.plugins()}
    found = set()
    for module in sorted(modules):
        package = module.rpartition('.')[0]
        path = root / (module.split('.', 1)[1].replace('.', '/') + '.py')
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                base = node.module
                if node.level:
                    parts = package.split('.')
                    base = '.'.join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
                targets = {base, *(f'{base}.{alias.name}' for alias in node.names)}
            elif isinstance(node, ast.Import):
                targets = {alias.name for alias in node.names}
            else:
                continue
            found |= {(module, target) for target in (targets & modules) - {module}}
    assert found == set()
    for module in sorted(modules):
        served = importlib.import_module(module)
        assert (served.named, served.adapter_of, served.capabilities_of) == \
            (plugins.named, plugins.adapter_of, plugins.capabilities_of), module


def test_a_providers_compile_part_imports_only_the_public_emit_kit():
    """B2 left robotwin_emit on matrix_emit's private helpers until a second Provider showed which ones are shared; the
    LIBERO family's needs the same ones (B3), so they are public now, listed in matrix_emit.EMIT_KIT. RoboCasa365's (B4)
    adds HEX40, the revision form EBench's emitter uses too. RoboCasa GR1's (B5) needed no new name: the private
    _official_sources it took moved into robocasa_gr1_matrix (GR1 used only its file-hashing half). VLABench's (B6), the
    compiler's own section until then, needed none either. EBench's (B7), also the compiler's own section, used HEX40
    (in the kit since B4) and one private helper, _existing, which ebench_emit copies rather than the kit taking a
    private name. RoboDojo's (B8), the compiler's last section, needed no new name either: the three names of the section
    other emitters use (CLIENT_MARGIN_SECONDS, check_first_decision, model_call_seconds) were in the kit already, and
    the private helpers it used (_fmt, _existing, _official_sources, check_providers) were its alone and moved with it.
    A bench Provider's compile part imports from the compiler only names of the kit, every one public and defined
    there."""
    from oeh_eval import matrix_emit
    assert len(set(matrix_emit.EMIT_KIT)) == len(matrix_emit.EMIT_KIT)
    assert [name for name in matrix_emit.EMIT_KIT if name.startswith('_') or not hasattr(matrix_emit, name)] == []
    taken = {}
    for module, path in module_files().items():
        if module.startswith('oeh_eval.') and family(module) in plugins.PROVIDERS:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.ImportFrom) and node.module in ('matrix_emit', 'oeh_eval.matrix_emit'):
                    taken.setdefault(module, set()).update(alias.name for alias in node.names)
    assert set(taken) == {'oeh_eval.robotwin_emit', 'oeh_eval.libero_emit', 'oeh_eval.robocasa365_emit',
                          'oeh_eval.robocasa_gr1_matrix', 'oeh_eval.vlabench_emit', 'oeh_eval.ebench_emit',
                          'oeh_eval.robodojo_emit'}
    assert {module: sorted(names - set(matrix_emit.EMIT_KIT)) for module, names in taken.items()} == \
        {'oeh_eval.robotwin_emit': [], 'oeh_eval.libero_emit': [], 'oeh_eval.robocasa365_emit': [],
         'oeh_eval.robocasa_gr1_matrix': [], 'oeh_eval.vlabench_emit': [], 'oeh_eval.ebench_emit': [],
         'oeh_eval.robodojo_emit': []}


# G8 (plugin protocol R10.1-R10.3): a row whose Provider is a module of its own has a `## <id>` section in the README of that
# module's directory, with the five sections and Model Experience's three H4s. Empty since B8 (RoboDojo's, the last row the
# shared oeh_eval.plugins.bench served): every row has its contract.
README_PENDING = set()
CONTRACT = ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
            '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work')


def test_g8_each_own_provider_row_has_its_readme_contract():
    import oeh_eval
    package = Path(oeh_eval.__file__).parent
    rows = {row.id: row for row in plugins.HOST.plugins()}
    assert set(rows) - README_PENDING == {f'bench.{name}' for name in plugins.PROVIDERS}
    assert README_PENDING <= set(rows)
    for name, module in plugins.PROVIDERS.items():
        text = (package / Path(*module.split('.')).parent / 'README.md').read_text(encoding='utf-8')
        section = text.split(f'\n## bench.{name}\n', 1)[1].split('\n## ', 1)[0]
        assert [line for line in section.splitlines() if line.startswith('#')] == list(CONTRACT), name
        experience = section.split('### Model Experience', 1)[1].split('\n### ', 1)[0]
        assert 'None, as ' in experience or 'Indirectly, through ' in experience, name
