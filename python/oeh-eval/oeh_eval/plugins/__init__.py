"""The evaluator's plugins, on the host oeh-plugins provides: one row of kind `bench` per registered benchmark.

The benchmark registry (oeh_eval.benchmarks) stays the pure-data source every reader uses; this module is how the campaign
reaches an adapter: by the row `bench.<name>` that provides `bench.adapter`, never by importing the adapter module. The rows
are derived from the registry on every call, so a test that patches REGISTRY sees its rows change.

Events (charter §3.4), for the campaign's launch and judge stages; no listener yet in this tree:
    bench/launch_env  (collect) (config) -> {variable: value}: what a plugin adds to the frozen launch environment
    bench/judge       (collect) (episode, result) -> finding: what a plugin notes about a judged episode

A row's module is a Provider in the function form (plugin protocol R1.8 b). Every row has
    enabled(cfg) (enabled_<name> on a module serving several rows)   on for the campaign config that names its benchmark
    adapter_of(name) -> type                                the CampaignAdapterConfig class the registry names
    capabilities_of(name) -> dict                           the locked CAPABILITY_KEYS, declared facts
The last two read only declared data (the registry entry, and the capabilities a Provider module declares as constants,
PROVIDER_DECLARED), so every row's module takes the same ones from this definition (named, adapter_of, capabilities_of
below; R1.3: what several Providers share is the definition's, not one Provider's).
A benchmark whose Provider has a module of its own (PROVIDERS) adds the matrix compiler's part, COMPILE_SURFACE, so
that oeh_eval.matrix_emit compiles it without importing it:
    emit(ctx, case) -> matrix_emit.Emitted                  one frozen panel case -> campaign config + frozen policy configs
    freeze(template, output, python) -> dict                the freezer of the policy schema named like the benchmark
    spec_check(spec, block, declared, name) -> None         the spec block's conditions, when the spec loads (CompileError)
    block_keys(common) -> (required, optional)              the block's keys; `common` is what every benchmark block may set
A module may also serve
    official_summary(config, campaign) -> Path              `oeh-eval report --official`: the benchmark's own summary of
                                                            existing attempts (optional; RoboDojo's only)
A module may serve several rows (the LIBERO family's oeh_eval.libero_provider: libero, libero_plus, libero_pro); each
row then has its own switch, enabled_<name>, so a campaign config activates one row only (R3.2). Since B8 every
registered benchmark has a Provider module of its own; oeh_eval.plugins.bench serves, from the registry's data, a
benchmark registered before its Provider PR gives it one.
"""
from __future__ import annotations

import importlib

from oeh_plugins import COLLECT, Host, Manifest

EVENTS = {'bench/launch_env': COLLECT, 'bench/judge': COLLECT}
SERVICE = 'bench.adapter'

# What a campaign may read of a benchmark instead of branching on its name (charter §2.3). Declared facts of the registry
# entry, nothing measured: the key set is locked by capabilities().
CAPABILITY_KEYS = {
    'success_semantics': str,   # 'official': the benchmark's own judge decides success; no proxy judge in this tree
    'scored': bool,             # the native judge reports partial credit beside success
    'review': bool,             # oeh_policy review mode is implemented for it
    'campaign_schema': str,     # which campaign config schema its adapter loads
    'embodiment': str,          # the oeh_policy.profiles profile it requires
    # Declared by the Provider module (PROVIDER_DECLARED), not the registry entry; false where a module declares none:
    'unbounded_wall': bool,     # a campaign may run an episode without a wall-clock budget (matrix spec's null
                                # defaults.wall_seconds, matrix.load_spec)
    'gpu_binding': bool,        # an attempt runs on the GPU a bound runner names (matrix run --gpu, matrix.GPU_BINDING)
}
# The capabilities a Provider module declares itself, each as a module constant named like the key in upper case (a fixed
# value; absent: False). What a Consumer reads instead of a benchmark's name (R1.7): matrix.load_spec (unbounded_wall)
# and matrix.check_gpu_binding (gpu_binding), which named RoboDojo until B8.
PROVIDER_DECLARED = ('unbounded_wall', 'gpu_binding')


def row_id(name) -> str:
    return f'bench.{name}'


# The benchmarks whose Provider is a module of its own (under oeh_eval): its row names that module. Every other row names the
# shared oeh_eval.plugins.bench, which serves the registry's data for all of them.
PROVIDERS = {'robotwin': 'robotwin_provider',
             'libero': 'libero_provider', 'libero_plus': 'libero_provider', 'libero_pro': 'libero_provider',
             'robocasa365': 'robocasa365_provider', 'robocasa_gr1': 'robocasa_gr1_provider',
             'vlabench': 'vlabench_provider', 'ebench': 'ebench_provider', 'robodojo': 'robodojo_provider'}
# What a Provider module adds for the matrix compiler (see the module docstring): all four members, or none.
COMPILE_SURFACE = ('emit', 'freeze', 'spec_check', 'block_keys')


def switch(name) -> str:
    """The name of a row's switch on its module: `enabled` on a module that serves this one benchmark, `enabled_<name>` on
    a module that serves several (oeh_eval.plugins.bench, oeh_eval.libero_provider), each row on for its benchmark only."""
    own = PROVIDERS.get(name)
    return 'enabled' if own is not None and list(PROVIDERS.values()).count(own) == 1 else f'enabled_{name}'


def _rows():
    from ..benchmarks import REGISTRY
    rows = []
    for benchmark in REGISTRY.values():
        rows.append(Manifest(row_id(benchmark.name), PROVIDERS.get(benchmark.name, 'plugins.bench'), kind='bench',
                             provide=(SERVICE,), enabled=switch(benchmark.name), validate=None))
    return tuple(rows)


HOST = Host('oeh_eval', EVENTS, _rows)


# --- what every row's module serves from the registry's data (R1.3: owned by the definition, not by one Provider)

def named(cfg):
    """The benchmark a campaign config names: `adapter`, or `benchmark` for schema v2."""
    return cfg.get('adapter', cfg.get('benchmark')) if isinstance(cfg, dict) else None


def adapter_of(name) -> type:
    """The CampaignAdapterConfig class the registry names for a wired benchmark (imported only now)."""
    from ..benchmarks import REGISTRY
    benchmark = REGISTRY.get(name)
    if benchmark is None:
        raise ValueError(f'unsupported benchmark adapter: {name!r}')
    if benchmark.status != 'wired':
        raise ValueError(f'benchmark adapter {name!r} is registered but not wired yet ({benchmark.status})')
    module, _, attribute = benchmark.adapter.partition(':')
    return getattr(importlib.import_module(module), attribute)


def capabilities_of(name) -> dict:
    """The registry entry's facts, and the ones the row's Provider module declares (PROVIDER_DECLARED)."""
    from ..benchmarks import REGISTRY
    benchmark = REGISTRY[name]
    module = HOST.module(manifest(name))
    return {'success_semantics': 'official', 'scored': benchmark.scored, 'review': benchmark.review,
            'campaign_schema': benchmark.campaign_schema, 'embodiment': benchmark.embodiment,
            **{key: getattr(module, key.upper(), False) for key in PROVIDER_DECLARED}}


# --- the Consumers' side

def manifest(name):
    """The row of a registered id (exact: configs are emitted with registered names, never an alias)."""
    try:
        return HOST.manifest(row_id(name)) if isinstance(name, str) else None
    except KeyError:
        return None


def adapter(name, cfg=None) -> type:
    """The campaign adapter class a frozen config names, through its row. With the config, the row must be on for it: a
    campaign never runs on a row whose switch is off (refused before anything starts)."""
    row = manifest(name)
    if row is None:
        raise ValueError(f'unsupported benchmark adapter: {name!r}')
    if cfg is not None and not HOST.attr(row, row.enabled)(cfg):
        raise ValueError(f'{row.id} is off for this campaign config ({row.module}.{row.enabled}); nothing runs')
    return HOST.attr(row, 'adapter_of')(name)


def compiler(name) -> dict | None:
    """The matrix-compile surface the row of `name` provides ({member: function} over COMPILE_SURFACE), or None when its
    Provider declares none (the compiler's own tables still hold that benchmark). Refused (ValueError) for an id with no
    row, a benchmark registered but not wired, and a Provider that declares only part of the surface: a benchmark is
    compiled wholly by its Provider or wholly by the compiler, never half by each."""
    row = manifest(name)
    if row is None:
        raise ValueError(f'unsupported benchmark adapter: {name!r}')
    module = HOST.module(row)
    declared = [member for member in COMPILE_SURFACE if callable(getattr(module, member, None))]
    if not declared:
        return None
    if declared != list(COMPILE_SURFACE):
        raise ValueError(f'{row.id} declares {declared} of the compile surface, not all of {list(COMPILE_SURFACE)}')
    from ..benchmarks import REGISTRY
    if REGISTRY[name].status != 'wired':
        raise ValueError(f'benchmark adapter {name!r} is registered but not wired yet ({REGISTRY[name].status})')
    return {member: getattr(module, member) for member in COMPILE_SURFACE}


def capabilities(name) -> dict:
    row = manifest(name)
    if row is None:
        raise ValueError(f'unsupported benchmark adapter: {name!r}')
    declared = HOST.attr(row, 'capabilities_of')(name)
    if set(declared) != set(CAPABILITY_KEYS):
        raise ValueError(f'{row.id} declares {sorted(declared)}, not {sorted(CAPABILITY_KEYS)}')
    for key, kind in CAPABILITY_KEYS.items():
        if type(declared[key]) is not kind:
            raise ValueError(f'{row.id}: capability {key} must be {kind.__name__}')
    return dict(declared)


def declaring(key) -> tuple:
    """The registered benchmarks whose row declares the capability `key` true, in registration order: what a Consumer
    reads instead of a list of benchmark names (R1.7). Each row's capabilities are checked (capabilities())."""
    from ..benchmarks import REGISTRY
    if key not in CAPABILITY_KEYS:
        raise ValueError(f'unknown bench capability {key!r}; declared: {sorted(CAPABILITY_KEYS)}')
    return tuple(name for name in REGISTRY if capabilities(name)[key] is True)


def official_summary(name):
    """The row's `official_summary(config, campaign)` (an optional member), or None: no row for that name, or a
    Provider that has none."""
    row = manifest(name)
    return None if row is None else getattr(HOST.module(row), 'official_summary', None)


emit, collect = HOST.emit, HOST.collect
