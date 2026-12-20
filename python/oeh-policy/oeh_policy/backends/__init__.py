"""Policy backends: the model that turns the runtime's observation into an action chunk, behind one service.

The frozen configuration selects one by `backend.plugin` (a name: `openwam`, `wallx`, or the full row id `backend.wallx`);
without the key the backend is `backend.openwam`, the path every frozen configuration before this seam took, unchanged.
A backend distribution registers an entry point in the group `oeh_policy.backends`; on a node that does not pip-install
it, a package `oeh_backend_<name>` on PYTHONPATH is discovered by the same name (plugins.registry.discover).

A backend is a module (row kind `backend`, service `policy.backend`), or a class under oeh_policy.model.load_backend's
contract (`cls(cfg, model_cfg)` with `official_arguments()`, the model object itself; the row's code is backends.classes,
which resolves to load_backend, and its capabilities are its manifest's `capabilities`, the full CAPABILITY_KEYS with fixed
values, or none: docs/plugin-protocol.md R1.8, host addition A5). A module has:

    enabled(cfg) -> bool                 selected by this configuration
    validate_config(cfg)                 its own block, checked by validate_config whether selected or not
    official_arguments(cfg, model_cfg)   identity checks against the frozen configuration; what report_policy records
    build(cfg, official, model_cfg)      the model object the runtime drives: reset(), update_obs(obs), get_action() -> rows,
                                         optional recover_session(), set_request_timeout(), abort_inference(), record_frame()
    REPORT_ENTRY (optional)              the `entry` runtime-config-policy.json records; default "openwam_model".
                                         oeh_policy.model reads it from every row, class rows too (backends.classes)
    capabilities(cfg) -> dict            exactly CAPABILITY_KEYS; what the runtime, a takeover program or a guard may branch on
                                         instead of on the backend's name
    SERVING (optional)                   {compute.serving mode: entry of that mode's runtime-config report}: a backend the
                                         evaluator's serving reaches (oeh_eval.serving), backend.openwam's exclusive / shared
    PARTS (optional)                     {role: module}: the modules beyond the row's own that implement the backend, wherever
                                         their files live; the row owns them (backend.openwam: protocol, serving, shared
                                         service). Declared facts for its tests and README: no host code reads either
    EVENTS (optional)                    {role in EVENT_ROLES: kind}: the event-sidecar kinds the policy runtime writes when
                                         the backend's serving transport fails, which the evaluator counts by role
                                         (backend.openwam: shared_openwam_retry, shared_openwam_failure; the evaluator's
                                         copy is oeh_eval.serving.EVENTS)

The model object is handed to the runtime as it is: a backend that wants the runtime to see something new adds a capability,
not an attribute the runtime discovers. A module row declares its capabilities by capabilities(cfg) only: one whose manifest
carries `capabilities` too is refused, as a module exporting both backend forms is (R1.8). per_step_head_frame(cfg, environ)
is the policy gateway's one rule for per-step head images: the launch switch OEH_ACK_HEAD_FRAME=1, else the capability.
"""
from __future__ import annotations

DEFAULT = 'backend.openwam'
SERVICE = 'policy.backend'

# The declared facts a caller may read instead of branching on a name. Each is a property of the backend's contract, not
# an observation from one task line (those stay in the failure libraries).
CAPABILITY_KEYS = {
    'chunk_steps': int,                    # rows one get_action() returns at most
    'gripper_command_continuous': bool,    # the gripper command is a continuous opening, not open/close
    'keyframe_memory_client_side': bool,   # the backend keeps episode memory in this process (the server is stateless)
    'per_step_head_frame': bool,           # the gateway forwards every native step's head image to record_frame()
}

# The roles of a backend's serving events (EVENTS): the evaluator's campaign counts the event-sidecar rows of these roles,
# never a backend's event names (docs/plugin-protocol.md R2.2; module C3). transport_retry: the runtime started a recovery
# cycle after a transport failure and the attempt goes on (three mark it affected by the infrastructure); transport_failure:
# it did not recover, and an attempt without a valid native result is sealed aborted, infrastructure.
EVENT_ROLES = ('transport_retry', 'transport_failure')


def selected_id(cfg) -> str:
    plugin = (cfg.get('backend') or {}).get('plugin')
    if not plugin:
        return DEFAULT
    return plugin if plugin.startswith('backend.') else f'backend.{plugin}'


def validate_block(cfg):
    """The `backend` block's shape; the selected backend's validator checks the rest."""
    block = cfg.get('backend')
    if block is None:
        return
    if not isinstance(block, dict) or not isinstance(block.get('plugin'), str) or not block['plugin']:
        raise ValueError('backend takes {plugin: name, ...}')
    from .. import plugins
    from ..plugins.registry import discover
    why = discover(selected_id(cfg))
    rows = [row for row in plugins.providers(SERVICE, kind='backend') if row.id == selected_id(cfg)]
    if not rows:
        known = sorted(row.id for row in plugins.providers(SERVICE, kind='backend'))
        raise ValueError(f'no policy backend plugin {selected_id(cfg)!r}; known: {known}' + (f'; {why}' if why else ''))
    for row in rows:
        _manifest_capabilities(row)


def check_capabilities(row_id, declared):
    """Refuse declared capabilities that are not exactly CAPABILITY_KEYS with values of their types."""
    if not isinstance(declared, dict) or set(declared) != set(CAPABILITY_KEYS):
        shown = sorted(declared) if isinstance(declared, dict) else repr(declared)
        raise ValueError(f'{row_id} declares {shown}, not {sorted(CAPABILITY_KEYS)}')
    for key, kind in CAPABILITY_KEYS.items():
        if type(declared[key]) is not kind:
            raise ValueError(f'{row_id}: capability {key} must be {kind.__name__}')


def _manifest_capabilities(row):
    """A backend row's manifest `capabilities`: None, or the full locked set on a class row (backends.classes). A module
    row returns its capabilities from capabilities(cfg); declaring them in its manifest too is refused (R1.8), because one
    of the two would be read and the other silently dropped."""
    if row.capabilities is None:
        return None
    from .. import plugins
    if not getattr(plugins.HOST.module(row), 'CLASS_CONTRACT', False):
        raise ValueError(f'{row.id} is a module row: it returns its capabilities from capabilities(cfg), and its manifest '
                         f'may not declare them too (R1.8)')
    check_capabilities(row.id, row.capabilities)
    return row.capabilities


def select(cfg):
    """The module of the backend this configuration selects."""
    from .. import plugins
    from ..plugins.registry import discover
    wanted = selected_id(cfg)
    why = discover(wanted)
    for row in plugins.providers(SERVICE, kind='backend'):
        if row.id == wanted:
            return plugins.HOST.module(row)
    raise ValueError(f'no policy backend plugin {wanted!r}' + (f'; {why}' if why else ''))


def capabilities(cfg) -> dict | None:
    """The selected backend's declared capabilities: a module row's capabilities(cfg), or a class row's manifest
    `capabilities` (oeh_policy.backends.classes); None for a class row whose manifest declares none, and then a Consumer
    does what it did before the seam."""
    from .. import plugins
    module = select(cfg)
    _manifest_capabilities(plugins.HOST.manifest(selected_id(cfg)))
    declared = module.capabilities(cfg)
    if declared is None and getattr(module, 'CLASS_CONTRACT', False):
        return None
    check_capabilities(selected_id(cfg), declared)
    return dict(declared)


# The gateway's launch switch for per-step head images (the WallX level's launch environment: oeh_eval.matrix_emit
# writes "1" for every benchmarks.robodojo.backend block). Read only by per_step_head_frame; retired once every backend
# that takes head frames declares the capability (backends/README.md, Known Limitations).
HEAD_FRAME_ENV = 'OEH_ACK_HEAD_FRAME'
HEAD_FRAME_ON = '1'  # the one value the gateway has read as "on"; any other value, empty included, is not the switch


def per_step_head_frame(cfg, environ) -> bool:
    """Whether the gateway forwards every native step's head image to the backend (oeh_policy.deploy; module C2). The
    one rule, in this order (coordinator ruling 2026-11-12: the launch switch first, so that every combination of switch
    and capability acknowledges exactly as before the rule moved here):

    1. HEAD_FRAME_ENV is set to HEAD_FRAME_ON in `environ`: True, whatever the row declares.
    2. Otherwise the selected row's declared per_step_head_frame (a module row's capabilities(cfg), backend.openwam's
       False among them, or a class row's manifest `capabilities`).
    3. Otherwise False: no frozen configuration, or a row that declares no capabilities (a class row the registry
       built from an entry point or a discovered package, backend.wallx today).

    Any other value of HEAD_FRAME_ENV ("0", "true", empty) is not the switch and falls through to 2, as the gateway
    always read it: it never turned off a capability. So the capability decides whenever the launch does not set the
    switch, and a backend that declares per_step_head_frame needs no launch variable.

    `cfg` is the frozen configuration (None: none is named), or a function of no arguments that reads it; the function
    is called only when the switch is not on, so a launch with the switch reads no configuration here, as before."""
    if environ.get(HEAD_FRAME_ENV) == HEAD_FRAME_ON:
        return True
    if callable(cfg):
        cfg = cfg()
    if not cfg:
        return False
    declared = capabilities(cfg)
    return bool(declared and declared['per_step_head_frame'])
