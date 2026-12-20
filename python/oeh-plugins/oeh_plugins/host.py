"""The plugin host. It follows Cordis as DeepSeek Harness uses it, with the OEH Kernel's own simplifications.

Kept from Cordis: a plugin declares the services it injects and provides, others reach it by service name instead of
importing it, activation comes from availability and not from load order, and an event's dispatch mode is part of its
contract. A row of a bundle addresses a plugin by id.

Left out, as the Kernel's FiberTree does: reload, async disposal and scoped services. A policy configuration is frozen for
an episode, so what a runtime composes never changes during it. The calls below (service, emit, validate, check ...) keep no
state in the host: each is a pure function of the configuration, which also keeps a test's stub runtime working. One more
difference is on purpose: Cordis leaves a plugin with a missing service pending; a frozen evaluation must not quietly run
without a part it asked for, so check() refuses the configuration.

The lifecycle is the one stateful part, and only for a caller that asks for it: activate(cfg) applies the active plugins in
dependency order and returns an Activation (lifecycle.py) that owns every registration they made (services, listeners,
disposers, subprocesses, the binding's registry entries); its dispose() undoes them in reverse. A plugin may name an
`apply(ctx, cfg)` and a `dispose(ctx)` hook in its manifest; one that names neither is still applied and disposed by the host.

A manifest may carry a `config_schema` (config_schema.py: a dependency-free subset of JSON Schema): the schema is checked when
the manifest is built, and Manifest.check_config refuses a row's config outside it. The binding calls it on every row before
it lowers the rows, so a wrong config is refused before any validator and any apply; a plugin without a schema is checked
as before, by its own validator only.

check() also refuses a configuration in which two active plugins provide one service (R3.2, A3), and snapshot(cfg)
(snapshot.py) describes a configuration as data without running anything: its rows, services, missing injects and listeners.

A manifest may carry `capabilities` (A5): the fixed capabilities a service-class Provider declares (docs/plugin-protocol.md
R1.8), checked here for their shape only (lower-case keys, scalar values). Which keys a service takes is its Service
Definition's rule, and its consumer reads them (oeh_policy.backends.capabilities); the host only carries them and writes
them into the manifest's document.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from importlib import import_module
import math
import re
from typing import Callable, Mapping, Sequence

from .config_schema import check_schema, violation
from .lifecycle import Activation, ApplyError, _summary, dependency_order
from .snapshot import build as _snapshot

# Dispatch modes, as in docs/cordis-primer: emit calls every listener; waterfall passes a value through them (a pipe, not
# Cordis's middleware: no listener here needs to wrap a later one); bail stops at the first answer other than None;
# collect returns every answer.
EMIT, WATERFALL, BAIL, COLLECT = 'emit', 'waterfall', 'bail', 'collect'
MODES = (EMIT, WATERFALL, BAIL, COLLECT)

# What a plugin is for. A kind names the contract its module honours (the consumer documents each); it is what a
# bundle white-list filters on (an evaluation configuration admits perception, never truth).
KINDS = ('method', 'backend', 'perception', 'truth', 'bench')

# A capability key, as the shared schema's `capabilities.propertyNames` spells it; a value is a JSON scalar.
CAPABILITY_KEY = re.compile(r'[a-z][a-z0-9_]*')


@dataclass(frozen=True)
class Manifest:
    id: str
    module: str  # under `package`; imported on first use, because the host's callers are what the plugins import
    package: str | None = None  # None: the host's own package; '' : `module` is absolute (a plugin from another distribution)
    kind: str = 'method'
    inject: tuple = ()
    provide: tuple = ()
    enabled: str = 'enabled'
    validate: str | None = 'validate_config'
    phase: str = 'review'  # which pass of the consumer's validate_config runs the validator; the passes keep the first error
    # of a configuration wrong in several ways, which is why they do not follow the rows
    queries: dict = field(default_factory=dict)  # action kind -> (function name, reply key)
    modes: tuple = ()  # motion modes of its own; the module has what the consumer's MOTION_API names
    client: str | None = None  # a wrapper of the native side's model client (not configuration-bound: that process has none)
    on: dict = field(default_factory=dict)  # event -> function name in the module
    # Lifecycle hooks, by function name in the module; None: the host applies and disposes the plugin by itself (its module
    # is the service of every key it provides, its listeners come from `on`). apply(ctx, cfg) registers through ctx
    # (lifecycle.Context: provide, on_dispose, spawn_process) and must provide every key in `provide`; dispose(ctx) runs
    # first when the plugin is disposed, and the host removes the plugin's registrations whether or not it raises.
    apply: str | None = None
    dispose: str | None = None
    # The JSON Schema of a row's `config` (config_schema.py's subset), checked here when the manifest is built; None: the row's
    # config is checked by the plugin's validator only, as before A2. The host applies no default from it (R5.8).
    config_schema: dict | None = None
    # The fixed capabilities of a service-class Provider (R1.8, A5): {key: boolean | integer | number | string}, kept as a
    # copy. None: the row declares none (a function-form Provider returns its capabilities from capabilities(cfg) instead).
    # The host checks the shape; the service's definition checks the key set when its consumer reads them.
    capabilities: dict | None = None
    events: Mapping[str, str] | None = field(default=None, compare=False, repr=False)  # set by the Host that owns the row

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f'{self.id}: unknown plugin kind {self.kind!r}')
        for hook in ('apply', 'dispose'):
            name = getattr(self, hook)
            if name is not None and not (isinstance(name, str) and name.isidentifier()):
                raise ValueError(f'{self.id}: {hook} names a function of the module, not {name!r}')
        if self.config_schema is not None:
            try:
                check_schema(self.config_schema)
            except ValueError as exc:
                raise ValueError(f'{self.id}: {exc}') from None
        if self.capabilities is not None:
            object.__setattr__(self, 'capabilities', _capabilities(self.id, self.capabilities))
        if self.events is not None:
            unknown = set(self.on) - set(self.events)
            if unknown:
                raise ValueError(f'{self.id}: unknown events {sorted(unknown)}')

    def check_config(self, config):
        """Refuse a row's `config` that breaks this plugin's config_schema, naming the row and the JSON pointer of the first
        violation: `plugin <id>: config<pointer>: <reason>`. Nothing is filled in or changed; no schema, no check."""
        if self.config_schema is None:
            return
        found = violation(config, self.config_schema)
        if found is not None:
            pointer, reason = found
            raise ValueError(f'plugin {self.id}: config{pointer}: {reason}')

    def document(self) -> dict:
        """This manifest as an oeh.plugin_manifest.v1 document (docs/plugin-protocol.md appendix A), as the snapshot emits it:
        `side` is python, `on` is written `events`, tuples are arrays, a query is [function, reply], `config_schema` and
        `capabilities` only when declared. The host's event table (the field `events`) is host state, not a declaration, and
        is left out."""
        document = {'schema': 'oeh.plugin_manifest.v1', 'id': self.id, 'side': 'python', 'kind': self.kind,
                    'module': self.module, 'package': self.package, 'inject': list(self.inject),
                    'provide': list(self.provide), 'enabled': self.enabled, 'validate': self.validate, 'phase': self.phase,
                    'queries': {kind: list(entry) for kind, entry in self.queries.items()}, 'modes': list(self.modes),
                    'client': self.client, 'events': dict(self.on), 'apply': self.apply, 'dispose': self.dispose}
        if self.config_schema is not None:
            document['config_schema'] = copy.deepcopy(self.config_schema)
        if self.capabilities is not None:
            document['capabilities'] = dict(self.capabilities)
        return document

    def imported(self, package: str):
        root = package if self.package is None else self.package
        return import_module(f'{root}.{self.module}' if root else self.module)

    def attr(self, name, package: str = ''):
        return getattr(self.imported(package), name)


def _capabilities(plugin_id, declared):
    """A copy of a manifest's `capabilities`, or ValueError naming the plugin: an object whose keys are lower case
    ([a-z][a-z0-9_]*) and whose values are booleans, integers, finite numbers or strings (the shared schema's rule)."""
    if not isinstance(declared, Mapping):
        raise ValueError(f'{plugin_id}: capabilities is an object {{key: scalar}}, not {type(declared).__name__}')
    for key, value in declared.items():
        if not (isinstance(key, str) and CAPABILITY_KEY.fullmatch(key)):
            raise ValueError(f'{plugin_id}: capability key {key!r} is not lower case [a-z][a-z0-9_]*')
        if type(value) not in (bool, int, float, str) or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f'{plugin_id}: capability {key} is a boolean, integer, number or string, not {value!r}')
    return dict(declared)


class Host:
    """One consumer package's host: its event table, its package root, and where its manifests come from.

    `plugins` is a callable so a registry can be swapped under test (and so the registry may import the host)."""

    def __init__(self, package: str, events: Mapping[str, str], plugins: Callable[[], Sequence[Manifest]], motion_api=(),
                 prepare: Callable | None = None):
        """`prepare(activation, cfg)`, when given, runs first in activate(): the binding registers what it keeps for the
        configuration outside any plugin (oeh_policy: the backend row discovered for it, the entry-point cache) through
        activation.hold, so that dispose removes it too."""
        unknown = {event: mode for event, mode in events.items() if mode not in MODES}
        if unknown:
            raise ValueError(f'events with no dispatch mode: {unknown}')
        self.package = package
        self.events = dict(events)
        self._plugins = plugins
        self.motion_api = tuple(motion_api)
        self._prepare = prepare
        self._live = []  # activations not yet disposed
        self._held = {}  # binding registry key -> the live activations holding it

    # --- manifests

    def plugins(self):
        rows = tuple(self._plugins())
        for row in rows:
            unknown = set(row.on) - set(self.events)
            if unknown:
                raise ValueError(f'{row.id}: unknown events {sorted(unknown)}')
        return rows

    def attr(self, plugin: Manifest, name):
        return plugin.attr(name, self.package)

    def module(self, plugin: Manifest):
        return plugin.imported(self.package)

    def _active(self, cfg):
        return [plugin for plugin in self.plugins() if self.attr(plugin, plugin.enabled)(cfg)]

    def _listeners(self, cfg, event, mode):
        if self.events[event] != mode:
            raise ValueError(f'{event} dispatches by {self.events[event]}, not {mode}')
        return [self.attr(plugin, plugin.on[event]) for plugin in self._active(cfg) if event in plugin.on]

    def active(self, cfg, plugin_id):
        return any(plugin.id == plugin_id for plugin in self._active(cfg))

    def manifest(self, plugin_id):
        for plugin in self.plugins():
            if plugin.id == plugin_id:
                return plugin
        raise KeyError(plugin_id)

    # --- services

    def provider(self, name):
        """The module that provides this service, active or not: for what must work or refuse by itself when the plugin is off."""
        for plugin in self.plugins():
            if name in plugin.provide:
                return self.module(plugin)
        raise KeyError(name)

    def providers(self, name, kind=None):
        """Every manifest that provides this service (of one kind, when given), active or not."""
        return [plugin for plugin in self.plugins() if name in plugin.provide and (kind is None or plugin.kind == kind)]

    def service(self, cfg, name):
        """The module of the active plugin that provides this service, or None."""
        for plugin in self._active(cfg):
            if name in plugin.provide:
                return self.module(plugin)
        return None

    # --- dispatch

    def emit(self, cfg, event, *args, **kwargs):
        for listener in self._listeners(cfg, event, EMIT):
            listener(*args, **kwargs)

    async def aemit(self, cfg, event, *args, **kwargs):
        for listener in self._listeners(cfg, event, EMIT):
            await listener(*args, **kwargs)

    def waterfall(self, cfg, event, value, *args, **kwargs):
        for listener in self._listeners(cfg, event, WATERFALL):
            value = listener(value, *args, **kwargs)
        return value

    def bail(self, cfg, event, *args, **kwargs):
        for listener in self._listeners(cfg, event, BAIL):
            answer = listener(*args, **kwargs)
            if answer is not None:
                return answer
        return None

    async def abail(self, cfg, event, *args, **kwargs):
        for listener in self._listeners(cfg, event, BAIL):
            answer = await listener(*args, **kwargs)
            if answer is not None:
                return answer
        return None

    def collect(self, cfg, event, *args, **kwargs):
        return [listener(*args, **kwargs) for listener in self._listeners(cfg, event, COLLECT)]

    # --- by manifest, active or not

    def query(self, kind):
        """(function, reply key) of a primitive query. By manifest, active or not: the function refuses when it is off."""
        for plugin in self.plugins():
            if kind in plugin.queries:
                name, reply = plugin.queries[kind]
                return self.attr(plugin, name), reply
        return None

    def motion(self, mode):
        """The module that owns a motion mode, or None for the review modes. By manifest, as query() is."""
        for plugin in self.plugins():
            if mode in plugin.modes:
                return self.module(plugin)
        return None

    def wrap_client(self, client, **kwargs):
        """The native side's model client, through every plugin's wrapper. By manifest: that side has no configuration, and a
        wrapper does nothing until the policy's reply negotiates it."""
        for plugin in self.plugins():
            if plugin.client is not None:
                client = self.attr(plugin, plugin.client)(client, **kwargs)
        return client

    # --- validation

    def validate(self, cfg, phase='review'):
        """Every row's own validator, active or not: a switch set to the wrong type must not pass by being off."""
        for plugin in self.plugins():
            if plugin.validate is not None and plugin.phase == phase:
                self.attr(plugin, plugin.validate)(cfg)

    def check(self, cfg):
        """What an active plugin injects must be provided by another active plugin, and no service has two active
        providers (R3.2: service() would otherwise answer with the first in registry order and drop the other silently).
        Runs after validate(); activate() runs it before anything is applied. A missing inject is reported first."""
        plugins = self._active(cfg)
        provided = {name for plugin in plugins for name in plugin.provide}
        for plugin in plugins:
            missing = set(plugin.inject) - provided
            if missing:
                raise ValueError(f'plugin {plugin.id} needs {sorted(missing)}, which no active plugin provides')
        owners = {}
        for plugin in plugins:
            for name in dict.fromkeys(plugin.provide):
                owners.setdefault(name, []).append(plugin.id)
        for name, ids in owners.items():
            if len(ids) > 1:
                raise ValueError(f'service {name} has {len(ids)} active providers {ids}; a service takes one active '
                                 f'provider (R3.2)')

    def snapshot(self, cfg):
        """The effective-configuration snapshot of `cfg` as given (snapshot.py, R5.10): every row and whether it is active,
        the manifests, each service's active and registered providers, the missing injects, each event's listeners. It runs
        no validator and refuses nothing check() would refuse: it lists it. A binding adds the rows' origins (oeh_policy:
        plugins.snapshot.explain, which validates first)."""
        return _snapshot(self, cfg)

    def names(self):
        """Every manifest id, each once."""
        seen = []
        for plugin in self.plugins():
            if plugin.id in seen:
                raise ValueError(f'plugin id {plugin.id} registered twice')
            seen.append(plugin.id)
        return tuple(seen)

    # --- lifecycle

    def activate(self, cfg):
        """Apply this configuration's active plugins and return the Activation that owns what they registered.

        Order: the binding's prepare, then every active plugin, each after the plugins providing what it injects (registry
        order otherwise). Refused before boot, with everything registered so far disposed, when an injected service has no
        active provider (check), the injects form a cycle, or a plugin's apply raises or leaves a declared service out
        (ApplyError, naming the plugin). Nothing here runs unless a caller asks: no configuration is activated implicitly."""
        activation = Activation(self, cfg)
        self._live.append(activation)
        try:
            if self._prepare is not None:
                self._prepare(activation, cfg)
            activation._rank = {plugin.id: rank for rank, plugin in enumerate(self.plugins())}
            self.check(cfg)
            order = dependency_order(self._active(cfg))
            for plugin in order:
                try:
                    activation._apply(plugin)
                except Exception as exc:
                    raise ApplyError(f'plugin {plugin.id}: apply failed: {exc!r}', [(plugin.id, 'apply', exc)]) from exc
        except BaseException as exc:
            applied = list(reversed(activation.order))
            errors = activation._rollback()
            if isinstance(exc, ApplyError):
                message = f'{exc}; disposed {applied}' + (f'; their dispose failed: {_summary(errors)}' if errors else '')
                raise ApplyError(message, exc.errors + errors) from exc.__cause__
            if errors:
                raise ApplyError(f'activation refused: {exc!r}; its rollback failed: {_summary(errors)}', errors) from exc
            raise
        return activation

    def activations(self):
        """The activations of this host not yet disposed."""
        return tuple(self._live)
