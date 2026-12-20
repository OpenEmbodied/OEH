"""The plugin lifecycle: what Host.activate(cfg) applied, and its dispose (docs/plugin-protocol.md §4, §12 A1).

Every registration a plugin makes while it is mounted is an effect it owns: the services it provides, the listeners its
manifest declares, the disposers and subprocesses its `apply` hands to its context, and the registry entries the binding
holds for the configuration (a discovered backend row, the entry-point cache). `Activation.dispose()` undoes them in
reverse: plugins in reverse dependency order, each plugin's effects in reverse registration order. As the Kernel's FiberTree
does (crates/oeh-kernel/src/plugin.rs), and unlike Cordis, teardown is synchronous and bounded: no disposer waits on a
dependent, a subprocess gets terminate, a bounded wait, then kill.

Nothing activates a configuration by itself: the stateless Host calls (service, emit, validate, check) stay what they were,
and an activation exists only where a caller asks Host.activate for one.
"""
from __future__ import annotations

import subprocess
from typing import Callable

STOP_SECONDS = 5.0  # a spawned process's grace between terminate and kill, unless the plugin names its own


class LifecycleError(RuntimeError):
    """One or more plugins failed to apply or to dispose. `errors` lists (plugin id or None for the binding, step, exception)
    in the order they happened."""

    def __init__(self, message, errors=()):
        super().__init__(message)
        self.errors = list(errors)


class DisposeError(LifecycleError):
    """Raised once every disposer has run, when some of them raised: none of them stops the others."""


class ApplyError(LifecycleError):
    """A plugin's apply failed, or did not provide what its manifest declares: that plugin and every plugin applied before it
    were disposed first. The original exception is the cause."""


def _summary(errors):
    return '; '.join(f'{"binding" if plugin is None else "plugin " + plugin}: {step}: {exc!r}' for plugin, step, exc in errors)


def _stop(process, timeout):
    """terminate -> wait at most `timeout` -> kill -> wait at most `timeout` again (R4.3: teardown never waits unbounded)."""
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout)
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


class Context:
    """What one plugin's `apply(ctx, cfg)` and dispose hook receive: the plugin's own registration surface."""

    def __init__(self, activation, plugin):
        self.activation = activation
        self.plugin = plugin
        self.cfg = activation.cfg
        self.provided = {}  # service key -> value this plugin registered
        self._effects = []  # (step, undo), in registration order
        self.disposed = False

    def provide(self, key, value):
        """Register `value` as this plugin's provider of `key`; the manifest must declare `key` in `provide` (R3.1)."""
        if key not in self.plugin.provide:
            raise ValueError(f'plugin {self.plugin.id} provides {key!r}, which its manifest does not declare in provide')
        if key in self.provided:
            raise ValueError(f'plugin {self.plugin.id} provides {key!r} twice')
        self.provided[key] = value
        self.activation._services.setdefault(key, {})[self.plugin.id] = value
        self._effect(f'service {key}', lambda: self._unprovide(key))

    def on_dispose(self, fn: Callable[[], object]):
        """Run `fn` when this plugin is disposed. Registered after that, it runs at once (nothing is lost at the boundary)."""
        self._effect('disposer', fn)

    def spawn_process(self, args, *, stop_seconds=STOP_SECONDS, **popen):
        """Start a subprocess this plugin owns; disposing stops it (terminate, wait `stop_seconds`, kill)."""
        process = subprocess.Popen(args, **popen)
        self._effect(f'process {process.pid}', lambda: _stop(process, stop_seconds))
        return process

    # --- the host's side

    def _listen(self, event, handler):
        self.activation._listeners.setdefault(event, {})[self.plugin.id] = handler
        self._effect(f'listener {event}', lambda: self._unlisten(event))

    def _unprovide(self, key):
        self.provided.pop(key, None)
        owners = self.activation._services.get(key, {})
        owners.pop(self.plugin.id, None)
        if not owners:
            self.activation._services.pop(key, None)

    def _unlisten(self, event):
        listeners = self.activation._listeners.get(event, {})
        listeners.pop(self.plugin.id, None)
        if not listeners:
            self.activation._listeners.pop(event, None)

    def _effect(self, step, undo):
        if self.disposed:
            _run_now(self.plugin.id, step, undo)
            return
        self._effects.append((step, undo))

    def _undo(self):
        """Every effect, last first; a failing one is recorded and the rest still run."""
        self.disposed = True
        errors = []
        while self._effects:
            step, undo = self._effects.pop()
            try:
                undo()
            except Exception as exc:  # noqa: BLE001 - recorded and raised once every disposer has run
                errors.append((self.plugin.id, step, exc))
        return errors


def _run_now(plugin, step, undo):
    try:
        undo()
    except Exception as exc:
        raise DisposeError(f'dispose: {_summary([(plugin, step, exc)])}', [(plugin, step, exc)]) from exc


class Activation:
    """One configuration's applied plugins and every registration they own. Built by Host.activate; see the module docstring.

    `cfg` is a validated configuration (validate_config's output, or a frozen file): each plugin's `enabled(cfg)` reads the
    flat keys composition lowered, as the stateless Host calls do."""

    def __init__(self, host, cfg):
        self.host = host
        self.cfg = cfg
        self._rank = {}  # plugin id -> registry position: listeners run in registry order (R6.3), as Host dispatch does
        self._contexts = {}  # plugin id -> Context, in apply order
        self._services = {}  # service key -> {plugin id: value}
        self._listeners = {}  # event -> {plugin id: handler}
        self._held = []  # (key, release) the binding holds for this configuration, in registration order
        self.disposed = False

    # --- what is registered

    @property
    def order(self):
        """The applied plugins' ids in apply (dependency) order, disposed ones included."""
        return tuple(self._contexts)

    def registrations(self):
        """Everything this activation holds now: live plugins, services, listeners, effects, binding-held keys."""
        live = [plugin for plugin, ctx in self._contexts.items() if not ctx.disposed]
        return {'plugins': live,
                'services': {key: self._by_rank(owners) for key, owners in sorted(self._services.items())},
                'listeners': {event: self._by_rank(handlers) for event, handlers in sorted(self._listeners.items())},
                'effects': {plugin: len(ctx._effects) for plugin, ctx in self._contexts.items() if ctx._effects},
                'held': [key for key, _ in self._held]}

    def service(self, key):
        """The value the active provider of `key` registered (its module, for a plugin without `apply`), or None when no
        applied plugin provides it. A disposed provider's key, or any key of a disposed activation, raises RuntimeError."""
        if self.disposed:
            raise RuntimeError(f'service {key}: this plugin activation was disposed')
        owners = self._services.get(key)
        if owners:
            return owners[self._by_rank(owners)[0]]
        gone = [plugin for plugin, ctx in self._contexts.items() if ctx.disposed and key in ctx.plugin.provide]
        if gone:
            raise RuntimeError(f'service {key}: its provider {gone[0]} was disposed')
        return None

    # --- dispatch: the listeners this activation registered, in registry order

    def _dispatch(self, event, mode):
        if self.disposed:
            raise RuntimeError(f'{event}: this plugin activation was disposed')
        if event not in self.host.events:
            raise ValueError(f'unknown event {event}')
        if self.host.events[event] != mode:
            raise ValueError(f'{event} dispatches by {self.host.events[event]}, not {mode}')
        handlers = self._listeners.get(event, {})
        return [handlers[plugin] for plugin in self._by_rank(handlers)]

    def emit(self, event, *args, **kwargs):
        for listener in self._dispatch(event, 'emit'):
            listener(*args, **kwargs)

    async def aemit(self, event, *args, **kwargs):
        for listener in self._dispatch(event, 'emit'):
            await listener(*args, **kwargs)

    def waterfall(self, event, value, *args, **kwargs):
        for listener in self._dispatch(event, 'waterfall'):
            value = listener(value, *args, **kwargs)
        return value

    def bail(self, event, *args, **kwargs):
        for listener in self._dispatch(event, 'bail'):
            answer = listener(*args, **kwargs)
            if answer is not None:
                return answer
        return None

    async def abail(self, event, *args, **kwargs):
        for listener in self._dispatch(event, 'bail'):
            answer = await listener(*args, **kwargs)
            if answer is not None:
                return answer
        return None

    def collect(self, event, *args, **kwargs):
        return [listener(*args, **kwargs) for listener in self._dispatch(event, 'collect')]

    # --- the binding's registry entries

    def hold(self, key, release: Callable[[], object]):
        """The binding holds a registry entry for this configuration (a discovered row, a cache): `release` runs when the
        last live activation holding `key` is disposed, so two activations of one host never pull an entry from each other."""
        if self.disposed:
            raise RuntimeError(f'hold {key}: this plugin activation was disposed')
        holders = self.host._held.setdefault(key, [])
        holders.append(self)
        self._held.append((key, release))

    def on_dispose(self, fn: Callable[[], object]):
        """The binding's own disposer, run after every plugin's; at once when the activation is already disposed."""
        if self.disposed:
            _run_now(None, 'disposer', fn)
            return
        self._held.append((None, fn))

    def _release(self):
        errors = []
        while self._held:
            key, release = self._held.pop()
            try:
                if key is None:
                    release()
                    continue
                holders = self.host._held.get(key, [])
                if self in holders:
                    holders.remove(self)
                if not holders:
                    self.host._held.pop(key, None)
                    release()
            except Exception as exc:  # noqa: BLE001
                errors.append((None, f'release {key}' if key else 'disposer', exc))
        return errors

    # --- apply and dispose

    def _apply(self, plugin):
        ctx = Context(self, plugin)
        self._contexts[plugin.id] = ctx
        for event, name in plugin.on.items():
            ctx._listen(event, self.host.attr(plugin, name))
        if plugin.apply is not None:
            self.host.attr(plugin, plugin.apply)(ctx, self.cfg)
            missing = [key for key in plugin.provide if key not in ctx.provided]
            if missing:
                raise ValueError(f'plugin {plugin.id} declares it provides {missing}, which its apply did not provide')
        else:
            # No apply: the plugin works as it does without an activation, its module is the service (Host.service).
            module = self.host.module(plugin)
            for key in plugin.provide:
                ctx.provide(key, module)
        if plugin.dispose is not None:
            hook = self.host.attr(plugin, plugin.dispose)
            ctx._effect('dispose hook', lambda: hook(ctx))  # registered last: the plugin's teardown runs first

    def _dependents(self, plugin_id):
        """`plugin_id` and every live plugin that injects, directly or not, a service it provides; last applied first."""
        group = {plugin_id}
        changed = True
        while changed:
            changed = False
            provided = {key for plugin in group for key in self._contexts[plugin].plugin.provide}
            for plugin, ctx in self._contexts.items():
                if plugin not in group and not ctx.disposed and provided & set(ctx.plugin.inject):
                    group.add(plugin)
                    changed = True
        return [plugin for plugin in reversed(self._contexts) if plugin in group]

    def dispose(self, plugin_id=None):
        """Undo registrations, last first. Without an id: every plugin in reverse apply order, then the binding's entries;
        the activation is then gone (dispatch and service raise). With an id: that plugin and the live plugins that depend on
        it, dependents first; the rest stay applied. Every disposer runs even when one raises; the failures are raised
        together afterwards as DisposeError. Idempotent: disposing what is already disposed does nothing."""
        if self.disposed:
            return
        if plugin_id is not None:
            if plugin_id not in self._contexts:
                raise KeyError(f'plugin {plugin_id} is not applied in this activation')
            targets = [plugin for plugin in self._dependents(plugin_id) if not self._contexts[plugin].disposed]
            errors = [error for plugin in targets for error in self._contexts[plugin]._undo()]
        else:
            errors = [error for plugin in reversed(self._contexts) for error in self._contexts[plugin]._undo()]
            errors += self._release()
            self.disposed = True
            if self in self.host._live:
                self.host._live.remove(self)
        if errors:
            raise DisposeError(f'dispose: {_summary(errors)}', errors)

    def _rollback(self):
        """A failed activation: undo whatever was registered so far, without raising (the caller raises)."""
        errors = [error for plugin in reversed(self._contexts) for error in self._contexts[plugin]._undo()]
        errors += self._release()
        self.disposed = True
        if self in self.host._live:
            self.host._live.remove(self)
        return errors

    def _by_rank(self, owners):
        return sorted(owners, key=lambda plugin: self._rank.get(plugin, len(self._rank)))


def dependency_order(plugins):
    """Active manifests ordered so that each comes after every active plugin that provides a service it injects; registry
    order otherwise (a stable topological sort). A cycle has no order to apply in and is refused before boot."""
    plugins = list(plugins)
    providers = {}
    for plugin in plugins:
        for key in plugin.provide:
            providers.setdefault(key, set()).add(plugin.id)
    needs = {plugin.id: {other for key in plugin.inject for other in providers.get(key, ()) if other != plugin.id}
             for plugin in plugins}
    ordered, placed = [], set()
    while len(ordered) < len(plugins):
        ready = [plugin for plugin in plugins if plugin.id not in placed and needs[plugin.id] <= placed]
        if not ready:
            cycle = sorted(plugin.id for plugin in plugins if plugin.id not in placed)
            raise ValueError(f'plugins {cycle} inject each other\'s services: there is no order to apply them in')
        ordered.append(ready[0])
        placed.add(ready[0].id)
    return ordered
