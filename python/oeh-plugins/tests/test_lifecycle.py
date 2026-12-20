"""The lifecycle (docs/plugin-protocol.md §4, §12 A1; gate G7): activate applies, dispose undoes every registration in reverse.

Real compositions (the built-in rows of oeh_policy and a WallX class row) are in python/oeh-policy/tests/test_plugin_dispose.py;
these use stub modules to pin the host's own rules."""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from oeh_plugins import ApplyError, DisposeError, EMIT, COLLECT, WATERFALL, Host, Manifest

EVENTS = {'test/emit': EMIT, 'test/pipe': WATERFALL, 'test/all': COLLECT}


@pytest.fixture
def modules(monkeypatch):
    """module name -> namespace; Manifest.imported resolves through it."""
    table = {}
    monkeypatch.setattr(Manifest, 'imported', lambda self, package: table[self.module])
    return table


def on(cfg):
    return True


def host_of(rows, prepare=None):
    return Host('pkg', EVENTS, lambda: tuple(rows), prepare=prepare)


def everything_gone(activation, host):
    gone = activation.registrations()
    return gone == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []} and host.activations() == ()


def test_dispose_runs_disposers_in_reverse_order(modules):
    log = []

    def apply_of(name):
        def apply(ctx, cfg):
            ctx.on_dispose(lambda: log.append(f'{name}.1'))
            ctx.on_dispose(lambda: log.append(f'{name}.2'))
        return apply

    modules['a'] = SimpleNamespace(enabled=on, apply=apply_of('a'), dispose=lambda ctx: log.append('a.hook'))
    modules['b'] = SimpleNamespace(enabled=on, apply=apply_of('b'))
    host = host_of([Manifest('a', 'a', apply='apply', dispose='dispose'), Manifest('b', 'b', apply='apply')])
    activation = host.activate({})
    assert activation.order == ('a', 'b')
    activation.dispose()
    # plugins last applied first; within a plugin its manifest hook first, then its own disposers last registered first
    assert log == ['b.2', 'b.1', 'a.hook', 'a.2', 'a.1']


def test_a_plugin_without_hooks_is_applied_and_disposed_by_the_host(modules):
    seen = []
    modules['a'] = SimpleNamespace(enabled=on, note=lambda *args: seen.append(args), add=lambda value: value + 1)
    host = host_of([Manifest('a', 'a', provide=('a.service',), on={'test/emit': 'note', 'test/pipe': 'add'})])
    activation = host.activate({})
    assert activation.service('a.service') is modules['a']  # what Host.service returns for it
    assert activation.registrations()['listeners'] == {'test/emit': ['a'], 'test/pipe': ['a']}
    activation.emit('test/emit', 1)
    assert seen == [(1,)] and activation.waterfall('test/pipe', 0) == 1
    activation.dispose()
    assert everything_gone(activation, host)


def test_after_dispose_every_registration_is_gone(modules):
    """Services, listeners, binding-held entries and subprocesses; service and dispatch then raise RuntimeError."""
    registry = {}

    def prepare(activation, cfg):
        registry['row.x'] = 'discovered'
        activation.hold('discovered:row.x', lambda: registry.pop('row.x'))

    processes = []

    def apply(ctx, cfg):
        ctx.provide('a.service', object())
        processes.append(ctx.spawn_process([sys.executable, '-c', 'import time; time.sleep(60)']))

    modules['a'] = SimpleNamespace(enabled=on, apply=apply, note=lambda: None)
    host = host_of([Manifest('a', 'a', provide=('a.service',), apply='apply', on={'test/emit': 'note'})], prepare=prepare)
    activation = host.activate({})
    held = activation.registrations()
    assert held['services'] == {'a.service': ['a']} and held['listeners'] == {'test/emit': ['a']}
    assert held['held'] == ['discovered:row.x'] and registry == {'row.x': 'discovered'} and processes[0].poll() is None
    activation.dispose()
    assert everything_gone(activation, host) and registry == {} and host._held == {}
    assert processes[0].poll() is not None
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('a.service')
    with pytest.raises(RuntimeError, match='disposed'):
        activation.emit('test/emit')


def test_dispose_is_idempotent(modules):
    log = []
    modules['a'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.on_dispose(lambda: log.append('a')))
    activation = host_of([Manifest('a', 'a', apply='apply')]).activate({})
    activation.dispose()
    activation.dispose()
    activation.dispose('a')
    assert log == ['a']


def test_a_disposer_registered_after_dispose_runs_at_once(modules):
    # Rust: kill_boundary_loses_no_disposer
    contexts = []
    modules['a'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: contexts.append(ctx))
    activation = host_of([Manifest('a', 'a', apply='apply')]).activate({})
    activation.dispose()
    log = []
    contexts[0].on_dispose(lambda: log.append('late'))
    activation.on_dispose(lambda: log.append('late binding'))
    assert log == ['late', 'late binding']
    with pytest.raises(DisposeError, match='plugin a: disposer'):
        contexts[0].on_dispose(lambda: 1 / 0)


def test_a_failing_disposer_does_not_stop_the_others(modules):
    log = []

    def apply(ctx, cfg):
        ctx.on_dispose(lambda: log.append('first'))
        ctx.on_dispose(lambda: 1 / 0)
        ctx.on_dispose(lambda: log.append('third'))

    modules['a'] = SimpleNamespace(enabled=on, apply=apply)
    modules['b'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.on_dispose(lambda: log.append('b')))
    activation = host_of([Manifest('a', 'a', apply='apply'), Manifest('b', 'b', apply='apply')]).activate({})
    with pytest.raises(DisposeError, match='plugin a: disposer') as raised:
        activation.dispose()
    assert log == ['b', 'third', 'first']
    assert [(plugin, type(exc)) for plugin, _, exc in raised.value.errors] == [('a', ZeroDivisionError)]
    assert activation.disposed and activation.registrations()['effects'] == {}


def test_a_raising_dispose_hook_still_loses_every_registration_and_is_reported(modules):
    def dispose(ctx):
        raise RuntimeError('socket already closed')

    modules['a'] = SimpleNamespace(enabled=on, dispose=dispose, note=lambda: None)
    host = host_of([Manifest('a', 'a', provide=('a.service',), dispose='dispose', on={'test/emit': 'note'})])
    activation = host.activate({})
    with pytest.raises(DisposeError, match=r"plugin a: dispose hook: RuntimeError\('socket already closed'\)") as raised:
        activation.dispose()
    assert raised.value.errors[0][:2] == ('a', 'dispose hook')
    assert everything_gone(activation, host)


def test_a_subprocess_disposer_kills_after_its_timeout(modules):
    stubborn = ('import signal, sys, time\n'
                'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
                'print("ready", flush=True)\n'
                'time.sleep(60)\n')
    processes = []

    def apply(ctx, cfg):
        processes.append(ctx.spawn_process([sys.executable, '-c', stubborn], stop_seconds=0.5, stdout=subprocess.PIPE, text=True))

    modules['a'] = SimpleNamespace(enabled=on, apply=apply)
    activation = host_of([Manifest('a', 'a', apply='apply')]).activate({})
    assert processes[0].stdout.readline().strip() == 'ready'  # SIGTERM is ignored from here on
    activation.dispose()
    assert processes[0].returncode == -9  # killed once terminate went unanswered for 0.5 s
    assert processes[0].stdout.closed


def test_a_failed_apply_rolls_back_itself_and_every_earlier_plugin(modules):
    log = []
    registry = {}

    def prepare(activation, cfg):
        registry['entry'] = 1
        activation.hold('entry', lambda: registry.pop('entry'))

    def broken(ctx, cfg):
        ctx.on_dispose(lambda: log.append('c.partial'))
        raise OSError('port in use')

    modules['a'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.on_dispose(lambda: log.append('a')),
                                   dispose=lambda ctx: log.append('a.hook'))
    modules['b'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.on_dispose(lambda: log.append('b')))
    modules['c'] = SimpleNamespace(enabled=on, apply=broken, dispose=lambda ctx: log.append('c.hook'))
    modules['d'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: log.append('d applied'))
    host = host_of([Manifest('a', 'a', apply='apply', dispose='dispose'), Manifest('b', 'b', apply='apply'),
                    Manifest('c', 'c', apply='apply', dispose='dispose'), Manifest('d', 'd', apply='apply')], prepare=prepare)
    with pytest.raises(ApplyError, match=r"plugin c: apply failed: OSError\('port in use'\); disposed \['c', 'b', 'a'\]") as raised:
        host.activate({})
    assert isinstance(raised.value.__cause__, OSError)
    # what c registered before failing is undone, its dispose hook (the counterpart of a completed apply) is not run
    assert log == ['c.partial', 'b', 'a.hook', 'a']
    assert registry == {} and host.activations() == () and host._held == {}


def test_an_apply_must_provide_what_the_manifest_declares_and_nothing_else(modules):
    modules['a'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: None)
    with pytest.raises(ApplyError, match=r"plugin a declares it provides \['a.service'\], which its apply did not provide"):
        host_of([Manifest('a', 'a', provide=('a.service',), apply='apply')]).activate({})
    modules['b'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.provide('other', 1))
    with pytest.raises(ApplyError, match="provides 'other', which its manifest does not declare"):
        host_of([Manifest('b', 'b', apply='apply')]).activate({})


def test_plugins_apply_in_dependency_order_and_dispose_in_reverse(modules):
    log = []

    def plugin(name, provides=None):
        def apply(ctx, cfg):
            log.append(f'+{name}')
            if provides:
                ctx.provide(provides, name)
            ctx.on_dispose(lambda: log.append(f'-{name}'))
        return SimpleNamespace(enabled=on, apply=apply)

    modules.update(user=plugin('user'), middle=plugin('middle', 'middle.service'), base=plugin('base', 'base.service'))
    # registry order is the reverse of the dependency order
    host = host_of([Manifest('user', 'user', inject=('middle.service',), apply='apply'),
                    Manifest('middle', 'middle', inject=('base.service',), provide=('middle.service',), apply='apply'),
                    Manifest('base', 'base', provide=('base.service',), apply='apply')])
    activation = host.activate({})
    assert activation.order == ('base', 'middle', 'user') and log == ['+base', '+middle', '+user']
    activation.dispose()
    assert log[3:] == ['-user', '-middle', '-base']


def test_disposing_one_plugin_takes_its_dependents_and_keeps_the_rest(modules):
    log = []

    def plugin(name, provides=None):
        def apply(ctx, cfg):
            if provides:
                ctx.provide(provides, name)
            ctx.on_dispose(lambda: log.append(name))
        return SimpleNamespace(enabled=on, apply=apply, note=lambda: name)

    modules.update(base=plugin('base', 'base.service'), user=plugin('user'), other=plugin('other', 'other.service'))
    host = host_of([Manifest('base', 'base', provide=('base.service',), apply='apply', on={'test/all': 'note'}),
                    Manifest('user', 'user', inject=('base.service',), apply='apply', on={'test/all': 'note'}),
                    Manifest('other', 'other', provide=('other.service',), apply='apply', on={'test/all': 'note'})])
    activation = host.activate({})
    activation.dispose('base')
    assert log == ['user', 'base']
    held = activation.registrations()
    assert held['plugins'] == ['other'] and held['services'] == {'other.service': ['other']}
    assert held['listeners'] == {'test/all': ['other']} and activation.collect('test/all') == ['other']
    assert activation.service('other.service') == 'other'
    with pytest.raises(RuntimeError, match='its provider base was disposed'):
        activation.service('base.service')
    with pytest.raises(KeyError, match='not applied'):
        activation.dispose('nobody')
    activation.dispose()
    assert log == ['user', 'base', 'other'] and everything_gone(activation, host)


def test_a_missing_service_or_an_inject_cycle_is_refused_before_any_apply(modules):
    log = []
    held = []

    def prepare(activation, cfg):
        held.append(1)
        activation.hold('entry', held.clear)

    modules['a'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: log.append('a'))
    host = host_of([Manifest('a', 'a', inject=('nobody.service',), apply='apply')], prepare=prepare)
    with pytest.raises(ValueError, match=r"plugin a needs \['nobody.service'\]"):
        host.activate({})
    assert log == [] and held == [] and host.activations() == ()

    modules['x'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.provide('x.service', 1))
    modules['y'] = SimpleNamespace(enabled=on, apply=lambda ctx, cfg: ctx.provide('y.service', 1))
    host = host_of([Manifest('x', 'x', inject=('y.service',), provide=('x.service',), apply='apply'),
                    Manifest('y', 'y', inject=('x.service',), provide=('y.service',), apply='apply')])
    with pytest.raises(ValueError, match=r"plugins \['x', 'y'\] inject each other's services"):
        host.activate({})
    assert host.activations() == ()


def test_an_inactive_plugin_is_not_applied(modules):
    modules['a'] = SimpleNamespace(enabled=lambda cfg: cfg.get('a', False), apply=lambda ctx, cfg: ctx.on_dispose(lambda: None))
    host = host_of([Manifest('a', 'a', apply='apply')])
    assert host.activate({}).order == ()
    assert host.activate({'a': True}).order == ('a',)


def test_activation_dispatch_matches_host_dispatch(modules):
    """Listeners run in registry order (R6.3) with the event's own mode, as the stateless Host dispatches them."""
    modules['a'] = SimpleNamespace(enabled=on, add=lambda value: value * 10, answer=lambda: 'a')
    modules['b'] = SimpleNamespace(enabled=on, add=lambda value: value + 1, answer=lambda: 'b',
                                   apply=lambda ctx, cfg: ctx.provide('b.service', 1))
    rows = [Manifest('a', 'a', inject=('b.service',), on={'test/pipe': 'add', 'test/all': 'answer'}),
            Manifest('b', 'b', provide=('b.service',), apply='apply', on={'test/pipe': 'add', 'test/all': 'answer'})]
    host = host_of(rows)
    activation = host.activate({})
    assert activation.order == ('b', 'a')  # applied by dependency
    assert activation.waterfall('test/pipe', 1) == host.waterfall({}, 'test/pipe', 1) == 11  # dispatched by registry order
    assert activation.collect('test/all') == host.collect({}, 'test/all') == ['a', 'b']
    with pytest.raises(ValueError, match='dispatches by'):
        activation.emit('test/pipe')
    with pytest.raises(ValueError, match='unknown event'):
        activation.emit('no/such')


def test_two_activations_share_a_held_entry_until_the_last_is_disposed(modules):
    registry = {}

    def prepare(activation, cfg):
        registry['row'] = 'found'
        activation.hold('discovered:row', lambda: registry.pop('row'))

    modules['a'] = SimpleNamespace(enabled=on)
    host = host_of([Manifest('a', 'a')], prepare=prepare)
    first, second = host.activate({}), host.activate({})
    assert host.activations() == (first, second)
    first.dispose()
    assert registry == {'row': 'found'}  # the second still holds it
    second.dispose()
    assert registry == {} and host._held == {} and host.activations() == ()


def test_a_hook_names_a_function_of_the_module():
    with pytest.raises(ValueError, match='dispose names a function of the module'):
        Manifest('a', 'a', dispose='close socket')
    with pytest.raises(ValueError, match='apply names a function of the module'):
        Manifest('a', 'a', apply='pkg.apply')
    assert Manifest('a', 'a') == Manifest('a', 'a', apply=None, dispose=None)  # no hook: the manifest it always was


def test_the_stateless_calls_keep_no_state(modules):
    """Without activate, the host is what it was: no live activation, nothing held."""
    modules['a'] = SimpleNamespace(enabled=on, note=lambda: None)
    host = host_of([Manifest('a', 'a', provide=('a.service',), on={'test/emit': 'note'})])
    assert host.service({}, 'a.service') is modules['a']
    host.emit({}, 'test/emit')
    host.check({})
    assert host.activations() == () and host._held == {}
