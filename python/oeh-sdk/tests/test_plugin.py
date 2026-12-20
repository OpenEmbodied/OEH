"""A cross-process plugin, end to end: register, be proposed to, execute, disappear.

The last part is the one worth the kernel boot. A plugin's capabilities are on the
robot's capability surface only for as long as its connection lives, and nothing in the
SDK arranges that — the kernel disposes the fiber when the socket drops, and disposing
a fiber unwinds everything it registered. Closing a socket and watching `wave` leave
`robot/capabilities` is the test for that whole chain.
"""

import asyncio
import json
import logging

import pytest

from oeh_sdk import Brain, Client, Plugin, RpcError, StreamDecl, protocol as P

#: `rpc-server.heartbeat_ms` is two knobs in one: the default period for a plugin
#: that registers with `0`, *and* the watchdog's scan period (`heartbeat_ms / 2`,
#: clamped to [10 ms, 5 s]) — see `heartbeat_scan_period` in `oeh-rpc`. The profile
#: leaves it at 1000, so a fiber whose deadline passed is only noticed up to 500 ms
#: later, and a short "did it survive?" test would pass whether or not heartbeats
#: work at all. Turning the dial down is exactly what that config is for.
FAST_WATCHDOG = [
    {
        "id": "rpc-server",
        "config": {"uds": "./run/oeh.sock", "ws": None, "heartbeat_ms": 60},
    }
]


async def test_plugin_registers_executes_and_disconnect_shrinks_capabilities(kernel, client):
    p = Plugin(
        name="py-arm",
        provide=["adapter.arm"],
        streams=[StreamDecl("arm_state", "oeh.ArmState", 50.0)],
        heartbeat_ms=200,
    )
    calls = []

    @p.capability(
        "wave",
        "motion",
        "low",
        {"type": "object", "properties": {"times": {"type": "number"}}},
        lease_ttl_s=1.0,
    )
    async def wave(params, ctx):
        calls.append(params)
        ctx.heartbeat()
        return {"waved": params["times"]}

    r = await p.register(client)
    assert r.state == "active"
    # The channel and the schema id come *from the kernel*: the channel carries this
    # run's tag, and the schema id got the milestone-1 encoding suffix appended. A
    # client that computed either itself would publish into a channel nobody reads.
    assert p.channels["arm_state"].schema_id == "oeh.ArmState@json"
    assert "arm_state" in p.channels["arm_state"].channel

    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert any(c["name"] == "wave" for c in caps["capabilities"])

    # A brain on a *second* connection proposes `wave`: the proposal crosses the
    # kernel from one client to another, through the whole rule chain.
    brain_client = await Client.connect_uds(kernel, default_timeout=5.0)
    got: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = {"default": "ignore", "rules": {"obs/person": "wake"}}

        async def on_turn(self, turn):
            if not got.done():
                got.set_result(await turn.propose("wave", {"times": 3}))
            await turn.done()

    b = B()
    await b.attach(brain_client)
    await brain_client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    out = await asyncio.wait_for(got, 5)
    assert out["outcome"] == "executed", out
    assert out["result"] == {"waved": 3}
    # The body saw the post-rule-chain params, not the brain's original dict.
    assert calls == [{"times": 3}]

    await client.close()

    async def gone():
        while True:
            caps = await brain_client.call(P.ROBOT_CAPABILITIES)
            if not any(c["name"] == "wave" for c in caps["capabilities"]):
                return
            await asyncio.sleep(0.05)

    await asyncio.wait_for(gone(), 5)
    await brain_client.close()


async def test_an_unregister_takes_the_capability_off_the_surface_before_it_returns(client):
    """`plugin/unregister` waits for the kernel to finish disposing. That is the
    difference an adapter needs in order to know when it is safe to power down: not
    "the command went out" but "my capabilities are off the surface"."""
    p = Plugin(name="py-gripper", heartbeat_ms=500)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        return {}

    await p.register(client)
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert any(c["name"] == "wave" for c in caps["capabilities"])

    await p.unregister()
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert not any(c["name"] == "wave" for c in caps["capabilities"])
    # A dispose we asked for is not a dispose done to us.
    assert not p.disposed.is_set()


async def test_a_capability_body_that_raises_comes_back_as_a_failed_outcome(kernel, client):
    """An exception in the body is a *result*, not a broken connection: the brain gets
    `Outcome::Failed` with `repr(e)` in it, and the plugin stays registered."""
    p = Plugin(name="py-brittle", heartbeat_ms=500)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        raise KeyError("times")

    await p.register(client)

    brain_client = await Client.connect_uds(kernel, default_timeout=5.0)
    got: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = {"default": "ignore", "rules": {"obs/person": "wake"}}

        async def on_turn(self, turn):
            if not got.done():
                got.set_result(await turn.propose("wave", {"times": 1}))
            await turn.done()

    await B().attach(brain_client)
    await brain_client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    out = await asyncio.wait_for(got, 5)
    assert out["outcome"] == "failed", out
    assert "KeyError" in out["error"]

    # Still a fiber, still heartbeating.
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert any(c["name"] == "wave" for c in caps["capabilities"])
    await brain_client.close()


async def test_a_declared_stream_shows_up_in_stream_list(client):
    p = Plugin(name="py-cam", streams=[StreamDecl("arm_state", "oeh.ArmState", 50.0)])
    await p.register(client)
    streams = P.StreamListResult.from_dict(await client.call(P.STREAM_LIST)).streams
    mine = [s for s in streams if s.stream_id == "arm_state"]
    assert mine and mine[0].schema == "oeh.ArmState" and mine[0].nominal_hz == 50.0
    # `stream/subscribe` must hand back the same channel/schema_id `plugin/register`
    # did — one stream, one name, whichever door you came in by.
    sub = P.StreamChannel.from_dict(await client.call(P.STREAM_SUBSCRIBE, {"stream_id": "arm_state"}))
    assert sub.schema_id == p.channels["arm_state"].schema_id
    assert sub.channel == p.channels["arm_state"].channel
    await p.unregister()


async def test_a_second_plugin_on_one_connection_is_refused_by_the_sdk(client):
    """`capability/execute` is one handler per connection (`on_request` replaces), so a
    second `Plugin` here would answer "no body for X" to the first one's capabilities
    and the first would simply stop working. The SDK refuses instead of letting that
    happen quietly. The kernel's own per-connection duplicate-*name* refusal is a
    different rule, checked below on the raw call."""
    p = Plugin(name="py-first", heartbeat_ms=500)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        return {}

    await p.register(client)

    with pytest.raises(RuntimeError, match="py-first"):
        await Plugin(name="py-second", heartbeat_ms=500).register(client)
    # The first plugin is untouched: same fiber, still on the surface.
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert any(c["name"] == "wave" for c in caps["capabilities"])

    # And the kernel's rule, exercised directly rather than through the SDK guard:
    # the same manifest name twice on one connection is REFUSED.
    with pytest.raises(RpcError) as e:
        await client.call(
            P.PLUGIN_REGISTER,
            {"manifest": {"name": "py-first"}, "heartbeat_ms": 500},
        )
    assert e.value.code == P.code.REFUSED
    await p.unregister()
    # Unregistering releases the connection for another plugin.
    await Plugin(name="py-second", heartbeat_ms=500).register(client)


@pytest.mark.kernel_patch(FAST_WATCHDOG)
async def test_an_idle_plugin_survives_longer_than_three_heartbeat_periods(client):
    """The regression test for heartbeats being sent as notifications.

    `plugin/heartbeat` must be a *request*: the kernel routes only
    `capability/heartbeat` and `capability/result` as notifications and drops the rest
    with a debug line, so a notification-shaped beat refreshes nothing and the watchdog
    disposes the fiber after `3 x heartbeat_ms`. Every other plugin test finishes in
    tens of milliseconds and would pass vacuously; this one waits the watchdog out.
    """
    p = Plugin(name="py-idle", heartbeat_ms=100)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        return {}

    r = await p.register(client)
    assert r.heartbeat_ms == 100

    # 5 x heartbeat_ms, past the 3 x deadline plus the patched 30 ms scan period:
    # if the beat were not refreshing anything, the fiber would be gone by ~330 ms.
    await asyncio.sleep(0.5)

    assert not p.disposed.is_set(), p.disposed_error
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert any(c["name"] == "wave" for c in caps["capabilities"])
    health = P.RobotHealthResult.from_dict(await client.call(P.ROBOT_HEALTH))
    mine = [f for f in health.fibers if f.fiber_id == r.fiber_id]
    assert mine and mine[0].state == "active", health.fibers
    await p.unregister()


@pytest.mark.kernel_patch(FAST_WATCHDOG)
async def test_a_disposed_fiber_is_noticed_and_stops_accepting_executions(client):
    """`plugin/state{disposed}` is the only thing that tells a client its fiber is gone.

    Stopping the beat by hand is the cheapest way to make the kernel dispose us for
    real; what is under test is what the SDK does when it hears about it.
    """
    p = Plugin(name="py-doomed", heartbeat_ms=100)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        return {}

    r = await p.register(client)
    p._stop_beat()

    await asyncio.wait_for(p.disposed.wait(), 5)
    assert "heartbeat" in (p.disposed_error or "").lower(), p.disposed_error

    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert not any(c["name"] == "wave" for c in caps["capabilities"])
    # An execute that somehow still arrives is answered, not left to time out.
    reply = await p._on_execute(
        {
            "exec_id": "x-1",
            "capability": "wave",
            "params": {},
            "proposal": {},
            "lease_ttl_s": 1.0,
        }
    )
    assert reply == {"accepted": False, "reason": "fiber disposed"}
    # `unregister` on an already-disposed fiber is the state being asked for, so it
    # tolerates the kernel's NOT_ATTACHED rather than raising.
    await p.unregister()
    assert p.fiber_id is None and r.fiber_id


class _StubClient:
    """Just enough of `Client` to drive `Plugin` registration off the wire.

    A real kernel cannot be asked to fail `plugin/unregister` with REFUSED on demand,
    and that branch is exactly the one whose *silence* would mislead an adapter into
    powering down while its capabilities were still live.
    """

    def __init__(self, unregister_error=None):
        self.closed = asyncio.Event()
        self.calls = []
        self.unregister_error = unregister_error

    def on_request(self, method, handler):
        pass

    def on_notification(self, method, handler):
        pass

    def notify(self, method, params=None):
        pass

    async def call(self, method, params=None, timeout=None):
        self.calls.append((method, params))
        if method == P.PLUGIN_REGISTER:
            # A heartbeat period long enough that the beat loop never fires here.
            return {"fiber_id": 3, "state": "active", "streams": [], "heartbeat_ms": 100_000}
        if method == P.PLUGIN_UNREGISTER and self.unregister_error is not None:
            raise self.unregister_error
        return {}


async def test_unregister_tolerates_not_attached_and_propagates_everything_else():
    """`unregister` promises the capabilities are off the surface when it returns, so
    the only error it may swallow is the one that means they already are."""
    gone = _StubClient(RpcError(P.code.NOT_ATTACHED, "not attached: fiber 3"))
    p = Plugin(name="py-gone")
    await p.register(gone)
    await p.unregister()
    assert p.fiber_id is None

    stuck = _StubClient(RpcError(P.code.REFUSED, "kernel said no"))
    q = Plugin(name="py-stuck")
    await q.register(stuck)
    with pytest.raises(RpcError) as e:
        await q.unregister()
    assert e.value.code == P.code.REFUSED
    # Still registered and still beating: a retry is meaningful, and silently
    # forgetting the fiber would leave it on the surface with nobody minding it.
    assert q.fiber_id == 3
    q._stop_beat()


class _FakeKernel:
    """A one-connection line server that answers just enough JSON-RPC to hold a fiber.

    A real kernel cannot be asked to fail one heartbeat and then recover, and that is
    the whole of R2: the difference between "this beat went wrong" and "this fiber is
    gone". Everything else about plugins is tested against the real thing.
    """

    def __init__(self, heartbeat_failures: int = 0, heartbeat_ms: int = 40):
        self.heartbeat_failures = heartbeat_failures
        self.heartbeat_ms = heartbeat_ms
        self.heartbeats = 0
        self.beat_seen = asyncio.Event()
        self._writer = None
        self._server = None

    async def open(self) -> Client:
        self._server = await asyncio.start_server(self._serve, host="127.0.0.1", port=0)
        host, port = self._server.sockets[0].getsockname()[:2]
        reader, writer = await asyncio.open_connection(host, port)
        return Client.from_streams(reader, writer, default_timeout=5.0)

    def close(self) -> None:
        if self._server is not None:
            self._server.close()

    def push_disposed(self, fiber_id: int, error: str = "heartbeat timeout") -> None:
        """What the kernel broadcasts when its watchdog gives up on a fiber."""
        self._send(
            {
                "jsonrpc": "2.0",
                "method": P.PLUGIN_STATE,
                "params": {
                    "fiber_id": fiber_id,
                    "plugin": "py-fake",
                    "state": "disposed",
                    "error": error,
                },
            }
        )

    def _send(self, msg: dict) -> None:
        assert self._writer is not None
        self._writer.write(json.dumps(msg).encode() + b"\n")

    async def _serve(self, reader, writer):
        self._writer = writer
        while True:
            line = await reader.readline()
            if not line:
                return
            msg = json.loads(line)
            method, rid = msg.get("method"), msg.get("id")
            if method == P.PLUGIN_HEARTBEAT:
                self.heartbeats += 1
                self.beat_seen.set()
                if self.heartbeats <= self.heartbeat_failures:
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "error": {"code": P.code.INTERNAL, "message": "busy"},
                        }
                    )
                    await writer.drain()
                    continue
                result = {}
            elif method == P.PLUGIN_REGISTER:
                result = {
                    "fiber_id": 1,
                    "state": "active",
                    "streams": [],
                    "heartbeat_ms": self.heartbeat_ms,
                }
            else:
                result = {}
            if rid is not None:
                self._send({"jsonrpc": "2.0", "id": rid, "result": result})
                await writer.drain()


async def _beats(fake: _FakeKernel, n: int, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while fake.heartbeats < n:
        assert asyncio.get_running_loop().time() < deadline, f"only {fake.heartbeats} beats"
        await asyncio.sleep(0.01)


async def test_a_clean_unregister_is_not_a_disposal(client, caplog):
    """The kernel broadcasts `plugin/state{disposed}` for *our own* `plugin/unregister`
    too, to every connection including this one. Reading that as "the kernel took my
    fiber away" would make a supervisor watching `disposed` re-register the plugin it
    had just deliberately shut down — and would put a WARNING in the log on every clean
    shutdown, which is how a team learns to ignore that line."""
    p = Plugin(name="py-polite", heartbeat_ms=500)

    @p.capability("wave", "motion", "low", {"type": "object"})
    async def wave(params, ctx):
        return {}

    await p.register(client)
    with caplog.at_level(logging.DEBUG, logger="oeh_sdk.plugin"):
        await p.unregister()
        # The broadcast arrives on this connection; give the read loop a turn at it.
        await asyncio.sleep(0.05)

    assert not p.disposed.is_set()
    assert p.disposed_error is None
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not warnings, [r.getMessage() for r in warnings]
    caps = await client.call(P.ROBOT_CAPABILITIES)
    assert not any(c["name"] == "wave" for c in caps["capabilities"])


async def test_one_failed_heartbeat_is_retried_rather_than_fatal():
    """The `3 x heartbeat_ms` deadline exists so a dropped beat is survivable. Giving up
    on the first non-terminal error throws that away: the fiber then dies three periods
    later for a reason that had already passed."""
    fake = _FakeKernel(heartbeat_failures=1)
    c = await fake.open()
    p = Plugin(name="py-fake", heartbeat_ms=40)
    try:
        await p.register(c)
        await _beats(fake, 4)
        assert not p.disposed.is_set(), p.disposed_error
        assert p.fiber_id == 1
    finally:
        await c.close()
        fake.close()


async def test_three_failed_heartbeats_in_a_row_give_up_and_say_so():
    """Retrying is not the same as beating at a wall forever: a connection that never
    answers must end up reported, with the reason."""
    fake = _FakeKernel(heartbeat_failures=99)
    c = await fake.open()
    p = Plugin(name="py-fake", heartbeat_ms=40)
    try:
        await p.register(c)
        await asyncio.wait_for(p.disposed.wait(), 5)
        assert "3 heartbeats in a row" in (p.disposed_error or ""), p.disposed_error
        assert fake.heartbeats == 3, fake.heartbeats
    finally:
        await c.close()
        fake.close()


async def test_a_disposed_plugin_releases_the_connection_and_keeps_its_event():
    """Two things a supervisor depends on after a disposal: the connection is free for
    a different plugin (refusing in the name of a fiber that no longer exists helps
    nobody), and `disposed` is the *same* Event across a re-register — rebinding it
    would leave anything already parked on `wait()` waiting on an orphan."""
    fake = _FakeKernel()
    c = await fake.open()
    p = Plugin(name="py-fake", heartbeat_ms=40)
    try:
        await p.register(c)
        event = p.disposed
        fake.push_disposed(1)
        await asyncio.wait_for(p.disposed.wait(), 5)
        assert p.disposed_error == "heartbeat timeout"

        # The connection is free again.
        other = Plugin(name="py-successor", heartbeat_ms=40)
        await other.register(c)
        assert other.fiber_id == 1

        # ...and a waiter parked across a re-register still wakes.
        await other.unregister()
        await p.register(c)
        assert p.disposed is event and not event.is_set()
        parked = asyncio.ensure_future(p.disposed.wait())
        await asyncio.sleep(0)
        fake.push_disposed(1)
        await asyncio.wait_for(parked, 5)
    finally:
        await c.close()
        fake.close()


async def test_register_subscribes_its_notification_handlers_once_per_client():
    """`on_notification` appends, so a connection that cycles plugins would grow these
    lists without bound — the same hazard `Brain.attach` and `Approver.attach` guard
    against."""

    class _Counting(_StubClient):
        def __init__(self):
            super().__init__()
            self.subscriptions = []

        def on_notification(self, method, handler):
            self.subscriptions.append(method)

    c = _Counting()
    p = Plugin(name="py-cycle")
    await p.register(c)
    await p.unregister()
    await p.register(c)
    await p.unregister()
    assert c.subscriptions == [P.CAPABILITY_CANCEL, P.PLUGIN_STATE]
