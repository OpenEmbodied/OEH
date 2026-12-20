"""A brain driven by the kernel: waking, steering, proposing, and going idle again."""

import asyncio

import pytest

from oeh_sdk import Brain, RpcError, protocol as P

#: The only wake rule these tests need: `obs/person` wakes, everything else (including
#: the watchdog's `health/stale` chatter about the camera nobody is publishing) is
#: ignored, so a turn happens exactly when the test says so.
POLICY = {"default": "ignore", "rules": {"obs/person": "wake"}}


async def _cursor(client, brain_id="fast"):
    return P.BrainCursorResult.from_dict(
        await client.call(P.BRAIN_CURSOR, {"brain_id": brain_id})
    )


async def test_a_steer_reaches_on_steer_while_a_turn_is_running(client):
    """Steering a *running* brain adds to the turn it is already in — no new turn, no
    new handle. This is the half of `turn/steer` that is not a wake."""
    started = asyncio.Event()
    release = asyncio.Event()
    steered: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            started.set()
            await release.wait()
            await turn.done()

        async def on_steer(self, observation):
            if not steered.done():
                steered.set_result(observation)

    await B().attach(client)
    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    await asyncio.wait_for(started.wait(), 5)

    await client.call(P.TURN_STEER, {"brain_id": "fast", "text": "stop and look at me"})
    obs = await asyncio.wait_for(steered, 5)
    # A directed steer bypasses the wake policy (`default: ignore` would otherwise
    # drop it) because only `Brains::steer` can write a `brain/steer` with source
    # `"brains"` — an `event/emit` cannot forge one.
    assert obs["wake_reason"]["kind"] == "brain/steer"
    assert obs["wake_reason"]["action"] == "steer"
    release.set()


async def test_a_steer_at_an_idle_brain_wakes_it_as_a_turn(client):
    """The other half: the same `turn/steer` on an idle brain opens a turn, and the
    wake reason says where it came from. A brain must handle both."""
    woken: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            if not woken.done():
                woken.set_result(turn.observation)
            await turn.done()

    await B().attach(client)
    assert (await _cursor(client)).status == "idle"

    await client.call(P.TURN_STEER, {"brain_id": "fast", "text": "look at me"})
    obs = await asyncio.wait_for(woken, 5)
    assert obs["wake_reason"]["kind"] == "brain/steer"


async def test_turn_done_puts_the_brain_back_to_idle(client):
    """`turn/done` is the brain saying it is finished; `brain/cursor` is how anyone
    else — a console, a supervisor — can see that it is."""
    done = asyncio.Event()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            assert (await _cursor(client)).status == "running"
            await turn.done("observation exhausted")
            done.set()

    await B().attach(client)
    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    await asyncio.wait_for(done.wait(), 5)

    async def idle():
        while (await _cursor(client)).status != "idle":
            await asyncio.sleep(0.02)

    await asyncio.wait_for(idle(), 5)


async def test_reattaching_does_not_dispatch_every_turn_twice(client):
    """`Client.on_notification` appends, so an `attach` that subscribes again would run
    `on_turn` twice per wake: two `turn/propose` calls for one intent (the robot does
    the thing twice) and the loser's `turn/done` comes back NOT_ATTACHED, which this
    class treats as ordinary — so the duplication would be completely silent. A
    supervisor reconnecting after a refusal or a detach is the ordinary path here."""
    turns = []
    first = asyncio.Event()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            turns.append(turn.turn)
            first.set()
            await turn.done()

    b = B()
    await b.attach(client)
    await b.detach()
    await b.attach(client)

    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    await asyncio.wait_for(first.wait(), 5)

    async def idle():
        while (await _cursor(client)).status != "idle":
            await asyncio.sleep(0.02)

    await asyncio.wait_for(idle(), 5)
    # A duplicate handler appends from the same `_fanout`, so it would already be here.
    assert len(turns) == 1, turns


async def test_a_raising_on_turn_closes_the_turn_instead_of_stalling_the_brain(client):
    """A turn nobody ends is ended by the kernel's `turn_timeout_ms` — 30 seconds by
    default — during which the brain is `running`, gets no new turns, and the log says
    only `turn_timeout`. Ending it here costs one call and names the cause."""
    ended: asyncio.Queue = asyncio.Queue()
    client.on_notification(
        P.EVENT,
        lambda params: ended.put_nowait(P.WorldEvent.from_dict(params)),
    )
    await client.call(P.LOG_TAIL, {"prefixes": ["brain"]})

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            raise RuntimeError("boom")

    await B().attach(client)
    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})

    async def turn_end():
        while True:
            ev = await ended.get()
            if ev.kind == "brain/turn_end":
                return ev

    # 5 s, not 30: the point is that the SDK closed it, not the kernel's sweep.
    ev = await asyncio.wait_for(turn_end(), 5)
    # The type, not the message: `reason` lands in the world log, and an exception
    # message can be carrying anything the failure happened to hold.
    assert ev.payload["reason"] == "error: RuntimeError", ev.payload
    assert (await _cursor(client)).status == "idle"


async def test_say_is_a_proposal_like_any_other(client):
    """`say` has no side door: it goes through the same admission chain as `walk`, as
    a built-in capability (class `speech`, risk `none`). The proof is that it comes
    back as an `Outcome` with a `proposal_id`, not as a bare ack."""
    out: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            if not out.done():
                out.set_result((await turn.say("Hello! How can I help?"), turn.last_proposal_id))
            await turn.done()

    await B().attach(client)
    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    outcome, proposal_id = await asyncio.wait_for(out, 5)
    assert outcome["outcome"] == "executed", outcome
    assert proposal_id


async def test_detach_gives_the_brain_back_and_the_turn_carries_a_trace_id(client):
    """After `brain/detach` the brain is nobody's, so `brain/cursor` no longer finds
    it — NOT_ATTACHED, the same code as asking about a brain that never existed."""
    seen: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            if not seen.done():
                seen.set_result((turn.trace_id, turn.turn))
            await turn.done()

    b = B()
    cursor = await b.attach(client)
    assert cursor >= 0
    await client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    trace_id, turn = await asyncio.wait_for(seen, 5)
    # The trace id ties this turn's `brain/*` and `act/*` lines together in the log.
    assert trace_id and turn >= 1

    await b.detach()
    with pytest.raises(RpcError) as e:
        await _cursor(client)
    assert e.value.code == P.code.NOT_ATTACHED


class _StubClient:
    """Just enough of `Client` to drive `Brain.attach`'s error handling.

    The retry below is a rule about *which* refusals are transient, and a real kernel
    only produces them by losing a race. A stub is the honest way to pin it: it can
    fail the first attach on demand, which the kernel cannot be asked to do.
    """

    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = []
        self.closed = asyncio.Event()

    def on_notification(self, method, handler):
        pass

    async def call(self, method, params=None, timeout=None):
        self.calls.append((method, params))
        if self.failures:
            raise self.failures.pop(0)
        return {"cursor": 7}


async def test_attach_retries_once_on_the_two_transient_refusals():
    """2026-09-21 ruling: `brain/attach` can lose a race with a detach or a disconnect
    on the same connection. Both refusals are states the kernel is already leaving, so
    the SDK retries exactly once rather than making every caller know that."""
    for message in ("attach in progress", "detached during attach"):
        c = _StubClient([RpcError(P.code.REFUSED, message)])
        assert await Brain("fast").attach(c) == 7
        assert [m for m, _ in c.calls] == [P.BRAIN_ATTACH, P.BRAIN_ATTACH]


async def test_attach_does_not_retry_a_real_conflict_or_a_second_failure():
    """Once, not forever: a brain genuinely held by another connection must surface as
    a refusal, not as a retry loop."""
    taken = _StubClient([RpcError(P.code.REFUSED, "brain `fast` is already attached")])
    with pytest.raises(RpcError) as e:
        await Brain("fast").attach(taken)
    assert e.value.code == P.code.REFUSED
    assert len(taken.calls) == 1

    twice = _StubClient(
        [
            RpcError(P.code.REFUSED, "attach in progress"),
            RpcError(P.code.REFUSED, "attach in progress"),
        ]
    )
    with pytest.raises(RpcError):
        await Brain("fast").attach(twice)
    assert len(twice.calls) == 2


def test_a_class_level_wake_policy_is_not_shared_between_instances():
    """A shallow copy would leave the nested `rules` and `budget` maps shared — and
    those are the only parts of a policy anyone edits at run time."""

    class B(Brain):
        brain_id = "fast"
        wake_policy = {"default": "ignore", "rules": {"obs/person": "wake"}}

    a, b = B(), B()
    a.wake_policy["rules"]["obs/person"] = "interrupt"
    assert b.wake_policy["rules"]["obs/person"] == "wake"
    assert B.wake_policy["rules"]["obs/person"] == "wake"
