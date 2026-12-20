"""The client against a live kernel: a plain call, a policy refusal, and a subscription."""

import asyncio

import pytest

from oeh_sdk import Client, RpcError, protocol as P

# No module-level `usefixtures("kernel")`: every test that needs a kernel asks for the
# `client` or `kernel` fixture by name, and the two that drive a throwaway local server
# instead would otherwise boot one for nothing.


async def test_robot_state_reports_the_fsm_in_screaming_snake_case(client: Client):
    r = P.RobotStateResult.from_dict(await client.call(P.ROBOT_STATE))
    # `dev-mock-rpc` synthesises lowstate at 500 Hz, so `distill-fsm` walks the FSM off
    # BOOT within a few milliseconds. Whichever state it is in, the spelling is the
    # point: the wire form is SCREAMING_SNAKE_CASE, not the lowercase serde style used
    # for every other enum on this boundary.
    assert r.fsm.isupper() and r.fsm == r.fsm.strip()
    assert r.fsm in {"BOOT", "STANDING", "ACTING", "FALLEN", "EMERGENCY_STOP", "MAINTENANCE"}
    assert r.t_kernel > 0


async def test_a_reserved_event_kind_is_refused_not_rejected_as_malformed(client: Client):
    """`act/*` is the admission pipeline's own bookkeeping. Forging it would make the
    rule chain, the FSM reconciliation and the audit trail disagree at once — so it is
    a policy refusal (REFUSED), not a parse error."""
    with pytest.raises(RpcError) as e:
        await client.call(P.EVENT_EMIT, {"kind": "act/proposed", "payload": {}})
    assert e.value.code == P.code.REFUSED

    # ...and an observation from the same connection goes straight through, which is
    # what makes the refusal above a statement about the *kind* and not about us.
    seq = P.EventEmitResult.from_dict(
        await client.call(P.EVENT_EMIT, {"kind": "obs/sdk_ping", "payload": {"n": 1}})
    ).seq
    assert seq > 0


async def test_log_tail_delivers_events_as_notifications(client: Client):
    """`log/tail` turns the world log into a push subscription on this connection."""
    seen: asyncio.Queue = asyncio.Queue()
    # Subscribe the handler before asking for the tail: backfill is sent *before* the
    # `log/tail` response, so a handler installed afterwards would miss it.
    client.on_notification(P.EVENT, lambda params: seen.put_nowait(P.WorldEvent.from_dict(params)))
    tail = P.LogTailResult.from_dict(await client.call(P.LOG_TAIL, {"prefixes": ["obs"]}))
    assert tail.from_ >= 0

    emitted = P.EventEmitResult.from_dict(
        await client.call(P.EVENT_EMIT, {"kind": "obs/sdk_ping", "payload": {"marker": 42}})
    )

    async def wait_for_it():
        while True:
            ev = await seen.get()
            # The prefix filter matches whole kind segments, so nothing but `obs/*`
            # should arrive here at all.
            assert ev.kind.startswith("obs/")
            if ev.seq == emitted.seq:
                return ev

    ev = await asyncio.wait_for(wait_for_it(), 5)
    assert ev.kind == "obs/sdk_ping"
    assert ev.payload == {"marker": 42}
    # The kernel stamps the source; the caller has no say in it. That is what stops a
    # client forging a `source: "brains"` event, which is how directed brain commands
    # are recognised.
    assert ev.source.startswith("rpc:")


async def test_a_call_on_a_closed_connection_fails_with_kernel_gone(kernel):
    """Fail-closed, and with the code that says "do not retry"."""
    c = await Client.connect_uds(kernel, default_timeout=5.0)
    assert not c.closed.is_set()
    await c.call(P.ROBOT_HEALTH)
    await c.close()
    assert c.closed.is_set()
    with pytest.raises(RpcError) as e:
        await c.call(P.ROBOT_STATE)
    assert e.value.code == P.code.KERNEL_GONE


async def test_an_unknown_method_is_method_not_found(client: Client):
    with pytest.raises(RpcError) as e:
        await client.call("robot/does_not_exist")
    assert e.value.code == P.code.METHOD_NOT_FOUND


async def test_a_call_in_flight_when_the_connection_dies_fails_with_kernel_gone():
    """The path that matters: the kernel is SIGINT'd (or simply hangs up) while a
    `turn/propose` is out. Without it, that call waits forever — the default timeout is
    `None` precisely because a proposal legitimately blocks for a whole admission round
    trip, so the connection *is* the bound.

    Driven by a throwaway server rather than a real kernel: this is the client's EOF
    handling, and a server that answers nothing and then hangs up makes it exact rather
    than a matter of timing. It also exercises `Client.from_streams`, which the socket
    path never reaches.
    """
    got_request = asyncio.Event()

    async def hang_up(reader, writer):
        await reader.readline()  # take the request, answer nothing
        got_request.set()
        writer.close()

    server = await asyncio.start_server(hang_up, host="127.0.0.1", port=0)
    host, port = server.sockets[0].getsockname()[:2]
    reader, writer = await asyncio.open_connection(host, port)
    c = Client.from_streams(reader, writer)
    try:
        with pytest.raises(RpcError) as e:
            await c.call(P.TURN_PROPOSE, {"brain_id": "fast", "turn": 1, "capability": "walk"})
        assert e.value.code == P.code.KERNEL_GONE
        assert got_request.is_set()
        # The EOF winds the whole connection down on its own — an app that reacts to
        # `closed` by dropping the Client must not leak a parked write task or an fd.
        assert c.closed.is_set()
        await asyncio.wait_for(asyncio.shield(c._write_task), 5)
        assert c._write_task.done() and c._read_task.done()
    finally:
        await c.close()
        # `close()` only, never `wait_closed()`: on CPython 3.12 that call does not
        # return once a *client* has hung up on a still-serving handler, and this test
        # is about the client, not about asyncio's server shutdown.
        server.close()


async def test_close_called_from_inside_a_handler_does_not_cancel_itself():
    """`on_notification("shutdown", ...)` closing the client is the obvious way to
    react to the kernel going away — and that handler runs in one of the tasks
    `close()` cancels. Cancelling the caller would raise `CancelledError` straight out
    of `close()` and leave the connection half shut."""
    done = asyncio.Event()
    served = asyncio.Event()

    async def serve(reader, writer):
        writer.write(b'{"jsonrpc":"2.0","method":"shutdown","params":{"reason":"restart"}}\n')
        await writer.drain()
        await reader.read()  # hold the connection open until the client goes away
        writer.close()
        served.set()

    server = await asyncio.start_server(serve, host="127.0.0.1", port=0)
    host, port = server.sockets[0].getsockname()[:2]
    reader, writer = await asyncio.open_connection(host, port)
    c = Client.from_streams(reader, writer)

    async def on_shutdown(params):
        await c.close()
        done.set()

    c.on_notification(P.SHUTDOWN, on_shutdown)
    try:
        await asyncio.wait_for(done.wait(), 5)
        assert c.closed.is_set()
        # Wait the server handler out on its own event rather than `wait_closed()`
        # (see the note above), so it cannot outlive the test.
        await asyncio.wait_for(served.wait(), 5)
    finally:
        server.close()  # see the note above: no `wait_closed()` on 3.12
