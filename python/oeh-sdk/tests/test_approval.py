"""The approval channel, with a real `Ask` behind it.

`rule-run-mode: confirm` is the one switch that reliably makes the chain ask a human
about every motion proposal, so these tests patch it on. The `Ask` then has to travel:
brain -> admission -> the connection holding the approval channel -> back -> the
executor. Attaching an `Approver` also displaces the profile's `approval-auto`, which
is what `approval/attach` being preemptive means.
"""

import asyncio

import pytest

from oeh_sdk import Approver, Brain, Client, Plugin, protocol as P

CONFIRM = [{"id": "rule-run-mode", "config": {"mode": "confirm"}}]
POLICY = {"default": "ignore", "rules": {"obs/person": "wake"}}


@pytest.mark.kernel_patch(CONFIRM)
async def test_an_approver_decides_and_its_reason_reaches_the_brain(kernel, client):
    """One turn, two proposals: denied, then allowed. The denial's reason is carried
    all the way back into the brain's `Outcome`, which is the whole point of a human in
    the loop — a brain that only learns "no" cannot do anything differently next time."""
    executed = []

    plugin = Plugin(name="py-arm", heartbeat_ms=500)

    @plugin.capability("wave", "motion", "low", {"type": "object"}, lease_ttl_s=2.0)
    async def wave(params, ctx):
        executed.append(params)
        return {"waved": True}

    await plugin.register(client)

    # The approver gets its own connection, the way a console would.
    approver_client = await Client.connect_uds(kernel, default_timeout=5.0)
    asked: list[dict] = []

    class A(Approver):
        name = "operator-1"

        async def decide(self, request):
            asked.append(request)
            # Deny the first, allow the second: one approver, two answers, so the
            # test cannot pass by the kernel defaulting either way.
            if len(asked) == 1:
                return (False, "not while I am standing here")
            return (True, "looks safe")

    await A().attach(approver_client)

    brain_client = await Client.connect_uds(kernel, default_timeout=5.0)
    outcomes: asyncio.Future = asyncio.get_running_loop().create_future()

    class B(Brain):
        brain_id = "fast"
        wake_policy = POLICY

        async def on_turn(self, turn):
            if not outcomes.done():
                first = await turn.propose("wave", {"n": 1})
                second = await turn.propose("wave", {"n": 2})
                outcomes.set_result((first, second))
            await turn.done()

    await B().attach(brain_client)
    await brain_client.call(P.EVENT_EMIT, {"kind": "obs/person", "payload": {}})
    first, second = await asyncio.wait_for(outcomes, 10)

    assert first["outcome"] == "refused", first
    assert "not while I am standing here" in first["reason"]
    assert second["outcome"] == "executed", second
    # Only the allowed one ever reached the executor.
    assert executed == [{"n": 2}]

    # The request carried enough to explain itself: why the chain is asking, and each
    # rule's verdict on the way in and out.
    assert len(asked) == 2
    req = P.ApprovalRequest.from_dict(asked[0])
    assert req.ask_id and "confirm" in req.reason
    assert isinstance(req.trace, list) and req.trace
    assert req.proposal["capability"] == "wave"

    await brain_client.close()
    await approver_client.close()


async def test_a_second_approver_displaces_the_first(kernel, client):
    """`approval/attach` is preemptive: an operator arriving at a console must not be
    locked out by a stale connection. The displaced one is told so."""
    detached: asyncio.Future = asyncio.get_running_loop().create_future()

    class First(Approver):
        name = "first"

        async def on_detached(self, reason):
            if not detached.done():
                detached.set_result(reason)

    await First().attach(client)

    second_client = await Client.connect_uds(kernel, default_timeout=5.0)
    await Approver("second").attach(second_client)

    assert await asyncio.wait_for(detached, 5) == "replaced"
    await second_client.close()


class _StubClient:
    """Counts subscriptions. `approval/detached` firing twice for one displacement is
    not a crash, which is exactly why it needs pinning."""

    def __init__(self):
        self.closed = asyncio.Event()
        self.subscriptions = []
        self.requests = []

    def on_request(self, method, handler):
        self.requests.append(method)

    def on_notification(self, method, handler):
        self.subscriptions.append(method)

    async def call(self, method, params=None, timeout=None):
        return {}


async def test_reattaching_an_approver_subscribes_once():
    """`on_notification` appends (`on_request` replaces), so only the notification half
    could double up — and a doubled `on_detached` would tell an operator twice that
    they had been displaced once."""
    c = _StubClient()
    a = Approver("console")
    await a.attach(c)
    await a.detach()
    await a.attach(c)
    assert c.subscriptions == [P.APPROVAL_DETACHED]
    assert c.requests == [P.APPROVAL_REQUEST, P.APPROVAL_REQUEST]
