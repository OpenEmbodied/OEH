import asyncio
import time
from types import SimpleNamespace

import pytest

from oeh_policy.gateway import ExecutionGate, FollowingRows


@pytest.fixture
def gate():
    events = []
    value = ExecutionGate(lambda kind, payload: events.append((kind, payload)),
                          native_step_limit=3, deadline=time.monotonic() + 10)
    value.events = events
    return value


def context():
    return SimpleNamespace(trace_id="real-kernel-trace", exec_id="exec", cancelled=asyncio.Event())


async def test_cannot_execute_without_offer_or_twice(gate):
    with pytest.raises(RuntimeError):
        gate.before({"a": 1})
    done = gate.offer([{"a": 1}], context(), time.monotonic() + 5)
    ticket = gate.before({"a": 1})
    with pytest.raises(RuntimeError):
        gate.before({"a": 1})
    gate.after(ticket, {"a": 1}, terminal=False, observed_state_sha256="state")
    assert await done == {"executed_steps": 1}
    with pytest.raises(ValueError):
        gate.after(ticket, {"a": 1}, terminal=False, observed_state_sha256="state")
    assert len([k for k, p in gate.events if k == "action_executed"]) == 1


async def test_changed_action_revokes_pending_execution(gate):
    done = gate.offer([{"a": 1}], context(), time.monotonic() + 5)
    with pytest.raises(ValueError):
        gate.before({"a": 2})
    with pytest.raises(RuntimeError):
        await done
    assert not any(k == "action_executed" for k, p in gate.events)


@pytest.mark.parametrize("reason", ["cancelled", "deadline"])
async def test_revocation_between_chunk_steps_prevents_next_step(gate, reason):
    ctx = context()
    done = gate.offer([{"a": 1}, {"a": 2}], ctx, time.monotonic() + 5)
    ticket = gate.before({"a": 1})
    gate.after(ticket, {"a": 1}, terminal=False, observed_state_sha256="state")
    if reason == "cancelled":
        ctx.cancelled.set()
    else:
        gate.pending["deadline"] = time.monotonic() - 1
    with pytest.raises(RuntimeError):
        gate.before({"a": 2})
    with pytest.raises(RuntimeError):
        await done
    assert gate.step == 1


async def test_terminal_stops_chunk_and_excess_budget_is_refused(gate):
    done = gate.offer([{"a": 1}, {"a": 2}], context(), time.monotonic() + 5)
    ticket = gate.before({"a": 1})
    gate.after(ticket, {"a": 1}, terminal=True, observed_state_sha256="state")
    assert await done == {"executed_steps": 1}
    with pytest.raises(RuntimeError):
        gate.before({"a": 2})


async def test_an_admitted_chunk_runs_to_its_end_and_the_budget_refuses_the_next_chunk(gate):
    gate.step = 2  # one native step left in the budget of 3
    done = gate.offer([{"a": 1}, {"a": 2}], context(), time.monotonic() + 5)
    for row in ({"a": 1}, {"a": 2}):  # the official loop submits the whole chunk (RoboDojo checks its end between chunks)
        ticket = gate.before(row)
        gate.after(ticket, row, terminal=False, observed_state_sha256="state")
    assert await done == {"executed_steps": 2}
    assert gate.step == 4
    with pytest.raises(ValueError, match="budget"):
        gate.offer([{"a": 3}], context(), time.monotonic() + 5)


async def test_following_rows_are_admitted_one_at_a_time_after_each_receipt(gate):
    follow = iter([{"a": 2}, {"a": 3}])
    done = gate.offer(FollowingRows([{"a": 1}], 3, lambda state: next(follow)), context(), time.monotonic() + 5)
    assert [k for k, p in gate.events].count("action_proposed") == 1
    with pytest.raises(RuntimeError, match="following row"):
        gate.admit({"a": 2})  # the first row has not been executed yet
    for index, row in enumerate(({"a": 1}, {"a": 2}, {"a": 3})):
        if index:
            gate.admit(gate.pending["follow"](None))
        proposals = [p for k, p in gate.events if k == "action_proposed"]
        assert [p["index"] for p in proposals] == list(range(index + 1))
        ticket = gate.before(row)
        gate.after(ticket, row, terminal=False, observed_state_sha256="state")
        assert (gate.pending is None) == (index == 2)
    assert await done == {"executed_steps": 3}
    admissions = [p for k, p in gate.events if k == "oeh_admission"]
    assert [p["trace_id"] for p in admissions] == [f"real-kernel-trace:exec:{i}" for i in range(3)]


async def test_a_listed_chunk_cannot_grow(gate):
    gate.offer([{"a": 1}, {"a": 2}], context(), time.monotonic() + 5)
    ticket = gate.before({"a": 1})
    gate.after(ticket, {"a": 1}, terminal=False, observed_state_sha256="state")
    with pytest.raises(RuntimeError, match="following row"):
        gate.admit({"a": 9})
