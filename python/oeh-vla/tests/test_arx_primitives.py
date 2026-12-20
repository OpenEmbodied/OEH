"""The eight primitives against an offline backend: carry mode, fail-closed, re-arm, finish."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pytest

from arx_fakes import (
    ACTION_SPACE,
    MODEL_ID,
    START_JOINTS,
    CountingExecutor,
    FakeArxBackend,
    FakeClock,
    FakePolicy,
    make_primitives,
)
from oeh_vla.arx_ledger import ARMS, ArxLedger, ArxLedgerUnknown, archive_metadata_extra
from oeh_vla.arx_primitives import ArxPrimitives
from oeh_vla.contracts import ContractError
from oeh_vla.trajectory import CAMERAS, EpisodeWriter, load_array, validate_episode

ZERO = np.zeros(14, dtype=np.float32)


# -- 1: carry-mode interpolation (the ported RPent test) ---------------------------------


async def test_carry_mode_scales_joints_and_passes_the_gripper_command_through():
    backend, _, primitives, _ = await make_primitives(
        joints=ZERO, proposal_delta=0.1, uniform_decay=0.01, held_width={"left": 0.71}
    )
    result = await primitives.move_relative(left={"dz": 0.05}, speed=0.25, max_steps=3)
    assert result["executed_steps"] == 3
    assert result["speed"] == pytest.approx(0.25)

    for step, (joint, gripper) in enumerate([(0.025, 0.1), (0.05, 0.2), (0.075, 0.3)]):
        row = backend.executed_rows[step]
        # Arm joints compound off the EXECUTED joints, one quarter of the server's step.
        assert row[0] == pytest.approx(joint, abs=1e-6), f"row {step} joint"
        assert row[12] == pytest.approx(joint, abs=1e-6), f"row {step} right joint"
        # The gripper channels are commands, not velocities: unscaled, or a squeeze of
        # 0 becomes a squeeze of ~0.5 and the payload is released mid-transport.
        assert row[6] == pytest.approx(gripper, abs=1e-6), f"row {step} gripper"
        assert row[13] == pytest.approx(gripper, abs=1e-6)

    assert primitives.ledger.gripper_cmd["left"] == float(np.float32(0.3))
    assert primitives._hold_target("left")["gripper_opening"] == float(np.float32(0.3))

    # A squeeze held from the ledger survives a measurement that reads the object width.
    assert primitives.measured_openings()["left"] == pytest.approx(0.71)
    primitives.ledger.gripper_cmd["left"] = 0.0
    hold = primitives._hold_target("left")
    assert hold["gripper_closed"] is True
    assert hold["gripper_opening"] == 0.0


async def test_full_speed_sends_the_proposal_unmodified():
    backend, _, primitives, _ = await make_primitives(joints=ZERO, proposal_delta=0.1)
    await primitives.move_relative(left={"dz": 0.05}, speed=1.0, max_steps=1)
    assert len(backend.executed_rows) == 1
    assert list(backend.executed_rows[0]) == [pytest.approx(v) for v in backend.proposals[0]]


# -- 3: a zero-step reached must not publish an observation ------------------------------


async def test_zero_step_reached_publishes_no_observation_and_leaves_the_executor_usable():
    backend, executor, primitives, _ = await make_primitives()
    here = primitives.eef_state()["left"]["position"]
    reached = await primitives.move_eef(left={"position": list(here)})
    assert reached["stop_reason"] == "reached"
    assert reached["executed_steps"] == 0
    assert reached["success"] is True
    assert backend.steps == 0
    # Contract §7.1: `observe` demands an idle, ready executor and a strictly
    # increasing sequence, so publishing one here would refuse the NEXT primitive.
    assert executor.observe_calls == 0

    moved = await primitives.move_relative(left={"dz": 0.01})
    assert moved["success"] is True
    assert moved["stop_reason"] == "reached"
    assert executor.observe_calls == moved["executed_steps"] >= 1


# -- 4/5: stall and working range ----------------------------------------------------------


async def test_stall_window_widens_with_carry_speed():
    backend, _, primitives, _ = await make_primitives(
        joints=ZERO, proposal_delta=0.1, uniform_decay=0.0
    )
    result = await primitives.move_relative(left={"dz": 0.05}, speed=0.25, max_steps=40)
    assert result["stop_reason"] == "stalled"
    assert result["success"] is False
    assert "hint" in result
    # max(8, round(8 / 0.25)) == 32
    assert result["executed_steps"] == 32
    assert backend.steps == 32


async def test_working_range_stops_after_exactly_one_attempt():
    backend, _, primitives, _ = await make_primitives(unsolvable_after=0)
    result = await primitives.move_relative(left={"dz": 0.05})
    assert result["stop_reason"] == "working_range"
    assert result["success"] is False
    assert result["executed_steps"] == 0
    assert backend.ik_calls == 1
    assert backend.steps == 0
    assert "working range" in result["hint"]


# -- 6: fail-closed ------------------------------------------------------------------------


async def test_an_unknown_ledger_refuses_every_hold_and_steps_nothing():
    backend, _, primitives, _ = await make_primitives(
        policy=FakePolicy(base=START_JOINTS, gripper=0.0)
    )
    primitives.ledger.clear()
    here = primitives.eef_state()["left"]["position"]

    with pytest.raises(ArxLedgerUnknown):
        await primitives.move_eef(left={"position": list(here)})
    with pytest.raises(ArxLedgerUnknown):
        await primitives.move_relative(left={"dz": 0.01})
    with pytest.raises(ArxLedgerUnknown):
        await primitives.set_gripper(arm="left", opening=1.0)
    with pytest.raises(ArxLedgerUnknown):
        await primitives.wait(steps=2)
    with pytest.raises(ArxLedgerUnknown):
        await primitives.return_to_start()
    assert backend.steps == 0

    # `vla_act` and `reset` ESTABLISH the ledger, so they must stay reachable.
    established = await primitives.vla_act(
        observation_id="obs-1", subgoal="lift the clock", execute_steps=2
    )
    assert established["success"] is True
    assert primitives.ledger.gripper_cmd == {"left": 0.0, "right": 0.0}


# -- 7/8: set_gripper ramps from the LEDGER --------------------------------------------------


async def test_set_gripper_ramps_from_the_command_not_the_measurement():
    backend, _, primitives, _ = await make_primitives(
        joints=np.concatenate([START_JOINTS[:6], [0.0], START_JOINTS[7:13], [0.0]]).astype(
            np.float32
        ),
        held_width={"left": 0.71},
    )
    assert primitives.ledger.gripper_cmd["left"] == 0.0
    assert primitives.measured_openings()["left"] == pytest.approx(0.71)

    result = await primitives.set_gripper(arm="left", opening=1.0, steps=4)
    assert result["success"] is True
    assert result["executed_steps"] == 4
    commanded = [row[6] for row in backend.executed_rows]
    assert commanded == [pytest.approx(v) for v in (0.25, 0.5, 0.75, 1.0)]
    # The other arm's channel is untouched; it is still held at its own last command.
    assert [row[13] for row in backend.executed_rows] == [pytest.approx(0.0)] * 4
    assert result["commanded_opening"] == pytest.approx(1.0)
    assert result["measured_opening"] == pytest.approx(1.0)


async def test_set_gripper_reports_a_working_range_stop_instead_of_completed():
    backend, _, primitives, _ = await make_primitives(
        joints=np.concatenate([START_JOINTS[:6], [0.0], START_JOINTS[7:13], [0.0]]).astype(
            np.float32
        ),
        unsolvable_after=1,
    )
    result = await primitives.set_gripper(arm="left", opening=1.0, steps=4)
    assert result["success"] is False
    assert result["stop_reason"] == "working_range"
    assert result["executed_steps"] == 1


# -- 9/10: vla_act ---------------------------------------------------------------------------


async def test_a_rejected_chunk_is_not_a_success_and_leaves_the_ledger_unknown():
    out_of_range = np.full(14, 99.0, dtype=np.float32)
    backend, _, primitives, _ = await make_primitives(
        policy=FakePolicy(base=out_of_range, gripper=0.5), establish_ledger=False
    )
    result = await primitives.vla_act(
        observation_id="obs-1", subgoal="lift the clock", execute_steps=3
    )
    assert result["success"] is False
    assert result["status"] == "rejected"
    assert result["executed_steps"] == 0
    assert primitives.ledger.gripper_cmd == {"left": None, "right": None}
    assert backend.steps == 0


async def test_vla_act_executes_only_the_requested_prefix():
    backend, executor, primitives, _ = await make_primitives(
        policy=FakePolicy(base=START_JOINTS, gripper=0.0)
    )
    result = await primitives.vla_act(
        observation_id="obs-1", subgoal="lift the clock", execute_steps=4
    )
    assert result["success"] is True
    assert result["executed_steps"] == 4
    assert result["execute_steps"] == 4
    chunk = executor.chunks[-1]
    # Contract §7.9: `validate_actions` checks ALL rows, so only the prefix is sent.
    assert len(chunk.actions) == 4
    assert chunk.execute_prefix == 4
    assert backend.steps == 4
    assert result["gripper_opening_range"]["left"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert primitives.counters["vla_calls"] == 1
    assert primitives.counters["vla_steps"] == 4


# -- 11/12: the re-arm escape hatch -----------------------------------------------------------


async def test_rearm_recovers_wait_and_return_but_not_the_move_capabilities():
    backend, executor, primitives, _ = await make_primitives()
    resets, resumes = executor.reset_calls, backend.resumes

    primitives.cancelled = asyncio.Event()
    primitives.cancelled.set()
    halted = await primitives.move_relative(left={"dz": 0.05})
    assert halted["stop_reason"] == "executor_halted"
    assert executor.ready is False
    primitives.cancelled = None

    # `move_*` must fail loudly: a halted executor is not something to paper over.
    with pytest.raises(ContractError):
        await primitives.move_relative(left={"dz": 0.05})

    settled = await primitives.wait(steps=2)
    assert settled["success"] is True
    assert settled["executed_steps"] == 2
    home = await primitives.return_to_start(max_steps=40)
    assert home["stop_reason"] == "completed"

    assert executor.reset_calls == resets + 1
    assert backend.resumes == resumes + 1


async def test_a_negative_stop_ack_latches_and_is_reported_not_raised():
    backend, executor, primitives, _ = await make_primitives()
    backend.stop_ack = False
    await executor.cancel()
    assert executor.ready is False

    result = await primitives.return_to_start()
    assert result["stop_reason"] == "executor_halted"
    assert result["success"] is False
    assert result["executed_steps"] == 0
    assert backend.steps == 0


# -- 13: return_to_start ------------------------------------------------------------------------


async def test_the_settle_wait_is_outside_the_travel_budget():
    backend, _, primitives, _ = await make_primitives(
        joints=np.concatenate([START_JOINTS[:6], [0.0], START_JOINTS[7:13], [0.0]]).astype(
            np.float32
        )
    )
    result = await primitives.return_to_start(max_steps=10, lift_m=0.05)
    # Two 6-step gripper ramps exhaust a 10-step budget, so lift and return are skipped.
    assert result["phases"]["open_left"] == 6
    assert result["phases"]["open_right"] == 6
    assert "lift" not in result["phases"]
    assert "return" not in result["phases"]
    # ... and the settle still runs: it is the native check's window, not travel.
    assert result["phases"]["settle"] == 8
    assert backend.steps == 6 + 6 + 8
    assert result["within_native_tolerance"] == {"left": True, "right": True}
    assert result["distance_to_start"]["left"]["max_axis_m"] == pytest.approx(0.0, abs=1e-6)


async def test_return_tolerance_reads_the_measured_opening():
    backend, _, primitives, _ = await make_primitives(
        joints=np.concatenate([START_JOINTS[:6], [0.0], START_JOINTS[7:13], [0.0]]).astype(
            np.float32
        ),
        held_width={"left": 0.71},
    )
    result = await primitives.return_to_start(max_steps=20, lift_m=0.0, open_grippers=False)
    # At home, but still squeezing: the measured 0.71 is below the native 0.8 threshold.
    assert result["distance_to_start"]["left"]["max_axis_m"] == pytest.approx(0.0, abs=1e-6)
    assert result["within_native_tolerance"]["left"] is False
    assert result["within_native_tolerance"]["right"] is False


# -- 14/15/16: finish -----------------------------------------------------------------------------


async def test_finish_holds_to_native_termination_without_touching_the_ledger():
    backend, _, primitives, _ = await make_primitives(terminal_at_step=30)
    backend.outcome_data = {
        "native_success": True,
        "native_score": 1.0,
        "status": "success",
        "native_control_steps": 30,
    }
    before = dict(primitives.ledger.gripper_cmd)
    result = await primitives.finish(status="success", summary="table organised", hold=True)
    assert result["held_steps_until_native_termination"] == 30
    assert backend.steps == 30
    # The hold re-commands; it must never move the ledger, or a later primitive would
    # inherit a command nothing asked for.
    assert primitives.ledger.gripper_cmd == before
    assert result["native_outcome"] == "resolved"
    assert result["native_success"] is True
    assert result["status"] == "success"
    assert result["native_score"] == 1.0
    assert backend.finish_calls == ["terminal"]
    # One `finish` call is one primitive, counted once, on every path through the body.
    assert result["counters"]["primitives"] == 1
    assert primitives.counters["primitives"] == 1


async def test_a_requested_success_never_overrides_the_native_verdict():
    _, _, primitives, _ = await make_primitives()
    result = await primitives.finish(status="success", summary="I think so", hold=False)
    assert result["requested_success"] is True
    assert result["success"] is False
    assert result["status"] == "failure"


async def test_a_hold_that_outlives_finish_wait_reports_pending_and_keeps_holding():
    """The bound is a REPORTING bound, not a kill switch.

    Aborting the hold on the bound — cancelling the task, cancelling the executor and
    calling ``backend.finish("model_stop")`` — ends the episode without native
    termination, so the native score can never arrive. The whole route exists to get
    that score. So the hold is left running, this call answers ``pending`` well inside
    the brain's own tool timeout, and :meth:`join_finish_hold` collects the verdict
    afterwards. That is the reference implementation's semantics (HarnessVLA
    ``toolkit.py``: a daemon hold joined with a timeout, ``native_outcome: "pending"``
    on the bound, the verdict landing in result.json when the run closes).
    """
    backend, executor, primitives, _ = await make_primitives()
    primitives.finish_wait_s = 0.05
    backend.release.clear()
    result = await primitives.finish(status="success", summary="hold forever", hold=True)

    assert result["native_outcome"] == "pending"
    assert result["_finish"] is True
    # Nothing is verified yet, so the verdict fields stay false; `status` echoes the
    # claim. Read the two together.
    assert result["status"] == "success"
    assert result["success"] is False
    assert result["native_success"] is False
    assert result["native_score"] is None
    assert "note" in result
    # Counted once, on this path too — and the join does not count a second time.
    assert result["counters"]["primitives"] == 1

    # The hold survived the bound, and the episode was NOT finalised behind its back.
    assert executor.cancel_calls == 0
    assert backend.finish_calls == []
    task = primitives._finish_hold_task
    assert task is not None and not task.done()

    # Let it reach native termination, then join: the verdict is rewritten in place.
    backend.outcome_data = {
        "native_success": True,
        "native_score": 1.0,
        "status": "success",
        "native_control_steps": 4,
    }
    backend.terminal_at_step = backend.step_id + 1
    backend.release.set()
    final = await primitives.join_finish_hold()
    assert final is not None
    assert final["native_outcome"] == "resolved"
    assert final["native_success"] is True
    assert final["status"] == "success"
    assert final["native_score"] == 1.0
    assert backend.finish_calls == ["terminal"]
    assert primitives._finish_hold_task is None
    assert primitives.finish_result_dict == final
    assert final["counters"]["primitives"] == 1, "joining is not a second primitive"


async def test_a_detached_hold_that_is_cancelled_from_outside_reports_timeout():
    """``timeout`` stays reachable, and now means only what it says.

    A hold that ends *without* native termination because something cancelled it — the
    kernel reaping the execution, not the reporting bound — forfeits the native score,
    and that is the case the word describes. ``executor.execute`` re-raises
    ``CancelledError`` after its stop dance, so the body must swallow it or the brain
    gets no result at all.
    """
    backend, _, primitives, _ = await make_primitives()
    backend.release.clear()
    finishing = asyncio.create_task(
        primitives.finish(status="success", summary="hold", hold=True)
    )
    await asyncio.wait_for(backend.step_started.wait(), timeout=2.0)
    hold = primitives._finish_hold_task
    assert hold is not None
    hold.cancel()
    backend.release.set()
    result = await asyncio.wait_for(finishing, timeout=5.0)
    assert result["native_outcome"] == "timeout"
    assert result["_finish"] is True
    assert result["success"] is False


async def test_close_joins_a_detached_hold_and_is_a_no_op_otherwise():
    backend, _, primitives, _ = await make_primitives()
    # Nothing pending: `close` must not raise and must not invent a result.
    assert await primitives.close() is None

    primitives.finish_wait_s = 0.05
    backend.release.clear()
    pending = await primitives.finish(status="failure", summary="ran out of ideas", hold=True)
    assert pending["native_outcome"] == "pending"
    backend.terminal_at_step = backend.step_id + 1
    backend.release.set()
    final = await primitives.close()
    assert final is not None
    assert final["native_outcome"] == "resolved"
    # Joining twice is safe and returns the same settled dict.
    assert await primitives.close() == final


async def test_an_exploration_failure_close_out_steps_nothing():
    backend, _, primitives, _ = await make_primitives(exploration=True)
    result = await primitives.finish(status="failure", summary="abandoned attempt")
    assert backend.steps == 0
    assert result["held_steps_until_native_termination"] == 0
    assert result["status"] == "failure"
    assert backend.finish_calls == ["model_stop"]


# -- 17: reset -------------------------------------------------------------------------------------


async def test_reset_finishes_the_old_attempt_before_relaunching():
    fresh = FakeArxBackend(episode_id="ep-fake-2")

    async def relaunch():
        clock = FakeClock()
        executor = CountingExecutor(fresh, ACTION_SPACE, MODEL_ID, clock=clock)
        await executor.reset(fresh.episode_id)
        return fresh, executor, fresh.episode_id

    backend, _, primitives, _ = await make_primitives(exploration=True, relaunch=relaunch)
    primitives.chunk_seq = 7
    primitives.native_terminal = True

    result = await primitives.reset(reason="the clock fell over")
    assert backend.finish_calls == ["model_stop"]
    assert result["attempt"] == 1
    assert primitives.ledger.attempt == 1
    assert primitives.ledger.episode_id == "ep-fake-2"
    assert primitives.chunk_seq == 0
    assert primitives.native_terminal is False
    assert primitives.ledger.start_poses is not None
    # `reset` ESTABLISHES the ledger; it does not merely clear it. Both channels carry
    # the fresh simulator's own gripper command (`states[i*7+6]`, which right after a
    # native reset is `control_manager.prev_control`, a command and not a measurement).
    assert primitives.ledger.gripper_cmd == {
        arm: float(fresh.pose(arm)["commanded"]) for arm in ARMS
    }
    assert all(v is not None for v in primitives.ledger.gripper_cmd.values())
    # The ledger block of the result dict shows the established values too, so the
    # event the plugin emits from it is not a ledger full of nulls.
    assert result["ledger"]["gripper_cmd"] == primitives.ledger.gripper_cmd


async def test_every_primitive_is_reachable_again_after_a_reset():
    """The half of contract §2.2 that a clearing reset silently broke.

    With both channels left ``None``, every analytic primitive raised
    ``ArxLedgerUnknown`` — including ``arx_x5_wait`` and ``arx_x5_return_to_start``,
    which exist precisely so the arms can still get home, and ``finish``, so the attempt
    got no native score at all. The only other establisher is ``arx_x5_vla_act``, and a
    rejected chunk leaves the channels unset, so a run with no policy connected was
    permanently immobile after a reset — while :meth:`ArxLedger.require`'s message told
    the brain to "run arx_x5_vla_act or arx_x5_reset", a loop with no exit.
    """
    fresh = FakeArxBackend(episode_id="ep-fake-3")

    async def relaunch():
        clock = FakeClock()
        executor = CountingExecutor(fresh, ACTION_SPACE, MODEL_ID, clock=clock)
        await executor.reset(fresh.episode_id)
        return fresh, executor, fresh.episode_id

    _, _, primitives, _ = await make_primitives(exploration=True, relaunch=relaunch)
    await primitives.reset(reason="try a different approach")

    # The three escape hatches and the two moves all work without a `vla_act` first.
    waited = await primitives.wait(steps=2)
    assert waited["success"] is True
    home = await primitives.return_to_start(max_steps=40)
    assert home["success"] is True
    moved = await primitives.move_relative(left={"dz": 0.005}, max_steps=4)
    assert moved["stop_reason"] in ("reached", "stalled", "max_steps")
    gripped = await primitives.set_gripper(arm="left", opening=1.0, steps=2)
    assert gripped["success"] is True

    fresh.terminal_at_step = fresh.step_id + 1
    closed = await primitives.finish(status="success", summary="second attempt", hold=True)
    assert closed["_finish"] is True
    assert closed["native_outcome"] in ("resolved", "pending")


async def test_a_reset_observation_without_a_usable_command_stays_fail_closed():
    """A bad observation must not undo a relaunch that already happened.

    The ledger stays unknown (fail-closed, so nothing moves on a guess) and the result's
    ``notice`` says so, instead of raising out of `reset` and leaving the caller with a
    swapped-out backend it never heard about.
    """
    fresh = FakeArxBackend(episode_id="ep-fake-4")

    async def relaunch():
        clock = FakeClock()
        executor = CountingExecutor(fresh, ACTION_SPACE, MODEL_ID, clock=clock)
        await executor.reset(fresh.episode_id)
        return fresh, executor, fresh.episode_id

    _, _, primitives, _ = await make_primitives(exploration=True, relaunch=relaunch)
    original = fresh.observe

    def broken(*, rgbd: bool = False):
        observation = original(rgbd=rgbd)
        observation.pop("states")
        return observation

    fresh.observe = broken  # type: ignore[method-assign]
    result = await primitives.reset(reason="the observation is broken")
    assert primitives.ledger.gripper_cmd == {"left": None, "right": None}
    assert "actuator ledger is still unknown" in result["notice"]
    with pytest.raises(ArxLedgerUnknown):
        await primitives.wait(steps=1)


async def test_reset_without_a_relaunch_configuration_raises():
    _, _, primitives, _ = await make_primitives(exploration=True)
    with pytest.raises(RuntimeError, match="no relaunch configuration"):
        await primitives.reset(reason="no way back")


# -- 18: the ledger reconstructs from the archive ----------------------------------------------------


def _metadata(episode_id: str) -> dict:
    return {
        "episode_id": episode_id,
        "task": "organize_table",
        "seed": 0,
        "reset": {"epoch": 0, "layout": 0},
        "model": {"id": MODEL_ID},
        "source": {"harness": "oeh-vla-arx-x5"},
        "action_space": {"id": ACTION_SPACE.action_space_id, "dimension": 14},
        "data_kind": "simulation",
        **archive_metadata_extra(
            exploration=True,
            native_step_limit_task=1000,
            native_step_limit_override=2000,
            attempt=2,
        ),
    }


async def test_the_runtime_ledger_is_reconstructible_from_the_archive(tmp_path: Path):
    backend, _, primitives, _ = await make_primitives(
        joints=ZERO, proposal_delta=0.1, uniform_decay=0.01
    )
    root = tmp_path / "episode"
    writer = EpisodeWriter(root, _metadata(backend.episode_id))
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    cameras = {name: image for name in CAMERAS}
    stamp = time.time_ns()
    writer.append_observation(
        observation_seq=0, state=np.zeros(14, np.float32), cameras=cameras, timestamp_ns=stamp
    )
    # The real writer, not a stand-in: `append_event` refuses NaN/Infinity and any
    # value it cannot own as JSON, so this is where a numpy scalar in a result dict
    # would surface.
    primitives.writer = writer
    await primitives.move_relative(left={"dz": 0.05}, speed=0.25, max_steps=3)
    assert len(backend.executed_rows) == 3
    for index, (proposed, executed) in enumerate(
        zip(backend.proposals, backend.executed_rows, strict=True)
    ):
        post = index + 1
        writer.append_observation(
            observation_seq=post,
            state=np.asarray(executed, np.float32),
            cameras=cameras,
            timestamp_ns=stamp + 2 * post,
        )
        writer.append_transition(
            pre_seq=index,
            post_seq=post,
            # The RAW server proposal, not the interpolated vector: that is what makes
            # the transform auditable rather than merely declared.
            proposed_action=np.asarray(proposed, np.float32),
            executed_action=np.asarray(executed, np.float32),
            timestamp_ns=stamp + 2 * post - 1,
            proposal_id=None,
            action_index=None,
            metadata={
                "action_transform": (
                    "speed 0.25 joint interpolation q+(q*-q)*speed; "
                    "gripper channels 6/13 passthrough"
                )
            },
        )
    report = writer.finalize(
        native_outcome={"success": False, "provenance": "offline fixture"}
    )
    assert report["status"] == "completed"
    assert report["training_eligible"] is False
    assert report["counts"]["events"] == 1

    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["metadata"]["mode"] == "exploration_only"
    assert manifest["metadata"]["native_step_limit_override"] == 2000
    assert manifest["metadata"]["native_step_limit_task"] == 1000
    assert validate_episode(root)["training_eligible"] is False

    replay = ArxLedger()
    for line in (root / "records.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["type"] != "transition" or record["executed_action"] is None:
            continue
        executed = load_array(root, record["executed_action"])
        replay.note([{"executed_action": executed}])
    assert replay.gripper_cmd == primitives.ledger.gripper_cmd


# -- parameter validation -------------------------------------------------------------------------------


async def test_parameters_are_validated_in_the_body_not_only_by_the_kernel_schema():
    _, _, primitives, _ = await make_primitives()
    with pytest.raises(ValueError, match="left and/or right"):
        await primitives.move_eef()
    with pytest.raises(ValueError):
        await primitives.move_relative(left={"dz": 0.01}, speed=5.0)
    with pytest.raises(ValueError):
        await primitives.move_relative(left={"dz": 0.01}, max_steps=0)
    with pytest.raises(ValueError):
        await primitives.set_gripper(arm="middle", opening=1.0)
    with pytest.raises(ValueError):
        await primitives.wait(steps=61)
    with pytest.raises(ValueError):
        await primitives.return_to_start(arms=["third"])
    with pytest.raises(ValueError):
        await primitives.finish(status="maybe", summary="x")
    with pytest.raises(ValueError, match="object of target fields"):
        await primitives.move_relative(left=[0.0, 0.0, 0.01])


async def test_relative_rotation_offsets_premultiply_in_the_world_frame():
    _, _, primitives, _ = await make_primitives()
    current = primitives.eef_state()["left"]
    target = primitives._relative_target({"dyaw_deg": 90.0}, current, "left")
    assert target["quaternion_wxyz"][0] == pytest.approx(np.cos(np.pi / 4))
    assert target["quaternion_wxyz"][3] == pytest.approx(np.sin(np.pi / 4))
    shifted = primitives._relative_target({"dx": 0.1, "dz": -0.05}, current, "left")
    assert shifted["position"][0] == pytest.approx(current["position"][0] + 0.1)
    assert shifted["position"][2] == pytest.approx(current["position"][2] - 0.05)


async def test_primitive_results_carry_a_json_clean_ledger_block():
    _, _, primitives, _ = await make_primitives()
    result = await primitives.move_relative(left={"dz": 0.01})
    block = result["ledger"]
    assert set(block) == {
        "episode_id", "primitive", "outcome", "stop_reason", "executed_steps",
        "gripper_cmd", "gripper_measured", "holding", "native_step", "native_step_limit",
        "native_steps_remaining", "native_terminal", "native_success", "arms_home", "eef",
    }
    json.dumps(block, allow_nan=False)
    assert block["native_step_limit"] == 1000
    assert block["arms_home"] is True


async def test_one_trajectory_event_is_written_per_primitive():
    class Recorder:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict]] = []

        def append_event(self, *, event_type, payload, timestamp_ns):
            self.events.append((event_type, payload))
            return len(self.events) - 1

    recorder = Recorder()
    backend, _, primitives, _ = await make_primitives(writer=recorder)
    await primitives.move_relative(left={"dz": 0.02})
    assert backend.steps >= 1
    assert [kind for kind, _ in recorder.events] == ["primitive_result"]
    assert recorder.events[0][1]["primitive"] == "move_relative"


async def test_the_primitives_and_the_executor_share_one_clock():
    clock = FakeClock()
    backend = FakeArxBackend()
    executor = CountingExecutor(backend, ACTION_SPACE, MODEL_ID, clock=clock)
    await executor.reset(backend.episode_id)
    primitives = ArxPrimitives(
        backend, executor, model_id=MODEL_ID, episode_id=backend.episode_id, clock=clock
    )
    primitives.observe()
    primitives.capture_start_poses()
    primitives.ledger.gripper_cmd = {arm: 1.0 for arm in ARMS}
    await primitives.wait(steps=2)
    chunk = executor.chunks[-1]
    assert chunk.deadline_monotonic_s == pytest.approx(clock() + primitives.per_step_budget_s)


async def test_the_exempt_capabilities_refuse_post_terminal_motion():
    """Contract §4.3: no distiller drives an FSM edge on native termination, and
    `rule-step-reserve` exempts wait/return_to_start so the arms can still get home.
    The body is therefore the thing that refuses motion after the episode has ended.
    """
    from oeh_vla.arx_ledger import ArxEpisodeTerminal

    backend, _, primitives, _ = await make_primitives(terminal_at_step=1)
    moved = await primitives.move_relative(left={"dz": 0.05})
    assert moved["stop_reason"] == "episode_terminal"
    assert primitives.native_terminal is True

    with pytest.raises(ArxEpisodeTerminal):
        await primitives.wait(steps=2)
    with pytest.raises(ArxEpisodeTerminal):
        await primitives.return_to_start()
    assert backend.steps == 1

    # ... but `finish` stays reachable, which is the only way the run gets scored.
    finished = await primitives.finish(status="failure", summary="episode ran out")
    assert finished["_finish"] is True
    assert backend.finish_calls == ["terminal"]
