"""The actuator ledger, and the command-vs-measurement distinction it exists to keep."""

from __future__ import annotations

import math

import numpy as np
import pytest

from oeh_vla.arx_ledger import (
    ARMS,
    ArxLedger,
    ArxLedgerUnknown,
    archive_metadata_extra,
    arms_home,
    commanded_state,
    distance_to_start,
    eef_pose,
    holding,
    pose_error,
    q_angle,
    q_mul,
    q_unit,
    rotvec_to_q,
    step_limit_override_record,
)


def receipt(opening: float, *, joints: float = 0.0) -> dict:
    row = [joints] * 6 + [opening] + [joints] * 6 + [opening]
    return {"executed_action": row, "obs": {"states": row}, "step_id": 1}


def observation(*, measured: dict | None, commanded: float = 0.0) -> dict:
    states = [0.0] * 6 + [commanded] + [0.0] * 6 + [commanded]
    obs = {
        "states": states,
        "eef_positions": [[0.1, 0.2, 0.3], [0.1, -0.2, 0.3]],
        "eef_quaternions_wxyz": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    }
    if measured is not None:
        obs["measured_gripper_openings"] = measured
    return obs


# -- 1/2: note reads executed_action, never an observation -------------------------------


def test_note_reads_executed_action_and_round_trips_float32():
    ledger = ArxLedger()
    ledger.note([receipt(0.3)])
    assert ledger.gripper_cmd == {
        "left": float(np.float32(0.3)),
        "right": float(np.float32(0.3)),
    }


def test_note_prefers_the_last_row_and_ignores_observations():
    ledger = ArxLedger()
    # `obs.states` says the fingers are apart (a held object's width); the command is 0.
    rows = [receipt(0.8), {"executed_action": [0.0] * 6 + [0.0] + [0.0] * 6 + [0.0],
                           "obs": {"states": [0.0] * 6 + [0.71] + [0.0] * 6 + [0.71]}}]
    ledger.note(rows)
    assert ledger.gripper_cmd == {"left": 0.0, "right": 0.0}


def test_note_of_empty_short_and_none_rows_is_a_no_op():
    ledger = ArxLedger()
    ledger.note([])
    ledger.note(None)
    assert ledger.gripper_cmd == {"left": None, "right": None}
    ledger.note([{"executed_action": None}])
    assert ledger.gripper_cmd == {"left": None, "right": None}
    ledger.note([{"executed_action": [0.0, 1.0, 2.0]}])
    assert ledger.gripper_cmd == {"left": None, "right": None}


def test_note_clips_into_the_normalised_range():
    ledger = ArxLedger()
    ledger.note([{"executed_action": [0.0] * 6 + [1.7] + [0.0] * 6 + [-0.4]}])
    assert ledger.gripper_cmd == {"left": 1.0, "right": 0.0}


# -- 3: require names the missing channel ------------------------------------------------


def test_require_names_the_missing_arm():
    ledger = ArxLedger()
    with pytest.raises(ArxLedgerUnknown) as captured:
        ledger.require("left", "right")
    assert "gripper_cmd.left" in str(captured.value)

    ledger.gripper_cmd["right"] = 0.4
    with pytest.raises(ArxLedgerUnknown) as captured:
        ledger.require("left", "right")
    assert "gripper_cmd.left" in str(captured.value)
    assert ledger.require("right") == {"right": 0.4}


def test_clear_forgets_commands_and_start_poses_but_not_the_attempt():
    ledger = ArxLedger()
    ledger.note([receipt(0.5)])
    ledger.start_poses = {"left": {}, "right": {}}
    ledger.attempt = 3
    ledger.clear()
    assert ledger.gripper_cmd == {"left": None, "right": None}
    assert ledger.start_poses is None
    assert ledger.attempt == 3


# -- 4/5: the hold predicate, and the lesson it encodes ----------------------------------


def test_holding_is_three_valued():
    assert holding(None, 0.71) is None
    assert holding(0.0, None) is None
    assert holding(0.0, 0.71) is True
    assert holding(1.0, 0.99) is False
    assert holding(0.0, 0.01) is False  # commanded shut, fingers shut: an empty grasp
    assert holding(0.0, float("nan")) is None
    assert holding(float("inf"), 0.71) is None


def test_measured_openings_not_states_decide_a_hold():
    """Design §1.1, pinned so nobody re-wires it.

    ``states[6]`` is ``control_manager.prev_control`` — the COMMAND, preserved for
    policy parity (``sim_server.py`` records exactly that). Feeding it to
    :func:`holding` as the second argument compares the command with itself, so a real
    grasp (command 0.0, fingers held apart at the object's 0.71 width) reports ``False``
    and every rule that reads ``holding`` decides the robot is carrying nothing.
    """
    command = 0.0
    states_slot_six = commanded_state(observation(measured={"left": 0.71, "right": 0.71},
                                                  commanded=command), "left")
    assert states_slot_six == command
    assert holding(command, states_slot_six) is False

    measured = eef_pose(
        observation(measured={"left": 0.71, "right": 0.71}, commanded=command), "left"
    )["gripper_opening"]
    assert measured == 0.71
    assert holding(command, measured) is True


# -- 6: eef_pose refuses to guess --------------------------------------------------------


def test_eef_pose_raises_without_measured_gripper_openings():
    with pytest.raises(ArxLedgerUnknown) as captured:
        eef_pose(observation(measured=None), "left")
    assert "measured_gripper_openings" in str(captured.value)


def test_eef_pose_reads_position_and_attitude():
    pose = eef_pose(observation(measured={"left": 0.5, "right": 0.5}), "right")
    assert pose["position"] == [0.1, -0.2, 0.3]
    assert pose["quaternion_wxyz"] == [1.0, 0.0, 0.0, 0.0]
    assert pose["gripper_opening"] == 0.5


# -- rotation helpers (contract §8, no scipy) --------------------------------------------


def test_quaternion_helpers_match_the_contract():
    assert rotvec_to_q([0.0, 0.0, 0.0]) == [1.0, 0.0, 0.0, 0.0]
    quarter = rotvec_to_q([0.0, 0.0, math.pi / 2])
    assert quarter[0] == pytest.approx(math.cos(math.pi / 4))
    assert quarter[3] == pytest.approx(math.sin(math.pi / 4))
    assert q_angle(quarter, [1.0, 0.0, 0.0, 0.0]) == pytest.approx(math.pi / 2)
    # Composition: two quarter turns about z is a half turn.
    half = q_mul(quarter, quarter)
    assert q_angle(half, [1.0, 0.0, 0.0, 0.0]) == pytest.approx(math.pi)
    assert q_angle([1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert sum(x * x for x in q_unit([0.0, 3.0, 0.0, 0.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        q_unit([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        q_unit([float("nan"), 0.0, 0.0, 1.0])


def test_pose_error_and_distance_to_start():
    current = {"position": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    target = {"position": [0.0, 0.0, 0.3], "quaternion_wxyz": rotvec_to_q([0.0, 0.0, 0.2])}
    dp, dr = pose_error(current, target)
    assert dp == pytest.approx(0.3)
    assert dr == pytest.approx(0.2)
    distance = distance_to_start(current, target)
    assert distance["max_axis_m"] == pytest.approx(0.3)
    assert distance["rotation_deg"] == pytest.approx(math.degrees(0.2))


def test_arms_home_uses_a_per_axis_maximum():
    start = {arm: {"position": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
             for arm in ARMS}
    near = {arm: {"position": [0.1, 0.1, 0.1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
            for arm in ARMS}
    # L2 of [0.1, 0.1, 0.1] is 0.173 > 0.15; the per-axis maximum is 0.1 and passes,
    # which is what the native `all_robot_back_to_origin` predicate does.
    assert arms_home(near, start) is True
    far = dict(near)
    far["left"] = {"position": [0.2, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    assert arms_home(far, start) is False
    turned = dict(near)
    turned["right"] = {"position": [0.0, 0.0, 0.0],
                       "quaternion_wxyz": rotvec_to_q([0.0, 0.0, math.radians(30)])}
    assert arms_home(turned, start) is False
    assert arms_home(near, None) is None
    assert arms_home(None, start) is None
    assert arms_home({"left": near["left"]}, start) is None


# -- 7: archive metadata shapes -----------------------------------------------------------


def test_archive_metadata_extra_shape():
    extra = archive_metadata_extra(
        exploration=True, native_step_limit_task=1000, native_step_limit_override=2000, attempt=2
    )
    assert extra == {
        "mode": "exploration_only",
        "native_step_limit_task": 1000,
        "native_step_limit_override": 2000,
        "attempt": 2,
        "training_eligible": False,
    }
    strict = archive_metadata_extra(
        exploration=False, native_step_limit_task=1000, native_step_limit_override=None, attempt=1
    )
    assert strict["mode"] == "evaluation"
    assert strict["native_step_limit_override"] is None
    assert strict["training_eligible"] is False
    with pytest.raises(ValueError):
        archive_metadata_extra(
            exploration=True,
            native_step_limit_task=1000,
            native_step_limit_override=500,
            attempt=1,
        )


def test_step_limit_override_record_shape():
    record = step_limit_override_record("organize_table", 1000, 2000)
    assert record == {
        "task": "organize_table",
        "native_step_limit": 1000,
        "override": 2000,
        "mode": "exploration_only",
        "note": "not a benchmark-valid episode budget",
    }
    assert step_limit_override_record("organize_table", 1000, None)["override"] is None


def test_snapshot_carries_the_episode_identity():
    ledger = ArxLedger()
    ledger.episode_id = "ep-7"
    ledger.attempt = 2
    ledger.note([receipt(0.25)])
    snapshot = ledger.snapshot()
    assert snapshot["episode_id"] == "ep-7"
    assert snapshot["attempt"] == 2
    assert snapshot["gripper_cmd"]["left"] == pytest.approx(0.25)
