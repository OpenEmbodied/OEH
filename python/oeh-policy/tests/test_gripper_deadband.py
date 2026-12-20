"""Gripper-oscillation stalls count flips of the binarized gripper command (reviewer M6).

OpenWAM's RoboDojo gripper output is continuous in [0, 1] unless the checkpoint declares binary command dims,
so small jitter used to produce three "reversals" in almost every 2 s window. The contract binarizes at 0.5
(1 open, 0 closed); only open/closed flips count.
"""
import numpy as np
import pytest

from oeh_policy.escalation import Escalation
from oeh_policy.runtime import RoboDojoContract

CFG = {"control_hz": 25, "review_period_s": 15, "cooldown_s": 5, "stall_window_s": 2,
       "stall_min_travel_m": 0.01, "stall_gripper_reversals": 3}
POSE = [0.2, 0.1, 0.5, 1, 0, 0, 0]


def run(commands, left=None):
    """Feed one window of executed steps through the RoboDojo contract into the schedule."""
    contract, esc = RoboDojoContract(), Escalation(CFG)
    for step, command in enumerate(commands):
        pose = np.array(POSE, np.float32)
        pose[0] += 0.001 * step  # 5 cm over the window: never a no-motion stall
        action = {"left_ee_pose": pose, "right_ee_pose": np.array(POSE, np.float32),
                  "left_ee_joint_state": np.array([command], np.float32),
                  "right_ee_joint_state": np.array([1.0 if left is None else left], np.float32)}
        esc.observe(step, *contract.motion_features(action, action))
    return esc.decide(len(commands))[0]


def test_continuous_jitter_that_never_crosses_half_is_not_oscillation():
    jitter = [0.9 + (0.05 if step % 2 else -0.05) for step in range(50)]  # 49 direction changes
    assert run(jitter) is None


def test_jitter_around_closed_is_not_oscillation():
    assert run([0.02 * (step % 3) for step in range(50)]) is None


@pytest.mark.parametrize("flips, stalled", [(2, False), (3, True), (5, True)])
def test_open_close_flips_within_the_window_count(flips, stalled):
    commands, state = [], 0.9
    for step in range(50):
        if step in range(10, 10 + 10 * flips, 10):
            state = 0.1 if state > 0.5 else 0.9
        commands.append(state)
    assert run(commands) == ("stall_gripper_oscillation" if stalled else None)


def test_either_arm_can_oscillate():
    assert run([1.0] * 50, left=None) is None
    contract, esc = RoboDojoContract(), Escalation(CFG)
    for step in range(50):
        pose = np.array(POSE, np.float32)
        pose[0] += 0.001 * step
        action = {"left_ee_pose": pose, "right_ee_pose": pose,
                  "left_ee_joint_state": np.array([1.0], np.float32),
                  "right_ee_joint_state": np.array([0.2 if (step // 8) % 2 else 0.8], np.float32)}
        esc.observe(step, *contract.motion_features(action, action))
    assert esc.decide(50)[0] == "stall_gripper_oscillation"


def test_the_contract_binarizes_at_half():
    action = {"left_ee_pose": np.array(POSE), "right_ee_pose": np.array(POSE),
              "left_ee_joint_state": np.array([0.49]), "right_ee_joint_state": np.array([0.51])}
    assert RoboDojoContract().motion_features(action, action)[1] == [0.0, 1.0]


def test_unbinarized_gripper_commands_are_refused():
    with pytest.raises(ValueError, match="binarized"):
        Escalation(CFG).observe(0, [[0, 0, 0], [0, 0, 0]], [0.7, 1.0])
