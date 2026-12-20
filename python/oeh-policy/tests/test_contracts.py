import copy

import numpy as np
import pytest

from oeh_policy.actions import Method, validate_action
from oeh_policy.contracts import encoded, project_observation, validate_config


def intent(mode, phase="grasp", **extra):
    return {"observation_id": "current", "target": "object", "phase": phase,
            "mode": mode, "execute_steps": 2, **extra}


def test_nested_judge_state_and_aliases_cannot_enter_policy(observation):
    value = project_observation(observation)
    assert b"SECRET" not in encoded(value)
    observation["vision"]["cam_head"]["color"][:] = 255
    observation["state"]["left_ee_pose"][:] = 0
    assert value["vision"]["cam_head"]["color"].max() == 0
    assert value["state"]["left_ee_pose"][0] != 0


def test_identity_change_invalidates_configuration(config):
    validate_config(config)
    config["identity_files"][next(iter(config["identity_files"]))] = "0" * 64
    with pytest.raises(ValueError, match="identity mismatch"):
        validate_config(config)


def test_hold_uses_last_executed_command_not_measurement(config, observation):
    method = Method(config)
    state = project_observation(observation)["state"]
    method.seed(state)
    acknowledged = copy.deepcopy(state)
    acknowledged["left_ee_joint_state"][:] = 0
    method.acknowledged(acknowledged)
    state["left_ee_joint_state"][:] = .71  # object width, not a command
    rows = method.primitives(intent("wait"), state)
    assert all(row["left_ee_joint_state"][0] == 0 for row in rows)
    assert all(row["right_ee_joint_state"][0] == pytest.approx(.9) for row in rows)


def test_transport_is_bounded_and_gripper_is_not_scaled(config, observation):
    method = Method(config)
    state = project_observation(observation)["state"]
    method.seed(state)
    rows = method.primitives(intent("move_relative", arm="left", delta_xyz=[.03, 0, 0]), state)
    previous = state["left_ee_pose"]
    for row in rows:
        assert np.linalg.norm(row["left_ee_pose"][:3] - previous[:3]) <= .005001
        np.testing.assert_array_equal(row["left_ee_pose"][3:], previous[3:])
        np.testing.assert_array_equal(row["left_ee_joint_state"], state["left_ee_joint_state"])
        previous = row["left_ee_pose"]
    with pytest.raises(ValueError, match="3 cm"):
        method.primitives(intent("move_relative", arm="left", delta_xyz=[.9, 0, 0]), state)


def test_phase_transition_requires_observation_checkpoint(config):
    method = Method(config)
    with pytest.raises(ValueError, match="checkpoint"):
        method.check_intent(intent("wait", phase="carry"))
    with pytest.raises(ValueError, match="parameters"):
        method.check_intent(intent("wait", opening=0))


@pytest.mark.parametrize("invalid", [float("nan"), 2.0, -1.0])
def test_action_validation_never_silently_clips(config, observation, invalid):
    action = project_observation(observation)["state"]
    action["left_ee_joint_state"][0] = invalid
    with pytest.raises(ValueError):
        validate_action(action, config["action_limits"])
