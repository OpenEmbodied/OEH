"""single_arm_eef: OSC scale freeze, raw EEF10 synthesis and closed-loop primitive math."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.contracts import digest, file_digest
from oeh_policy.escalation import Escalation
from oeh_policy.libero_boundary import BENCHMARKS, load_official_conversion
from oeh_policy.libero_runtime import LiberoBackend, LiberoContract
from oeh_policy.osc_controller import OscScale, freeze_osc_controller, locate, read_osc_pose
from oeh_policy.single_arm import SingleArmMethod, matrix_rotvec, raw_eef10, rotvec_matrix

from libero_fixtures import FIXTURE, Plant, mirror_convert

# XPolicyLab fa431ec's OpenWAM checkout: OEH_TEST_OPENWAM_ROOT (OPENWAM_SOURCE_ROOT is the older name). No default
# path: one developer's own path made these tests run on one machine and skip on every other (first CI, 2026-09-29).
SOURCE = Path(os.environ.get("OEH_TEST_OPENWAM_ROOT") or os.environ.get("OPENWAM_SOURCE_ROOT") or "/nonexistent")


def config():
    return {"primitives": {"chunk_rows": 32, "bounds_frame": "home_anchored_base_axes",
                           "workspace_bounds_m": [[-.5, .5], [-.5, .5], [-.5, .5]], "bounds_source": "fixture"},
            "osc_controller": read_osc_pose(FIXTURE),
            "native": {"settle_action": [0, 0, 0, 0, 0, 0, -1]}}


def method():
    return SingleArmMethod(config(), LiberoBackend(None, mirror_convert))


def intent(mode, steps, phase="grasp", **extra):
    return {"observation_id": "current", "mode": mode, "phase": phase, "target": "bowl",
            "execute_steps": steps, **extra}


def run(rows, plant):
    executed = []
    for index in range(rows.total):
        row = rows[0] if index == 0 else rows.follow(plant.eef10())
        assert np.all(np.abs(row) <= 1)
        executed.append(row)
        plant.step(row)
    return executed


def test_freeze_reads_hashes_and_records_the_osc_scale(robosuite_python):
    frozen = freeze_osc_controller({"python": str(robosuite_python)})
    assert frozen["output_max"] == [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]
    assert frozen["output_min"] == [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5]
    assert frozen["input_max"] == 1 and frozen["input_min"] == -1 and frozen["control_delta"] is True
    assert frozen["sha256"] == file_digest(FIXTURE) and frozen["robosuite_version"] == "1.4.0"
    assert frozen["path"].endswith("robosuite/controllers/config/osc_pose.json")
    assert frozen["python"] == str(robosuite_python)


def test_osc_freeze_fails_closed(tmp_path, robosuite_python):
    missing = tmp_path / "missing-python"
    missing.write_text("#!/bin/sh\necho '" + json.dumps({"package": str(tmp_path / "empty"), "version": "1.4.0"}) + "'\n")
    missing.chmod(0o755)
    with pytest.raises(ValueError, match="missing"):
        freeze_osc_controller({"python": str(missing)})
    other = tmp_path / "other-python"
    other.write_text(robosuite_python.read_text().replace("1.4.0", "1.5.1"))
    other.chmod(0o755)
    with pytest.raises(ValueError, match="pinned 1.4.0"):
        freeze_osc_controller({"python": str(other)})
    for block in ({}, {"python": "python3"}, {"python": str(tmp_path / "no-such-python")}):
        with pytest.raises(ValueError):
            freeze_osc_controller(block)
    # The test interpreter has no robosuite: the real locator fails instead of guessing.
    with pytest.raises(ValueError, match="cannot locate robosuite"):
        freeze_osc_controller({"python": sys.executable})
    bad = tmp_path / "osc_pose.json"
    bad.write_text(json.dumps({**json.loads(FIXTURE.read_text()), "control_delta": False}))
    with pytest.raises(ValueError, match="delta controller"):
        read_osc_pose(bad)


def test_locator_reads_path_and_version_without_importing_robosuite(tmp_path, monkeypatch):
    site = tmp_path / "site"
    (site / "robosuite").mkdir(parents=True)
    (site / "robosuite/__init__.py").write_text("raise RuntimeError('robosuite must not be imported')\n")
    (site / "robosuite-1.4.0.dist-info").mkdir()
    (site / "robosuite-1.4.0.dist-info/METADATA").write_text("Metadata-Version: 2.1\nName: robosuite\nVersion: 1.4.0\n")
    monkeypatch.setenv("PYTHONPATH", str(site))
    found = locate(sys.executable)
    assert found == {"package": str(site / "robosuite"), "version": "1.4.0"}


def test_osc_scale_is_robosuite_scale_action_and_its_inverse():
    scale = OscScale(read_osc_pose(FIXTURE))
    np.testing.assert_allclose(scale.to_physical([1, 0, -.5, -1, 0, .5]), [.05, 0, -.025, -.5, 0, .25])
    np.testing.assert_allclose(scale.to_native([.05, 0, -.025, -.5, 0, .25]), [1, 0, -.5, -1, 0, .5])
    np.testing.assert_allclose(scale.to_native([.2, -.2, 0, 2, 0, 0]), [1, -1, 0, 1, 0, 0])  # clipped to the input range


@pytest.mark.parametrize("row", [[.1, -.2, .3, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, 1], [.4, 0, -.1, .02, -.03, .01, -.97],
                                 [0, 0, 0, .9, -.8, .7, 1]])
def test_synthesized_raw_eef10_reproduces_the_row_through_the_released_conversion(row):
    raw = raw_eef10(row)
    np.testing.assert_allclose(mirror_convert(raw), row, atol=2e-6)
    assert raw[9] == np.float32(-row[6])
    if not any(row[3:6]):
        assert raw[3:9] == [1, 0, 0, 0, 1, 0] and mirror_convert(raw).tolist() == np.float32(row).tolist()


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_primitive_rows_round_trip_the_pinned_conversion(benchmark, monkeypatch):
    path = SOURCE / "benchmarks" / BENCHMARKS[benchmark] / "openwam2libero_interface.py"
    if not path.is_file():
        pytest.skip("pinned OpenWAM client not available (set OEH_TEST_OPENWAM_ROOT)")
    monkeypatch.syspath_prepend(str(SOURCE))
    convert = load_official_conversion(SOURCE, benchmark, file_digest(path))
    rng = np.random.default_rng(7)
    for raw in rng.uniform(-1, 1, size=(64, 10)).astype(np.float32):
        assert convert(raw).tolist() == mirror_convert(raw).tolist()
    backend = LiberoBackend(None, convert)
    for row in ([.1, -.2, .3, 0, 0, 0, -1], [.4, 0, -.1, .02, -.03, .01, -.97], [0, 0, 0, .9, -.8, .7, 1]):
        admitted = backend.encode(row)
        np.testing.assert_allclose(admitted, row, atol=2e-6)
        assert digest(convert(np.asarray(backend.raw_for(admitted), dtype=np.float32)).tolist()) == digest(admitted)


def test_move_relative_tracks_a_bounded_reference_through_the_lagging_controller():
    arm = method()
    plant = Plant([.1, .2, 1.0], rotvec_matrix([0, .3, 0]), lag=.35)
    arm.seed(plant.eef10())
    delta = np.array([.02, -.01, .015])
    rows = arm.primitives(intent("move_relative", 24, delta_xyz=delta.tolist()), plant.eef10())
    assert len(rows) == 1 and rows.total == 24
    start, start_r = plant.p.copy(), plant.r.copy()
    executed = run(rows, plant)
    horizon = int(np.ceil(np.linalg.norm(delta) / .005))
    for index, goal in enumerate(plant.goals, start=1):
        # Each row sets the OSC goal on the reference, which advances at most 5 mm per row.
        np.testing.assert_allclose(goal, start + min(1, index / horizon) * delta, atol=2e-6)
    assert np.linalg.norm(plant.p - (start + delta)) < 1e-3
    assert np.linalg.norm(matrix_rotvec(plant.r @ start_r.T)) < 1e-3  # wrist orientation held
    assert all(row[6] == -1.0 for row in executed)  # previous native command held


def test_rows_stay_within_the_unit_command_even_when_the_arm_does_not_follow():
    arm = method()
    plant = Plant([0, 0, 1.0], lag=0)  # a blocked arm: tracking error grows every row
    arm.seed(plant.eef10())
    plant.p = plant.p + np.array([.3, 0, 0])
    executed = run(arm.primitives(intent("home", 32, phase="home"), plant.eef10()), plant)
    assert max(abs(row[0]) for row in executed) == 1.0  # clipped, never beyond the official range
    assert all(np.all(np.abs(row) <= 1) for row in executed)


def test_home_converges_to_the_first_seen_pose_and_is_bounded_per_call():
    arm = method()
    home = Plant([.05, -.1, 1.1], rotvec_matrix([0, 0, .2]))
    arm.seed(home.eef10())
    plant = Plant(home.p + [.08, -.06, .05], rotvec_matrix([0, 0, .3]) @ home.r, lag=.5)
    run(arm.primitives(intent("home", 32, phase="home"), plant.eef10()), plant)
    assert np.linalg.norm(plant.p - home.p) < 1e-3
    assert np.linalg.norm(matrix_rotvec(plant.r @ home.r.T)) < 1e-3
    far = Plant(home.p + [.3, 0, 0], home.r, lag=.5)
    run(arm.primitives(intent("home", 32, phase="home"), far.eef10()), far)
    # One call moves the reference at most 32 x 5 mm toward home: bounded, not a jump.
    assert np.linalg.norm(far.goals[-1] - (home.p + [.3 - .16, 0, 0])) < 1e-5
    arm.acknowledged([0, 0, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match="open the gripper"):
        arm.primitives(intent("home", 4, phase="home"), far.eef10())


def test_gripper_uses_the_native_sign_and_the_ledger_holds_exact_commands():
    arm = method()
    plant = Plant([0, 0, 1.0])
    arm.seed(plant.eef10())
    assert arm.gripper_command == -1.0  # frozen settle action: the previous native command
    executed = run(arm.primitives(intent("gripper", 10, gripper_command=1), plant.eef10()), plant)
    assert all(row[6] == 1.0 for row in executed)
    assert np.linalg.norm(plant.p - [0, 0, 1.0]) < 1e-6
    for bad in (.5, 0, True, 2):
        with pytest.raises(ValueError):
            arm.primitives(intent("gripper", 10, gripper_command=bad), plant.eef10())
    arm.acknowledged([.1, 0, 0, 0, 0, 0, -.97])  # a VLA row: the ledger stores its native value
    assert all(row[6] == np.float32(-.97) for row in run(arm.primitives(intent("wait", 3), plant.eef10()), plant))


def test_intent_rules_row_cap_and_workspace_gate():
    arm = method()
    plant = Plant([0, 0, 1.0])
    arm.seed(plant.eef10())
    state = plant.eef10()
    arm.check_intent(intent("vla", 4, subgoal="lift the bowl"))  # still one official VLA row
    for bad in (intent("wait", 33), intent("vla", 33, subgoal="lift"), intent("wait", 2, arm="left"),
                intent("move_relative", 4, delta_xyz=[.04, 0, 0]), intent("wait", 2, phase="carry"),
                intent("move_relative", 4, delta_xyz=[float("nan"), 0, 0])):
        with pytest.raises(ValueError):
            arm.primitives(bad, state)
    with pytest.raises(ValueError, match="model adapter"):
        arm.primitives(intent("vla", 1, subgoal="lift the bowl"), state)
    rows = arm.primitives(intent("wait", 2), state)
    rows.follow(state)
    with pytest.raises(RuntimeError, match="exhausted"):
        rows.follow(state)
    edge = Plant([.49, 0, 1.0]).eef10()
    with pytest.raises(ValueError, match="workspace"):
        arm.primitives(intent("move_relative", 4, delta_xyz=[.02, 0, 0]), edge)
    arm.primitives(intent("move_relative", 4, delta_xyz=[-.02, 0, 0]), edge)
    outside = Plant([.6, 0, 1.0]).eef10()  # the VLA took the arm out: moving back in is allowed
    arm.primitives(intent("move_relative", 4, delta_xyz=[-.02, 0, 0]), outside)
    with pytest.raises(ValueError, match="workspace"):
        arm.primitives(intent("move_relative", 4, delta_xyz=[.01, 0, 0]), outside)


def test_escalation_runs_on_the_20_hz_libero_clock_with_native_gripper_semantics():
    esc = Escalation({"control_hz": 20, "review_period_s": 15, "cooldown_s": 5, "stall_window_s": 2,
                      "stall_min_travel_m": .01, "stall_gripper_reversals": 3})
    contract = LiberoContract("libero")
    state = lambda x: [x, 0, 1, 1, 0, 0, 0, 1, 0, 1]
    for step in range(299):
        # A VLA's continuous gripper output jitters but keeps its sign: no oscillation.
        esc.observe(step, *contract.motion_features(state(step * .001), [0, 0, 0, 0, 0, 0, -.9 - .05 * (step % 2)]))
    assert esc.window == 40 and esc.decide(299) == (None, None)
    assert esc.decide(300) == ("periodic_review", None)  # 15 s of simulated time
    esc.escalated(300)
    for step in range(300, 340):
        esc.observe(step, *contract.motion_features(state(step * .001), [0, 0, 0, 0, 0, 0, 1 if (step // 5) % 2 else -1]))
    assert esc.decide(340) == ("stall_gripper_oscillation", None)
    esc.escalated(340)
    for step in range(340, 380):
        esc.observe(step, *contract.motion_features(state(.5), [0, 0, 0, 0, 0, 0, -1]))
    assert esc.decide(380) == ("stall_no_motion", None)  # 40 steps = 2 s without 1 cm of travel


def test_slow_payload_carries_only_policy_data_and_the_subgoal_lasts_until_escalation():
    contract = LiberoContract("libero-plus")
    assert contract.benchmark == "libero_plus"
    contract.hybrid = True
    arm = method()
    image = "aW1hZ2U="
    observation = contract.project_observation({"images": {"head_camera": image, "left_wrist_camera": image},
                                                "prompt": "put the bowl on the plate", "state": [0] * 10,
                                                "success": True, "reward": 1.0, "layout_id": "hidden"})
    runtime = SimpleNamespace(observation=observation, method=arm, observation_id="obs-1",
                              gate=SimpleNamespace(step=7), previous_receipt={"executed_steps": 3})
    payload = contract.camera_payload(runtime)
    assert set(payload) == {"observation_id", "observation_seq", "epoch", "task_instruction", "robot_state",
                            "phase", "target", "images", "previous_receipt"}
    assert [image["camera"] for image in payload["images"]] == ["agentview", "eye_in_hand"]
    assert payload["robot_state"] == {"achieved_eef10": [0.0] * 10, "gripper_command": [-1.0]}
    assert "success" not in json.dumps(payload) and "hidden" not in json.dumps(payload)
    assert contract.model_observation(runtime, observation) is observation
    model_input = contract.subgoal_observation(runtime, "lift the bowl")
    assert model_input["prompt"] == "lift the bowl" and observation["prompt"] == "put the bowl on the plate"
    assert contract.model_observation(runtime, observation)["prompt"] == "lift the bowl"
    assert contract.camera_payload(runtime)["subgoal"] == "lift the bowl"
    assert contract.camera_payload(runtime)["task_instruction"] == "put the bowl on the plate"
    contract.escalated(runtime)
    assert contract.model_observation(runtime, observation)["prompt"] == "put the bowl on the plate"
