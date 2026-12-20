"""RoboCasa GR1's review port (oeh_policy.robocasa_gr1_review): the workspace derived from the pinned GR1 model, the
contract and the method (the teacher corrects the two arms; the Fourier hands and the waist follow OpenWAM's rows and
hold their last command in every row a correction builds), the hand readout against the pinned hand models, the
prompt set, the template, the candidate taken through the released client, and review decisions end to end through
the real kernel, one native EEF33 row per official act."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from oeh_policy.action_space import RoboCasaGR1EEF33, quat_matrix
from oeh_policy.evidence import validate_attempt
from oeh_policy.profiles import GR1_EEF33, PLACEHOLDER
from oeh_policy.review import tool_spec, validate_teacher_response
from oeh_policy.robocasa_gr1 import (CONTROL_HZ, OpenWAMBackend, RoboCasaGR1Contract, env_id, required_identity_paths,
                                     review_prompt_paths)
from oeh_policy.robocasa_gr1_bounds import apply_pinned_bounds, derive_bounds
from oeh_policy.robocasa_gr1_review import (HAND_LIMITS, PROPOSAL_FRAME, RoboCasaGR1ReviewMethod,
                                            check_review_workspace, hand_closure, waist_deg)
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import PROMPT_DIR, prompt_dir, prompt_identity, prompt_text, task_context

from test_review_mode import KEY, FakeTeacher, assessment, secret_free

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FIXTURES = Path(__file__).resolve().parents[2] / "oeh-eval/tests/fixtures/robocasa_gr1"
ROBOSUITE, ROBOCASA, OPENWAM = (FIXTURES / "robosuite/robosuite", FIXTURES / "robocasa-gr1-tabletop-tasks",
                                FIXTURES / "OpenWAM")
TASK = "PnPCupToDrawerClose"
INSTRUCTION = "pick the cup from the counter and place it in the drawer, then close the drawer"
CAMERA = "video.ego_view_pad_res256_freq20"
# A synthetic box (the pinned derivation's is in test_the_workspace_is_each_hands_reach_around_the_waist).
WORKSPACE = {"frame": "gr1_robot_base", "quaternion": "wxyz", "left_xyz_bounds": [[-.2, .6], [-.1, .6], [-.4, .5]],
             "right_xyz_bounds": [[-.2, .6], [-.6, .1], [-.4, .5]], "bounds_source": "synthetic fixture"}
IDS = {"observation_id": "o", "candidate_id": "c", "reason": "r"}
needs_kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


def eef33(left=(.3, .2, .1), right=(.3, -.2, .1), left_hand=.1, right_hand=.2, waist=(.05, 0., 0.)) -> np.ndarray:
    """An EEF33 state: both hands' grip sites with the base frame's orientation (rot6d of the identity), each Fourier
    hand's six joints at one value, the waist's yaw, pitch and roll."""
    rot6d = [1., 0., 0., 0., 1., 0.]
    return np.array([*left, *rot6d, *[left_hand] * 6, *right, *rot6d, *[right_hand] * 6, *waist], np.float32)


def chunk(state, rows=4) -> list[np.ndarray]:
    """OpenWAM's rows as the fixtures write them: row k moves the left hand k * 5 mm in x, closes both hands by
    k * 0.02 rad a joint and turns the waist k mrad in yaw, all from ``state``."""
    result = []
    for k in range(1, rows + 1):
        row = np.asarray(state, np.float32).copy()
        row[0] += .005 * k
        row[9:15] += .02 * k
        row[24:30] += .02 * k
        row[30] += .001 * k
        result.append(row)
    return result


def carried(row) -> np.ndarray:
    return np.concatenate([row[9:15], row[24:30], row[30:33]])


def review_config(tmp_path, url="http://127.0.0.1:9/v1", kernel="kernel", **review):
    """The repository's GR1 review template as a synthetic configuration: a 4-row chunk, the synthetic workspace and
    a Responses API teacher whose key lives in a file."""
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir(exist_ok=True)
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    cfg = json.loads((EXAMPLES / "robocasa-gr1-review.template.json").read_text(encoding="utf-8"))
    cfg.pop("identity_paths")
    cfg.update(data_kind="synthetic", kernel=str(kernel), repository=str(REPO), output=str(tmp_path / "attempt"),
               model_id="synthetic-openwam-fixture", checkpoint_sha256="a" * 64, normalization_sha256="b" * 64,
               identity_files={}, max_chunk_steps=4, native_step_limit=40, wall_seconds=60, decision_seconds=5,
               review_workspace=copy.deepcopy(WORKSPACE))
    cfg["robocasa_gr1"].update(expected_checkpoint_sha256="a" * 64, expected_normalization_sha256="b" * 64,
                               tracked_diff_sha256="c" * 64, task=TASK, env_id=env_id(TASK), seed=7)
    cfg["review"] = {"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
                     "task": TASK, "control_hz": CONTROL_HZ,
                     "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                 "base_url": url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                                 "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
                     **review}
    return cfg


def seeded(tmp_path, state=None):
    method = RoboCasaGR1ReviewMethod(RoboCasaGR1Contract().check_policy(review_config(tmp_path)))
    method.seed({"eef33": eef33() if state is None else state})
    return method


def poses_close(row, state, atol=1e-6):
    for arm in ("left", "right"):
        np.testing.assert_allclose(RoboCasaGR1EEF33.poses(row)[arm + "_ee_pose"],
                                   RoboCasaGR1EEF33.poses(state)[arm + "_ee_pose"], atol=atol)


# ---------------------------------------------------------------- the workspace from the pinned GR1 model

def _transform(element) -> np.ndarray:
    """A body's or site's pose in its parent (MuJoCo pos and wxyz quat; the GR1 files use no other orientation)."""
    assert not {"euler", "axisangle", "xyaxes", "zaxis"} & set(element.attrib), element.attrib
    matrix = np.eye(4)
    matrix[:3, :3] = quat_matrix([float(v) for v in element.get("quat", "1 0 0 0").split()])
    matrix[:3, 3] = [float(v) for v in element.get("pos", "0 0 0").split()]
    return matrix


def _rotation(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    return matrix


def _chain(root, tag, name):
    """The elements from ``root``'s first body down to the named element."""
    def walk(element, path):
        for child in element:
            if child.tag == tag and child.get("name") == name:
                return path + [child]
            if child.tag == "body":
                found = walk(child, path + [child])
                if found:
                    return found
        return None
    return walk(root.find("worldbody"), [])


def grip_site_positions(arm: str, samples: int, rng) -> np.ndarray:
    """Forward kinematics written from the pinned XML alone: the robot base to the arm's eef body (every hinge at a
    random angle in its range), then the Fourier hand merged into that body down to its grip site."""
    robot = ET.parse(ROBOSUITE / "models/assets/robots/gr1/robot.xml").getroot()
    hand = ET.parse(ROBOSUITE / f"models/assets/grippers/fourier_{arm}_hand.xml").getroot()
    body_chain = _chain(robot, "body", f"{arm}_eef")[1:]  # from below the base: the base is the frame itself
    site_chain = _chain(hand, "site", "grip_site")
    positions = []
    for _ in range(samples):
        pose = np.eye(4)
        for body in body_chain:
            pose = pose @ _transform(body)
            for joint in body.findall("joint"):
                assert joint.get("type", "hinge") == "hinge" and joint.get("pos", "0 0 0") == "0 0 0"
                low, high = (float(v) for v in joint.get("range", f"{-math.pi} {math.pi}").split())
                pose = pose @ _rotation([float(v) for v in joint.get("axis", "0 0 1").split()],
                                        rng.uniform(low, high))
        for element in site_chain:
            assert not element.findall("joint")
            pose = pose @ _transform(element)
        positions.append(pose[:3, 3])
    return np.asarray(positions)


def test_the_workspace_is_each_hands_reach_around_the_waist():
    derived = derive_bounds(ROBOSUITE, ROBOCASA, OPENWAM)
    box = [[-.97, .97], [-.97, .97], [-.963, .976]]
    assert derived["left_xyz_bounds"] == derived["right_xyz_bounds"] == box
    for arm, reach in (("left", .9591172), ("right", .9590464)):
        data = derived["arms"][arm]
        assert data["first_joint"] == "torso_waist_yaw" and data["eef_body"] == f"{arm}_eef"
        np.testing.assert_allclose(data["centre"], [0, 0, .0065], atol=1e-9)
        assert data["reach"] == pytest.approx(reach, abs=1e-6)
        # Independent FK from the same files: every sampled configuration's grip site is within the reach of the
        # waist yaw origin and inside the box.
        positions = grip_site_positions(arm, 4000, np.random.default_rng(3))
        assert np.linalg.norm(positions - data["centre"], axis=1).max() <= data["reach"] + 1e-9
        lows, highs = np.asarray(box).T
        assert np.all(positions >= lows) and np.all(positions <= highs)
    for path in derived["files"]:  # bounds_source names every file with its sha256
        assert f"sha256={hashlib.sha256(path.read_bytes()).hexdigest()}" in derived["bounds_source"]
    assert {path.name for path in derived["files"]} >= {"robot.xml", "fourier_left_hand.xml", "fourier_right_hand.xml",
                                                        "gr1_kinematics.py", "gr1_robot.py"}


def test_another_robosuite_or_kinematics_is_not_this_derivations(tmp_path):
    for tree, name, old, new in (("robosuite", "__init__.py", '__version__ = "1.5.1"', '__version__ = "1.5.2"'),
                                 ("openwam", "openwam/dataloader/utils/gr1_kinematics.py", "base_from_world = base_rot.T",
                                  "base_from_world = base_rot")):
        roots = {"robosuite": tmp_path / tree / "robosuite", "robocasa": ROBOCASA, "openwam": tmp_path / tree / "OpenWAM"}
        source = ROBOSUITE if tree == "robosuite" else OPENWAM
        shutil.copytree(source, roots[tree])
        path = roots[tree] / name
        assert old in path.read_text()
        path.write_text(path.read_text().replace(old, new))
        with pytest.raises(ValueError):
            derive_bounds(roots["robosuite"] if tree == "robosuite" else ROBOSUITE, ROBOCASA,
                          roots["openwam"] if tree == "openwam" else OPENWAM)


def test_the_template_bounds_are_derived_never_typed():
    template = json.loads((EXAMPLES / "robocasa-gr1-review.template.json").read_text(encoding="utf-8"))
    template["robocasa_gr1"].update(root=str(ROBOCASA), robosuite_root=str(ROBOSUITE), openwam_root=str(OPENWAM))
    typed = copy.deepcopy(template)
    files = apply_pinned_bounds(template)
    derived = derive_bounds(ROBOSUITE, ROBOCASA, OPENWAM)
    assert files == derived["files"]
    assert {key: template["review_workspace"][key] for key in ("left_xyz_bounds", "right_xyz_bounds",
                                                               "bounds_source")} == \
        {key: derived[key] for key in ("left_xyz_bounds", "right_xyz_bounds", "bounds_source")}
    typed["review_workspace"]["left_xyz_bounds"] = [[-1, 1], [-1, 1], [-1, 1]]
    with pytest.raises(ValueError, match="differs from the pinned derivation"):
        apply_pinned_bounds(typed)
    typed["review_workspace"]["frame"] = "world"
    with pytest.raises(ValueError, match="gr1_robot_base"):
        apply_pinned_bounds(typed)


def test_the_review_workspace_is_a_frozen_box_in_the_robot_base_frame():
    assert check_review_workspace(WORKSPACE)["left_xyz_bounds"] == WORKSPACE["left_xyz_bounds"]
    for change in ({"left_xyz_bounds": PLACEHOLDER}, {"bounds_source": f"{PLACEHOLDER}: derive"},
                   {"bounds_source": " "}, {"frame": "robotwin_world"}, {"quaternion": "xyzw"},
                   {"right_xyz_bounds": [[1, 0], [-1, 1], [-1, 1]]}, {"extra": True}):
        with pytest.raises(ValueError):
            check_review_workspace({**WORKSPACE, **change})
    with pytest.raises(ValueError, match="review_workspace"):
        check_review_workspace(None)


# ---------------------------------------------------------------- the hands as the pinned models move them

def test_the_hand_readout_follows_the_pinned_hand_models():
    """The released state lists each hand's six values as robocasa reads them (unformat_gripper_space's pick of the
    hand XML's joints, reversed), and the command lists them as robosuite's format_action spreads them over the
    actuators: value i of the state is a joint value i of the command drives, and the closure's limits are those
    joints' ranges (the four fingers' intermediate joints, the thumb's pitch; the thumb's rotation is left out)."""
    hands = (ROBOSUITE / "models/grippers/fourier_hands.py").read_text(encoding="utf-8")
    spread = [json.loads(match) for match in re.findall(r"indices = np\.array\((\[[\d, ]+\])\)", hands)]
    assert spread == [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]] * 2  # left and right
    robots = (ROBOCASA / "robocasa/models/robots/__init__.py").read_text(encoding="utf-8")
    pick = json.loads(re.search(r"isinstance\(gripper, FourierRightHand\):\n\s+action = formatted_action\[(\[[\d, ]+\])\]",
                                robots).group(1))
    assert pick == [0, 1, 4, 6, 8, 10] and "unformat_gripper_space(gripper, qpos_values)[::-1]" in robots
    for arm in ("left", "right"):
        root = ET.parse(ROBOSUITE / f"models/assets/grippers/fourier_{arm}_hand.xml").getroot()
        joints = list(root.find("worldbody").iter("joint"))  # the XML's joint order (robosuite's qpos order)
        ranges = {joint.get("name"): [float(v) for v in joint.get("range").split()] for joint in joints}
        actuators = [item.get("joint") for item in root.find("actuator")]
        state = [joints[index].get("name") for index in pick][::-1]
        prefix = "L" if arm == "left" else "R"
        assert state == [f"{prefix}_{name}_joint" for name in ("pinky_intermediate", "ring_intermediate",
                                                               "middle_intermediate", "index_intermediate",
                                                               "thumb_proximal_pitch", "thumb_proximal_yaw")]
        for value, joint in enumerate(state):
            driven = [actuators[i] for i, source in enumerate(spread[0]) if source == value]
            assert joint in driven, (value, joint, driven)
        assert HAND_LIMITS == tuple(ranges[joint][1] for joint in state[:5])
        assert all(ranges[joint][0] == 0 for joint in state)


def test_hand_closure_and_waist_readouts():
    assert hand_closure(np.zeros(6)) == 0.0
    assert hand_closure([*HAND_LIMITS, 0.0]) == pytest.approx(1.0)
    assert hand_closure([5, 5, 5, 5, 5, -1]) == pytest.approx(1.0)  # clipped to the joints' ranges
    assert hand_closure([0, 0, 0, 0, 0, 1.74]) == 0.0  # the thumb's rotation is no closing motion
    assert hand_closure([.87, .87, .87, .87, .61, 0]) == pytest.approx(.5)
    assert waist_deg([math.pi / 2, -.1, 0]) == {"yaw": 90.0, "pitch": -5.7, "roll": 0.0}
    for bad in (np.zeros(5), [0, 0, 0, 0, 0, np.nan]):
        with pytest.raises(ValueError, match="six finite"):
            hand_closure(bad)
    with pytest.raises(ValueError, match="three finite"):
        waist_deg([0, 0])


# ---------------------------------------------------------------- contract and method

def test_the_contract_binds_review_mode_and_refuses_what_only_robodojo_or_another_client_runs(tmp_path):
    contract = RoboCasaGR1Contract()
    bound = contract.check_policy(review_config(tmp_path))
    assert (contract.mode, contract.review_rows, contract.head_camera_key) == ("review", 4, CAMERA)
    assert bound["review"]["control_hz"] == CONTROL_HZ == 20.0 and contract.review_cameras == ("ego_view",)
    assert GR1_EEF33.cameras == ("ego_view",)
    cfg = review_config(tmp_path)
    native = cfg["robocasa_gr1"]
    for change in ({"mode": "fast"}, {"brain": {"provider": "codex"}}, {"escalation": {}}, {"primitives": {}},
                   {"max_chunk_steps": 0}, {"first_decision_seconds": 60}, {"embodiment": "dual_arm_ee16"},
                   {"action_limits": {"native_action": "eef33", "finite": True, "clip": [-1, 1]}},
                   {"review": {**cfg["review"], "control_hz": 25}},
                   {"review": {**cfg["review"], "guard": {"enforce": True}}},
                   {"review": {**cfg["review"], "schedule": "on_stall", "on_stall": {}}},
                   {"review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}},
                   {"review_workspace": None}, {"review": None},
                   {"robocasa_gr1": {**native, "env_id": env_id("PnPCanToDrawerClose")}},
                   {"robocasa_gr1": {**native, "seed": -1}}, {"robocasa_gr1": {**native, "action_mode": "joint"}},
                   {"robocasa_gr1": {**native, "state_dim": 29}}, {"robocasa_gr1": {**native, "send_state": False}},
                   {"robocasa_gr1": {**native, "head_camera_key": ""}},
                   {"robocasa_gr1": {key: value for key, value in native.items() if key != "request_timeout"}}):
        with pytest.raises(ValueError):
            RoboCasaGR1Contract().check_policy({**cfg, **change})
    leaked = copy.deepcopy(cfg)
    leaked["review"]["teacher"]["api_key_file"] = KEY
    with pytest.raises(ValueError, match="never contain a key"):
        RoboCasaGR1Contract().check_policy(leaked)


def test_the_policy_sees_the_released_clients_view_state_and_prompt_only(tmp_path):
    contract = RoboCasaGR1Contract()
    contract.check_policy(review_config(tmp_path))
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    state = eef33()
    projected = contract.project_observation({"native": {CAMERA: image, "evaluator_only.scene": "SECRET"},
                                              "eef33": state.tolist(), "instruction": INSTRUCTION})
    assert set(projected) == {"vision", "state", "instruction"} and "SECRET" not in repr(projected)
    assert projected["vision"]["ego_view"]["color"].tobytes() == image.tobytes()
    assert projected["state"]["eef33"].tobytes() == state.tobytes() and projected["instruction"] == INSTRUCTION
    for native, instruction in (({CAMERA: image.astype(np.float32)}, INSTRUCTION), ({CAMERA: image[..., :2]},
                                                                                     INSTRUCTION),
                                ({CAMERA: image}, " ")):
        with pytest.raises(ValueError):
            contract.project_observation({"native": native, "eef33": state.tolist(), "instruction": instruction})
    with pytest.raises(ValueError, match="33 finite"):
        contract.validate_action(np.zeros(32), {})


def test_review_identity_pins_the_gr1_prompt_files_and_the_released_sources(tmp_path):
    paths = review_prompt_paths()
    assert [path.name for path in paths] == ["SKILL.md", "gate_prompt.md", "teacher_context.md", "task_context.json"]
    assert paths[1] == (PROMPT_DIR / "gate_prompt.md").resolve()  # the shared gate prompt, verbatim
    assert all(path.parent == prompt_dir("robocasa_gr1").resolve() for path in paths if path.name != "gate_prompt.md")
    cfg = RoboCasaGR1Contract().check_policy(review_config(tmp_path))
    with pytest.raises(ValueError, match="teacher prompt file SKILL.md"):
        RoboCasaGR1Contract().check_native(cfg)
    native = {"root": "/r", "openwam_root": "/o", "robosuite_root": "/s/robosuite",
              "official_client_path": "/o/benchmarks/robocasa_gr1/openwam2robocasa_gr1_interface.py",
              "official_runner_path": "/o/benchmarks/robocasa_gr1/single_eval.py",
              "official_config_path": "/o/benchmarks/robocasa_gr1/policy_config.yml"}
    names = {path.as_posix() for path in required_identity_paths(native)}
    for name in ("/o/openwam/dataloader/utils/gr1_kinematics.py", "/o/openwam/deploy/server.py",
                 "/r/robocasa/utils/gym_utils/gymnasium_basic.py", "/s/robosuite/__init__.py",
                 "/o/benchmarks/robocasa_gr1/openwam2robocasa_gr1_interface.py"):
        assert name in names


def test_openwams_rows_run_unchanged_and_corrections_hold_the_hands_and_the_waist(tmp_path):
    method = RoboCasaGR1ReviewMethod(RoboCasaGR1Contract().check_policy(review_config(tmp_path)))
    start = eef33()
    state = {"eef33": start}
    with pytest.raises(ValueError, match="not been initialized"):
        method.rows({**IDS, "mode": "hold", "steps": 1}, None, state)
    method.seed(state)
    candidate = chunk(start)
    far = candidate[0].copy()
    far[0] = 5.0  # far outside the box: OpenWAM's own row still runs as it came (the direct condition's)
    student = method.rows({**IDS, "mode": "student", "steps": 2}, [far, candidate[1]], state)
    assert [row.tobytes() for row in student] == [far.tobytes(), candidate[1].tobytes()]
    assert all(row is not source for row, source in zip(student, (far, candidate[1])))

    edit = {arm: {"delta_position": [0, 0, .01 if arm == "left" else 0], "delta_rotation_vector": [0, 0, 0]}
            for arm in ("left", "right")}
    rows = method.rows({**IDS, "mode": "edit", "steps": 2, "edit": edit}, candidate, state)
    assert all(row.dtype == np.float32 and row.shape == (33,) for row in rows)
    np.testing.assert_allclose([row[0] for row in rows], [.305, .31], atol=1e-6)  # OpenWAM's x path
    np.testing.assert_allclose([row[2] for row in rows], [.105, .11], atol=1e-6)  # plus the edit, ramped in
    for row in rows:  # the hands and the waist held at the episode's measured start, not OpenWAM's closing rows
        np.testing.assert_array_equal(carried(row), carried(start))
        np.testing.assert_allclose(row[3:9], start[3:9], atol=1e-6)  # rot6d of the identity, as OpenWAM's

    target = {arm: {"position": [float(v) for v in start[0:3]] if arm == "left" else [.3, -.2, .13],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]} for arm in ("left", "right")}
    rows = method.rows({**IDS, "mode": "eef", "steps": 2, "target": target}, candidate, state)
    np.testing.assert_allclose([row[17] for row in rows], [.12, .13], atol=1e-6)  # 2 cm per row toward +3 cm
    assert all(np.array_equal(carried(row), carried(start)) for row in rows)
    # The arms end in hands: the teacher channel checks each decision with the method's gripper flag, so a target
    # naming a gripper is refused before a row is built.
    packet = {"request_id": "r", "decision": 2, "native_step": 40, "student_proposal": {"rows": len(candidate)},
              "current_eef": method.packet_state(candidate, state)["current_eef"]}
    response = {"request_id": "r", "mode": "eef", "steps": 2, "reason": "raise the right hand",
                "target": target, "assessment": assessment("failed")}
    checked = validate_teacher_response(response, packet, method.limits, arms=method.arms, gripper=method.gripper)
    assert set(checked["target"]["left"]) == {"position", "quaternion_wxyz"}
    with pytest.raises(ValueError, match="no gripper_closed"):
        validate_teacher_response({**response, "target": {**target, "left": {**target["left"], "gripper_closed": True}}},
                                  packet, method.limits, arms=method.arms, gripper=method.gripper)

    # An executed row's hands and waist are the last commands from then on: OpenWAM's, held by the next correction.
    method.acknowledged(candidate[1])
    [hold] = method.rows({**IDS, "mode": "hold", "steps": 1}, None, state)
    poses_close(hold, start)
    np.testing.assert_array_equal(carried(hold), carried(candidate[1]))
    home = method.rows({**IDS, "mode": "home", "steps": 2}, None, {"eef33": candidate[2]})
    poses_close(home[-1], start)
    assert all(np.array_equal(carried(row), carried(candidate[1])) for row in home)
    method.seed({"eef33": candidate[3]})  # a later observation never re-seeds the ledger
    np.testing.assert_array_equal(carried(method.rows({**IDS, "mode": "hold", "steps": 1}, None, state)[0]),
                                  carried(candidate[1]))


def test_corrections_start_inside_the_workspace_and_never_leave_it(tmp_path):
    start = eef33(left=(.59, .2, .1))
    method = seeded(tmp_path, start)
    state = {"eef33": start}
    target = {arm: {"position": [.62, .2, .1] if arm == "left" else [.3, -.2, .1],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]} for arm in ("left", "right")}
    with pytest.raises(ValueError, match="workspace"):  # past the box's x edge 0.6
        method.rows({**IDS, "mode": "eef", "steps": 2, "target": target}, chunk(start), state)
    outside = eef33(left=(.7, .2, .1))  # pushed out under OpenWAM's rows: the hold is the nearest pose inside
    [hold] = method.rows({**IDS, "mode": "hold", "steps": 1}, None, {"eef33": outside})
    assert hold[0] == pytest.approx(.6) and method.clip["arms"]["left"]["measured"][0] == pytest.approx(.7)


def test_the_packet_reads_the_arms_poses_each_hands_closure_and_the_waist(tmp_path):
    start = eef33()
    method = seeded(tmp_path, start)
    candidate = chunk(start, 40)
    packet = method.packet_state(candidate, {"eef33": candidate[0]})
    assert list(packet) == ["current_eef", "waist_deg", "episode_start_eef", "home_offset", "student_proposal"]
    left = packet["current_eef"]["left"]
    assert set(left) == {"position", "quaternion_wxyz", "rpy_deg", "hand_closure_command", "hand_closure_measured"}
    assert left["hand_closure_command"] == round(hand_closure([.1] * 6), 3) == .062  # the ledger: the start
    assert left["hand_closure_measured"] == round(hand_closure([.12] * 6), 3)  # the observation
    assert packet["waist_deg"] == {"command": {"yaw": 2.9, "pitch": 0.0, "roll": 0.0},
                                   "measured": {"yaw": 2.9, "pitch": 0.0, "roll": 0.0}}
    view = packet["student_proposal"]
    assert view["frame"] == PROPOSAL_FRAME and view["rows"] == 40
    assert view["columns"] == ["i"] + [f"{arm}_{name}" for arm in ("left", "right")
                                       for name in ("x", "y", "z", "roll", "pitch", "yaw", "hand_closure")] + [
        "waist_yaw", "waist_pitch", "waist_roll"]
    assert all(len(line) == 18 for line in view["table"])
    assert view["table"][1][1] == pytest.approx(.31) and view["table"][1][7] == round(hand_closure([.14] * 6), 3)
    left, right = view["diagnostics"]["left"], view["diagnostics"]["right"]
    # Closure 0.5 needs 0.80 rad on each joint: the left hand (from 0.1 rad) reaches it at row 35, the right (from
    # 0.2 rad) at row 30, 0.02 rad a row; neither opens again.
    assert [next(i for i, row in enumerate(candidate) if hand_closure(row[block]) >= .5)
            for block in (slice(9, 15), slice(24, 30))] == [35, 30]
    assert (left["hand_closes_at_row"], left["hand_opens_at_row"]) == (35, None)
    assert (right["hand_closes_at_row"], right["hand_opens_at_row"]) == (30, None)
    assert left["hand_closure_range"] == [round(hand_closure(candidate[0][9:15]), 3),
                                          round(hand_closure(candidate[-1][9:15]), 3)]
    # The waist's net change is the last row's against the measured waist: 0.09 - 0.051 rad of yaw.
    assert view["diagnostics"]["waist"]["net_change_deg"] == {"yaw": round(math.degrees(.039), 1), "pitch": 0.0,
                                                              "roll": 0.0}
    assert "gripper" not in json.dumps(packet) and "opening" not in json.dumps(packet)
    assert method.packet_state([], {"eef33": start})["student_proposal"]["rows"] == 0


def test_the_previous_result_lists_the_hand_closures_each_executed_row_commanded(tmp_path):
    start = eef33()
    method = seeded(tmp_path, start)
    rows = method.executed_rows(chunk(start), {"eef33": start})
    assert all(isinstance(row, np.ndarray) and row.shape == (33,) for row in rows)
    record = method.describe_executed(2, {"mode": "student", "steps": 4, "reason": "aligned"}, rows, 3, "teacher",
                                      None, {"execution_status": "progressing"})
    assert list(record) == ["decision", "mode", "requested_steps", "executed_steps", "source", "takeover_trigger",
                            "executed_hand_closure", "reason", "assessment"]
    assert record["executed_hand_closure"] == [{"left": round(hand_closure(row[9:15]), 3),
                                                "right": round(hand_closure(row[24:30]), 3)} for row in rows[:3]]
    assert "gripper" not in json.dumps(record)


def test_the_teacher_tool_and_review_schema_have_no_gripper_field(tmp_path):
    method = seeded(tmp_path)
    assert not method.gripper and method.arms == ("left", "right")
    for schema in (method.review_schema(), tool_spec(method.arms, method.gripper)):
        assert "gripper" not in json.dumps(schema)
    assert prompt_identity(None, "robocasa_gr1", method.arms, False)["tool_sha256"] != \
        prompt_identity(None, "robocasa_gr1", method.arms, True)["tool_sha256"]


# ---------------------------------------------------------------- the prompt set

def test_the_prompt_set_covers_the_24_pinned_tasks_and_names_no_model():
    tasks = re.findall(r"(?m)^gr1_unified/(\w+)_GR1ArmsAndWaistFourierHands_Env\s*$",
                       (ROBOCASA / "README.md").read_text(encoding="utf-8"))
    data = json.loads((prompt_dir("robocasa_gr1") / "task_context.json").read_text(encoding="utf-8"))
    assert sorted(data["notes"]) == sorted(tasks) and len(tasks) == 24
    assert "no_arm_return" not in data  # success never needs the arms back
    assert task_context(TASK, "robocasa_gr1") == {"task": TASK, "process": data["notes"][TASK]}
    text = prompt_text(None, "robocasa_gr1")
    assert text.startswith("# RoboCasa GR1 hybrid policy agent")
    assert (PROMPT_DIR / "gate_prompt.md").read_text(encoding="utf-8") in text and "robodojo_execute" in text
    for path in review_prompt_paths():
        content = path.read_text(encoding="utf-8")
        named = re.findall(r"\bGPT\b|\bgpt-|\bClaude\b|\bGemini\b|\bAstra\b|\bLuna\b|\bSol\b|\bCodex\b", content)
        assert not named or path.name == "gate_prompt.md", (path.name, named)
        if path.name != "gate_prompt.md":  # the teacher reads poses, closures and the waist, never the slot vector
            assert not re.search(r"80[- ]slot|\bslots?\b|unified (action|vector|space)", content), path.name
    robodojo, gr1 = prompt_identity(), prompt_identity(None, "robocasa_gr1", ("left", "right"), False)
    assert gr1["files"]["gate_prompt.md"] == robodojo["files"]["gate_prompt.md"]
    assert gr1["prompt_sha256"] != robodojo["prompt_sha256"]


# ---------------------------------------------------------------- the template

def test_the_review_template_validates_once_its_bounds_come_from_the_pinned_files():
    template = json.loads((EXAMPLES / "robocasa-gr1-review.template.json").read_text(encoding="utf-8"))
    pinned = {"checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {}}
    with pytest.raises(ValueError, match="pinned sources"):
        RoboCasaGR1Contract().check_policy({**template, **pinned})
    template["robocasa_gr1"].update(root=str(ROBOCASA), robosuite_root=str(ROBOSUITE), openwam_root=str(OPENWAM))
    assert apply_pinned_bounds(template)
    with pytest.raises(ValueError, match="tracked_diff_sha256"):  # the freeze hashes the checkout's tracked diff
        RoboCasaGR1Contract().check_policy({**template, **pinned})
    template["robocasa_gr1"]["tracked_diff_sha256"] = "c" * 64
    contract = RoboCasaGR1Contract()
    cfg = contract.check_policy({**template, **pinned})
    assert (contract.mode, contract.review_rows, cfg["max_chunk_steps"]) == ("review", 32, 32)
    released = (OPENWAM / "benchmarks/robocasa_gr1/policy_config.yml").read_text(encoding="utf-8")
    official = int(re.search(r"(?m)^request_timeout:\s*(\d+)", released).group(1))
    review = cfg["review"]
    # The episode's first call (OpenWAM's warm-up) gets what the released client allows that request; the Model's
    # 15 s on top lets the client cut an overrun (the matrix compile refuses a sum above request_timeout).
    assert review["call_seconds"] + review["first_call_extra_seconds"] == official == 300
    assert (review["teacher"]["api"], review["teacher"]["reasoning_effort"]) == ("codex_app_server", "xhigh")
    assert review["teacher"]["codex_accounts_file"] == "/workspace/oeh-campaign/codex-accounts-astra.txt"
    assert int(re.search(r"(?m)^max_steps:\s*(\d+)", released).group(1)) == cfg["native_step_limit"] == 720
    assert template["action_limits"] == {"native_action": "eef33", "finite": True}  # OpenWAM's rows unbounded
    assert cfg["embodiment"] == "gr1_eef33" and cfg["review"]["control_hz"] == 20.0


# ---------------------------------------------------------------- the released client as the backend

class SyncServer:
    """OpenWAM's server as fa431ec runs it (openwam/deploy/executors/sync_executor.py): a chunk is generated only when
    the buffer is empty, one row is popped per request, and RESET empties the buffer. Each generated chunk is the
    observed EEF33 state moved 1 mm per row in x, so a row tells which observation and chunk it came from."""

    def __init__(self, rows=32, width=33):
        from websockets.sync.server import serve
        self.rows, self.width, self.buffer, self.generated, self.messages = rows, width, [], 0, []

        def handler(socket):
            for raw in socket:
                message = json.loads(raw)
                self.messages.append(message["type"])
                if message["type"] == "ping":
                    socket.send(json.dumps({"type": "pong"}))
                elif message["type"] == "reset":
                    self.buffer.clear()
                    socket.send(json.dumps({"type": "reset_ack"}))
                elif message["type"] == "obs":
                    if not self.buffer:
                        self.generated += 1
                        for index in range(self.rows):
                            action = list(message["state"])[:self.width]
                            action[0] += .001 * (index + 1)
                            self.buffer.append(action)
                    socket.send(json.dumps({"type": "action", "action": self.buffer.pop(0)}))

        self.server = serve(handler, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.socket.getsockname()[1]

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=3)


class StubKinematics:
    """GR1Kinematics' interface without MuJoCo: the observation's ``fixture.eef33`` is the FK, and the IK's joint
    targets are the row's own blocks (so the env action shows exactly which row was solved)."""

    def __init__(self):
        self.solved = []

    @classmethod
    def from_env(cls, env):
        return cls()

    def observation_to_eef33(self, obs):
        return np.asarray(obs["fixture.eef33"], dtype=np.float32)

    def eef33_to_action_dict(self, target, *, hold_on_failure=True, **ik_kwargs):
        target = np.asarray(target, dtype=np.float32)
        self.solved.append(target.copy())
        action = {"action.left_arm": target[0:7], "action.left_hand": target[9:15], "action.right_arm": target[15:22],
                  "action.right_hand": target[24:30], "action.waist": target[30:33]}
        return action, SimpleNamespace(converged=True, position_error=0.0, rotation_error=0.0)


@pytest.fixture
def released_client(tmp_path, monkeypatch):
    """The vendored released client (XPolicyLab fa431ec benchmarks/robocasa_gr1/openwam2robocasa_gr1_interface.py)
    from a copy (importing it writes bytecode beside the copy, never into the fixture), with ``openwam.dataloader``
    as a bare package as the evaluator's client installs it, and the GR1 kinematics swapped for the stub."""
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    root = tmp_path / "OpenWAM"
    shutil.copytree(OPENWAM, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "openwam/dataloader/__init__.py").write_text("")
    path = root / "benchmarks/robocasa_gr1/openwam2robocasa_gr1_interface.py"
    monkeypatch.syspath_prepend(str(root))
    saved = {name: module for name, module in sys.modules.items()
             if name.split(".")[0] in ("benchmarks", "openwam")}
    for name in saved:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("openwam2robocasa_gr1_interface", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "GR1Kinematics", StubKinematics)
        yield module
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] in ("benchmarks", "openwam")
                     or name == spec.name]:
            del sys.modules[name]
        sys.modules.update(saved)


def native_obs(state, image_value=7):
    return {CAMERA: np.full((256, 256, 3), image_value, np.uint8), "annotation.human.coarse_action": INSTRUCTION,
            "fixture.eef33": np.asarray(state, np.float32)}


def test_the_backend_is_the_released_clients_payload_websocket_and_conversion(released_client):
    server = SyncServer()
    action_space = SimpleNamespace(spaces={})
    try:
        official = released_client.OpenWAMRoboCasaGR1Policy(action_space, env=object(), port=server.port,
                                                             request_timeout=10, state_dim=33)
        backend = OpenWAMBackend(official)
        start = eef33()
        native = native_obs(start)
        request = backend.capture(native)  # the payload act() builds, taken where it would be sent
        assert server.messages == ["ping"] and official._step == 0  # nothing sent, no step counted
        assert request["state"] == pytest.approx(start.tolist()) and request["prompt"] == INSTRUCTION
        assert isinstance(request["images"]["head_camera"], str) and request["images"]["left_wrist_camera"] is None
        np.testing.assert_array_equal(backend.measured(native), start)
        backend.bind(native, request)
        backend.update_obs({"state": {"eef33": start}})
        first = backend.review_chunk(32)
        assert server.messages == ["ping", "reset"] + ["obs"] * 32 and server.generated == 1 and server.buffer == []
        assert all(row.dtype == np.float32 and row.shape == (33,) for row in first)
        np.testing.assert_allclose([row[0] for row in first], .3 + .001 * np.arange(1, 33), atol=1e-6)
        np.testing.assert_array_equal(carried(first[5]), carried(start))  # the fixture server moves x only
        official._client.predict(request)  # a direct request: a new chunk (the buffer was empty), one row taken
        moved = start.copy()
        moved[0] = .35
        native = native_obs(moved)
        backend.bind(native, backend.capture(native))
        second = backend.review_chunk(32)  # RESET empties the 31 rows left, so this chunk is fresh, on this pose
        assert server.generated == 3 and server.buffer == []
        assert second[0][0] == pytest.approx(.351)
        assert server.messages.count("reset") == 2 and server.messages.count("obs") == 65
        # The admitted row becomes the env action through the released act: its IK solve of exactly that row.
        action = backend.convert(native, second[3])
        assert official._kinematics.solved[-1].tobytes() == second[3].tobytes() and official._step == 1
        np.testing.assert_array_equal(action["action.left_hand"], second[3][9:15])
        assert server.messages.count("obs") == 65  # the conversion sent nothing
    finally:
        server.close()


def test_a_server_answering_another_layout_is_refused(released_client):
    server = SyncServer(rows=4, width=29)
    try:
        official = released_client.OpenWAMRoboCasaGR1Policy(SimpleNamespace(spaces={}), env=object(),
                                                             port=server.port, request_timeout=10, state_dim=33)
        backend = OpenWAMBackend(official)
        native = native_obs(eef33())
        backend.bind(native, backend.capture(native))
        backend.update_obs({"state": {"eef33": eef33()}})
        with pytest.raises(ValueError, match="must return EEF33"):
            backend.review_chunk(4)
    finally:
        server.close()


# ---------------------------------------------------------------- end to end through the real kernel

class FixtureContract(RoboCasaGR1Contract):
    """The GR1 review contract; the pinned-source identity check needs the real checkouts."""

    def check_native(self, cfg):
        pass


class Robot:
    """A GR1 whose next measured EEF33 is the commanded row (the released client's IK lands on it)."""

    def __init__(self, state=None):
        self.state = eef33() if state is None else np.asarray(state, np.float32)

    def native(self):
        return {CAMERA: np.full((8, 8, 3), 9, np.uint8), "evaluator_only.scene": "SECRET"}

    def take(self, action):
        self.state = np.asarray(action, np.float32).copy()


class ReviewBackend:
    """OpenWAM on GR1 as review mode asks it: one whole chunk of native EEF33 rows on the current observation."""

    def __init__(self):
        self.obs, self.chunks, self.instructions = None, 0, []

    def reset(self):
        pass

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        raise AssertionError("review mode asks the backend for whole chunks only")

    def review_chunk(self, rows):
        self.chunks += 1
        self.instructions.append(self.obs["instruction"])
        return chunk(self.obs["state"]["eef33"], rows)


async def official_calls(runtime, contract, robot, calls):
    """single_eval.py's loop, ``calls`` times: one observation, one admitted EEF33 row, one native step."""
    executed = []
    for _ in range(calls):
        await runtime.update_obs({"native": robot.native(), "eef33": robot.state.tolist(), "instruction": INSTRUCTION})
        action = contract.validate_action(await runtime.next_action(), runtime.cfg["action_limits"])
        ticket = await runtime.before_action(action)
        robot.take(action)
        await runtime.after_action(ticket, action, contract.project_state({"eef33": robot.state}), False)
        executed.append(action)
    return executed


def kinds(runtime, kind):
    return [event["payload"] for event in runtime.events if event["kind"] == kind]


def pose_fields(packet, left_dz=0.0, right_dz=None):
    edit = {arm: {"delta_position": [0, 0, left_dz if arm == "left" else 0], "delta_rotation_vector": [0, 0, 0]}
            for arm in ("left", "right")}
    target = {arm: {"position": list(packet["current_eef"][arm]["position"]),
                    "quaternion_wxyz": packet["current_eef"][arm]["quaternion_wxyz"]} for arm in ("left", "right")}
    if right_dz is not None:
        target["right"]["position"][2] += right_dz
    return {"edit": edit, "target": target}


@needs_kernel
async def test_gr1_review_decisions_run_through_the_kernel_one_row_per_official_act(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **pose_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    def edit(packet, body):
        return {"request_id": packet["request_id"], "mode": "edit", "steps": 2, "reason": "lift a little higher",
                **pose_fields(packet, left_dz=.01), "assessment": assessment("failed")}

    def eef(packet, body):
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "raise the right hand",
                **pose_fields(packet, right_dz=.03), "assessment": assessment(intent="misaligned")}

    teacher = FakeTeacher([student, edit, eef])
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    start = robot.state.copy()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, robot, 7)
    finally:
        await runtime.close()
        teacher.close()
    assert len(kinds(runtime, "teacher_packet")) == 3 and backend.chunks == 3
    assert backend.instructions == [INSTRUCTION] * 3
    proposals = [[np.float32(row) for row in item["actions"]] for item in kinds(runtime, "vla_full_proposal")]
    # Student rows are OpenWAM's own EEF33 rows, hands and waist included, unchanged, one per official act.
    assert [row.tobytes() for row in executed[:3]] == [row.tobytes() for row in proposals[0][:3]]
    last = executed[2]
    # The edit: OpenWAM's next rows plus the ramped lift; both hands and the waist hold the last student row's.
    np.testing.assert_allclose([row[2] for row in executed[3:5]], [last[2] + .005, last[2] + .01], atol=1e-5)
    np.testing.assert_allclose([row[0] for row in executed[3:5]], [proposals[1][0][0], proposals[1][1][0]], atol=1e-5)
    for row in executed[3:7]:
        np.testing.assert_array_equal(carried(row), carried(last))
    assert not np.array_equal(carried(proposals[1][0]), carried(last))  # OpenWAM's own rows would have closed on
    np.testing.assert_allclose([row[17] for row in executed[5:7]], [.12, .13], atol=1e-5)  # eef: 2 cm per row
    assert len(kinds(runtime, "action_executed")) == 7 and not kinds(runtime, "review_harness_action")
    packets = [FakeTeacher.latest_packet(request) for request in teacher.requests]
    first = packets[0]
    assert first["task_context"] == task_context(TASK, "robocasa_gr1") and first["instruction"] == INSTRUCTION
    assert first["student_proposal"]["frame"] == PROPOSAL_FRAME and first["student_proposal"]["rows"] == 4
    assert first["max_episode_steps"] == 40 and first["current_eef"]["left"]["hand_closure_command"] == \
        round(hand_closure(start[9:15]), 3)
    assert packets[1]["sim_time_s"] == round(3 / CONTROL_HZ, 2)
    assert packets[1]["current_eef"]["right"]["hand_closure_command"] == round(hand_closure(last[24:30]), 3)
    assert packets[1]["waist_deg"]["command"]["yaw"] == round(math.degrees(float(last[30])), 1)
    previous = packets[1]["previous_result"]
    assert previous["executed_hand_closure"] == [{"left": round(hand_closure(row[9:15]), 3),
                                                  "right": round(hand_closure(row[24:30]), 3)} for row in executed[:3]]
    assert packets[2]["previous_result"]["mode"] == "edit"
    # No packet or tool names a gripper (the shared gate prompt's words aside), and no evaluator-only key leaks.
    assert "gripper" not in json.dumps(packets) and "gripper" not in json.dumps([r["tools"] for r in teacher.requests])
    assert "SECRET" not in json.dumps(teacher.requests)
    images = [part for part in teacher.requests[0]["input"][1]["content"] if part["type"] == "input_image"]
    assert len(images) == 1  # the released client's one view
    # Review mode sends the benchmark's Review prompt set (18a4d4d73: the gen72 Review prompt, per benchmark).
    assert teacher.requests[0]["input"][0]["content"] == prompt_text(None, "robocasa_gr1", review=True)
    assert runtime.identity["review"]["teacher_prompt"] == prompt_identity(None, "robocasa_gr1", ("left", "right"),
                                                                           False, review=True)
    secret_free(Path(cfg["output"]))
    assert validate_attempt(Path(cfg["output"]))["integrity_ok"]


@needs_kernel
async def test_a_late_gr1_teacher_gets_a_hold_row_at_the_measured_pose_and_commands(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **pose_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    start = robot.state.copy()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, robot, 3)
    finally:
        await runtime.close()
        teacher.close()
    holds = kinds(runtime, "review_harness_action")
    assert holds and holds[0]["kind"] == "hold"
    poses_close(executed[0], start)  # the robot held still for one native step
    np.testing.assert_array_equal(carried(executed[0]), carried(start))  # hands and waist at the measured start
    assert any(row[0] > start[0] + .004 for row in executed[1:])  # then the teacher's student rows


@needs_kernel
async def test_gr1_review_falls_back_to_openwams_rows_when_the_teacher_is_down(tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"], call_seconds=8)
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, robot, 4)
    finally:
        await runtime.close()
        teacher.close()
    assert kinds(runtime, "review_harness_action")[-1]["kind"] == "fallback"
    proposal = [np.float32(row) for row in kinds(runtime, "vla_full_proposal")[0]["actions"]]
    assert [row.tobytes() for row in executed] == [row.tobytes() for row in proposal]  # hands and waist included
    secret_free(Path(cfg["output"]))
