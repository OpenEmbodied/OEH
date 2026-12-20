"""RoboTwin slow-primitive workspace bounds: derived from the pinned files, a superset of the reachable set.

The fixture tree is python/oeh-eval/tests/fixtures/robotwin/RoboTwin: pinned RoboTwin sources and the
aloha-agilex config and URDF exactly as the campaign pod downloaded them (sha256 in its MANIFEST.json).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from oeh_policy.robotwin_bounds import PLACEHOLDER, TABLE_MARGIN, apply_pinned_bounds, derive_bounds

ROOT = Path(__file__).resolve().parents[2] / "oeh-eval/tests/fixtures/robotwin/RoboTwin"
EMBODIMENT = ROOT / "assets/embodiments/aloha-agilex"
POD_SHA256 = {"config.yml": "a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57",
              "urdf/arx5_description_isaac.urdf": "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"}

pytestmark = pytest.mark.skipif(not (EMBODIMENT / "config.yml").is_file(), reason="RoboTwin fixture tree unavailable")


def _axis_angle(axis, angles):
    """Rotation matrices about one axis for an array of angles (Rodrigues), shape (n, 3, 3)."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angles = np.asarray(angles, dtype=float)[:, None, None]
    return np.eye(3) + np.sin(angles) * k + (1 - np.cos(angles)) * (k @ k)


def forward_kinematics(ee_joint: str, samples: int, rng) -> tuple[np.ndarray, list[str]]:
    """World positions of `ee_joint`'s origin (SAPIEN: the joint pose is its child link origin).

    Written independently of the module under test: joint origins as Rz(yaw) Ry(pitch) Rx(roll)
    built from axis rotations, each actuated joint drawn uniformly within its URDF limits.
    """
    urdf = ET.parse(EMBODIMENT / "urdf/arx5_description_isaac.urdf").getroot()
    joints = {joint.find("child").get("link"): joint for joint in urdf.findall("joint")}
    chain, link = [], next(j for j in urdf.findall("joint") if j.get("name") == ee_joint).find("child").get("link")
    while link in joints:
        chain.append(joints[link])
        link = joints[link].find("parent").get("link")
    chain.reverse()
    pose = yaml.safe_load((EMBODIMENT / "config.yml").read_text())["robot_pose"][0]
    w, x, y, z = np.asarray(pose[3:], dtype=float) / np.linalg.norm(pose[3:])  # sapien.Pose(p, q): q is wxyz
    root = _axis_angle([x, y, z], [2 * np.arccos(w)])[0] if (x, y, z) != (0, 0, 0) else np.eye(3)
    rotation = np.repeat(root[None], samples, axis=0)
    position = np.repeat(np.asarray(pose[:3], dtype=float)[None], samples, axis=0)
    names = []
    for joint in chain:
        origin = joint.find("origin")
        xyz = np.array([float(v) for v in origin.get("xyz").split()])
        roll, pitch, yaw = (float(v) for v in origin.get("rpy").split())
        fixed = _axis_angle([0, 0, 1], [yaw])[0] @ _axis_angle([0, 1, 0], [pitch])[0] @ _axis_angle([1, 0, 0], [roll])[0]
        position = position + rotation @ xyz
        rotation = rotation @ fixed
        if joint.get("type") == "revolute":
            limit = joint.find("limit")
            angles = rng.uniform(float(limit.get("lower")), float(limit.get("upper")), samples)
            angles[0] = 0.0  # sample 0 is RoboTwin's homestate (all arm joints 0)
            rotation = rotation @ _axis_angle([float(v) for v in joint.find("axis").get("xyz").split()], angles)
            names.append(joint.get("name"))
        elif joint.get("type") != "fixed":
            raise AssertionError(f"unexpected joint type {joint.get('type')}")
    return position, names


def test_bounds_come_from_the_pinned_files():
    derived = derive_bounds(ROOT, "stack_bowls_two", "demo_clean")
    for name, digest in POD_SHA256.items():
        assert f"assets/embodiments/aloha-agilex/{name} sha256={digest}" in derived["bounds_source"]
    left, right = derived["arms"]["left"], derived["arms"]["right"]
    np.testing.assert_allclose(left["base"], [-0.297, -0.4195, 0.782], atol=2e-4)  # fl_base_joint under robot_pose
    np.testing.assert_allclose(right["base"], [0.3063, -0.4185, 0.781], atol=2e-4)
    assert [name for name, _ in left["offsets"]] == [f"fl_joint{i}" for i in range(1, 7)]
    assert abs(left["reach"] - 0.8241) < 1e-3 and abs(right["reach"] - left["reach"]) < 1e-9
    assert derived["left_xyz_bounds"][2] == [0.69, 1.617]  # table top 0.74 - 0.05; base z + reach + slack
    assert {Path(path).name for path in derived["files"]} == {
        "demo_clean.yml", "_embodiment_config.yml", "_base_task.py", "create_actor.py", "robot.py",
        "stack_bowls_two.py", "config.yml", "arx5_description_isaac.urdf"}
    assert PLACEHOLDER not in derived["bounds_source"]


@pytest.mark.parametrize("arm, ee_joint", [("left", "fl_joint6"), ("right", "fr_joint6")])
def test_bounds_contain_every_pose_the_urdf_allows_above_the_table(arm, ee_joint):
    """x, y and the top: a superset of every joint configuration within the URDF limits.

    The bottom is the table (a scene bound, as for RoboDojo): the URDF knows no table, so the
    only reachable points outside the box lie below z_low, i.e. more than the margin below the
    lowest table top, where no tabletop task puts the arm.
    """
    derived = derive_bounds(ROOT, "stack_bowls_two", "demo_clean")
    box, data = np.asarray(derived[f"{arm}_xyz_bounds"]), derived["arms"][arm]
    points, names = forward_kinematics(ee_joint, 50_000, np.random.default_rng(20260924))
    assert names == [f"{ee_joint[:3]}joint{i}" for i in range(1, 7)]
    config = yaml.safe_load((EMBODIMENT / "config.yml").read_text())
    assert config["gripper_bias"] == 0.12  # the gated point is the ee joint origin itself
    distance = np.linalg.norm(points - data["base"], axis=1)
    assert distance.max() <= data["reach"] + 1e-9  # the all-links-straight inequality
    for axis in (0, 1):
        assert box[axis, 0] <= points[:, axis].min() and points[:, axis].max() <= box[axis, 1]
    assert points[:, 2].max() <= box[2, 1]
    above = points[:, 2] >= box[2, 0]
    assert np.all((points[above] >= box[:, 0]) & (points[above] <= box[:, 1]))
    home = points[0]
    assert np.all(home >= box[:, 0] + 0.2) and np.all(home <= box[:, 1] - 0.2), home  # RoboTwin homestate
    assert data["kinematic_low_z"] < box[2, 0]


def test_expert_targets_in_the_pinned_task_code_are_inside():
    """Literal world-frame EE targets RoboTwin's own expert sends to the left arm."""
    derived = derive_bounds(ROOT, "stack_bowls_two", "demo_clean")
    box = np.asarray(derived["left_xyz_bounds"])
    targets = {"put_bottles_dustbin.py": "[-0.35, -0.1, 0.93, 0.65, -0.25, 0.25, 0.65]",
               "dump_bin_bigbin.py": "[-0.45, -0.05, 1.05, -0.694654, -0.178228, 0.165979, -0.676862]"}
    checkout = os.environ.get("OEH_TEST_ROBOTWIN_ROOT")
    for name, literal in targets.items():
        if checkout:
            assert literal in (Path(checkout) / "envs" / name).read_text(), name
        point = np.asarray(json.loads(literal)[:3])
        assert np.all(point >= box[:, 0]) and np.all(point <= box[:, 1]), name


def test_table_bias_and_randomization_lower_the_floor():
    clean = derive_bounds(ROOT, "stack_bowls_two", "demo_clean")
    randomized = derive_bounds(ROOT, "stack_bowls_two", "demo_randomized")
    lowered = derive_bounds(ROOT, "place_dual_shoes", "demo_randomized")  # _init_task_env_(table_height_bias=-0.1)
    assert clean["left_xyz_bounds"][2][0] == 0.69
    assert randomized["left_xyz_bounds"][2][0] == 0.66  # random_table_height 0.03
    assert lowered["left_xyz_bounds"][2][0] == 0.56
    assert "table_height_bias -0.1 from the task" in lowered["bounds_source"]
    assert clean["left_xyz_bounds"][:2] == lowered["left_xyz_bounds"][:2]
    assert TABLE_MARGIN == 0.05


def test_missing_pinned_files_stop_the_derivation(tmp_path):
    with pytest.raises(ValueError, match="pinned sources, and .*task_config/demo_clean.yml is missing"):
        derive_bounds(tmp_path / "no-checkout", "stack_bowls_two", "demo_clean")
    root = _copy(tmp_path)
    shutil.rmtree(root / "assets")  # a checkout whose assets were never downloaded
    with pytest.raises(ValueError, match="pinned sources, and .*aloha-agilex/config.yml is missing"):
        derive_bounds(root, "stack_bowls_two", "demo_clean")


def _copy(tmp_path) -> Path:
    root = tmp_path / "RoboTwin"
    shutil.copytree(ROOT, root)
    return root


def test_changed_pinned_statements_fail_closed(tmp_path):
    for file, old, new in (
            ("envs/_base_task.py", "table_height=0.74)", "table_height=TABLE)"),
            ("envs/robot/robot.py", "dis -= 0.12", "dis -= 0.10"),
            ("envs/robot/robot.py", "np.array([0.12 - gripper_bias, 0, 0])", "np.array([0.1 - gripper_bias, 0, 0])"),
            ("envs/utils/create_actor.py", "sapien.Pose([0.0, 0.0, -thickness / 2])", "sapien.Pose([0.0, 0.0, 0.0])")):
        root = _copy(tmp_path / file.replace("/", "_") / new.replace(" ", "")[:8])
        path = root / file
        assert old in path.read_text()
        path.write_text(path.read_text().replace(old, new))
        with pytest.raises(ValueError, match="review the bounds derivation"):
            derive_bounds(root, "stack_bowls_two", "demo_clean")


def test_unsupported_embodiments_and_tasks_fail_closed(tmp_path):
    root = _copy(tmp_path)
    task = root / "envs/stack_bowls_two.py"
    task.write_text(task.read_text().replace("_init_task_env_(**kwags)", "_init_task_env_(table_height_bias=BIAS, **kwags)"))
    with pytest.raises(ValueError, match="non-literal"):
        derive_bounds(root, "stack_bowls_two", "demo_clean")
    config = root / "task_config/demo_clean.yml"
    config.write_text(config.read_text().replace("embodiment: [aloha-agilex]", "embodiment: [aloha-agilex, aloha-agilex, 0.6]"))
    with pytest.raises(ValueError, match="single dual-arm embodiment"):
        derive_bounds(root, "stack_bowls_two", "demo_clean")
    root = _copy(tmp_path / "joint")
    robot = root / "assets/embodiments/aloha-agilex/config.yml"
    robot.write_text(robot.read_text().replace('ee_joints: ["fl_joint6", "fr_joint6"]', 'ee_joints: ["fl_joint5", "fr_joint6"]'))
    with pytest.raises(ValueError, match="does not end at move_group"):
        derive_bounds(root, "stack_bowls_two", "demo_clean")


def test_freeze_fills_placeholders_and_refuses_typed_bounds():
    template = {"robotwin": {"root": str(ROOT), "task_name": "stack_bowls_two", "task_config": "demo_clean"},
                "primitives": {"chunk_rows": 32, "frame": "robotwin_world", "quaternion": "wxyz",
                               "left_xyz_bounds": PLACEHOLDER, "right_xyz_bounds": PLACEHOLDER,
                               "bounds_source": f"{PLACEHOLDER}: derive on the pod"}}
    frozen = copy.deepcopy(template)
    files = apply_pinned_bounds(frozen)
    derived = derive_bounds(ROOT, "stack_bowls_two", "demo_clean")
    assert frozen["primitives"]["left_xyz_bounds"] == derived["left_xyz_bounds"]
    assert frozen["primitives"]["bounds_source"] == derived["bounds_source"]
    assert frozen["primitives"]["chunk_rows"] == 32
    assert {Path(path).name for path in files} >= {"config.yml", "arx5_description_isaac.urdf"}
    again = copy.deepcopy(frozen)
    apply_pinned_bounds(again)  # a frozen config re-derives to itself
    assert again == frozen
    typed = copy.deepcopy(template)
    typed["primitives"]["left_xyz_bounds"] = [[-1, 1], [-1, 1], [0, 2]]
    with pytest.raises(ValueError, match="differs from the pinned derivation"):
        apply_pinned_bounds(typed)
    fast = {"robotwin": template["robotwin"]}
    assert apply_pinned_bounds(fast) == [] and fast == {"robotwin": template["robotwin"]}
