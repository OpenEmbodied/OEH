"""RoboCasa365's review port (oeh_policy.robocasa365, oeh_policy.robocasa365_review): the contract and the pinned
facts it checks, the review method on a mobile base, the prompt set, the template, the candidate taken from the
released client, and review decisions end to end through the real kernel, one native action12 per official act()
call: OpenWAM's rows drive the base, the teacher's corrections never move it."""
from __future__ import annotations

import concurrent.futures
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from oeh_policy.action_space import RC365_HOLD, RoboCasa365Action12, matrix_quat, quat_matrix
from oeh_policy.evidence import validate_attempt
from oeh_policy.gateway import FollowingRows
from oeh_policy.profiles import PLACEHOLDER
from oeh_policy.robocasa365 import (CONTROL_HZ, OpenWAMBackend, RoboCasa365Contract, _registry_tables,
                                    check_pinned_robot, flat_action, review_prompt_paths, sliced_action,
                                    task_horizon)
from oeh_policy.robocasa365_review import (BASE_SCALE, PROPOSAL_FRAME, RoboCasa365ReviewMethod, base_motion,
                                           check_review_workspace, heading_deg)
from oeh_policy.runtime import Runtime
from oeh_policy.single_arm import matrix_rotvec, rotvec_matrix
from oeh_policy.teacher import PROMPT_DIR, prompt_dir, prompt_identity, prompt_text, task_context

from test_review_mode import KEY, FakeTeacher, assessment, secret_free

REPOSITORY = Path(__file__).resolve().parents[3]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FIXTURES = Path(__file__).resolve().parents[2] / "oeh-eval/tests/fixtures/robocasa365"
REGISTRY = FIXTURES / "robocasa/robocasa/utils/dataset_registry.py"
WORKSPACE = {"bounds_frame": "base_centred_world_axes", "workspace_bounds_m": [[-1.1, 1.1], [-1.1, 1.1], [-.8, 1.45]],
             "bounds_source": "synthetic fixture"}
TASK = "OpenDrawer"
INSTRUCTION = "Open the drawer."
DOWN = rotvec_matrix([math.pi, 0, 0])  # the hand pointing down, in the base frame
needs_kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


def xyzw(matrix) -> list[float]:
    w, x, y, z = matrix_quat(matrix)
    return [float(x), float(y), float(z), float(w)]


class Plant:
    """PandaOmron as RoboCasa365's gym wrapper reports it, kinematically: the base centre's world pose (where the arm is
    mounted), the grip site's pose in the base frame and the two finger joints. One native action12 moves the arm's
    goal by the OSC_POSE delta in the base frame (0.05 m and 0.5 rad per unit; arm mode from the measured pose, base
    mode from the previous goal), the arm toward it with a first-order lag, the base by its forward and side velocity
    (1 m/s per unit) and yaw rate (1.5 rad/s per unit) for one 0.05 s step, the torso by up to 5 cm, and the fingers 4 mm
    a step toward the commanded end (about ten steps from open to closed)."""

    def __init__(self, base=(1.0, 2.0, .7), heading=90.0, arm=(.5, 0., .3), finger=.0208, lag=1.0):
        self.base = np.asarray(base, dtype=float)
        self.yaw = math.radians(heading)
        self.p, self.r = np.asarray(arm, dtype=float), DOWN.copy()
        self.goal_p, self.goal_r = self.p.copy(), self.r.copy()
        self.finger, self.lag, self.steps = finger, lag, 0

    def rotation(self):
        return rotvec_matrix([0, 0, self.yaw])

    def world(self):
        """The grip site's world position."""
        return self.base + self.rotation() @ self.p

    def native(self):
        image = lambda offset: ((np.arange(8 * 8 * 3).reshape(8, 8, 3) + offset + 3 * self.steps) % 256).astype(np.uint8)
        return {"video.robot0_agentview_left": image(0), "video.robot0_eye_in_hand": image(50),
                "video.robot0_agentview_right": image(100),
                "state.base_position": self.base.astype(np.float32),
                "state.base_rotation": np.float32(xyzw(self.rotation())),
                "state.end_effector_position_relative": self.p.astype(np.float32),
                "state.end_effector_rotation_relative": np.float32(xyzw(self.r)),
                "state.gripper_qpos": np.float32([self.finger, -self.finger]),
                "annotation.human.task_description": INSTRUCTION,
                # canaries: nothing but the released client's fields may reach a policy, its record or a prompt
                "evaluator_only": {"layout_id": "SECRET", "success": "SECRET"}}

    def take(self, action):
        a = np.asarray(action, dtype=float)
        assert a.shape == (12,) and a[6] in (-1, 1) and a[11] in (-1, 1)
        origin_p, origin_r = (self.goal_p, self.goal_r) if a[11] > 0 else (self.p, self.r)
        self.goal_p = origin_p + .05 * np.clip(a[0:3], -1, 1)
        self.goal_r = rotvec_matrix(.5 * np.clip(a[3:6], -1, 1)) @ origin_r
        self.p = self.p + self.lag * (self.goal_p - self.p)
        self.r = rotvec_matrix(self.lag * matrix_rotvec(self.goal_r @ self.r.T)) @ self.r
        forward, side, yaw, torso = np.clip(a[7:11], -1, 1) * np.asarray(BASE_SCALE)
        heading = self.rotation()
        self.base[:2] += .05 * (forward * heading[:2, 0] + side * heading[:2, 1])
        self.yaw += .05 * yaw
        self.base[2] += torso
        self.finger += float(np.clip((0.0 if a[6] > 0 else .04) - self.finger, -.004, .004))
        self.steps += 1


def review_config(tmp_path, url="http://127.0.0.1:9/v1", kernel="kernel", **review):
    """A synthetic RoboCasa365 review configuration with a Responses API teacher whose key lives in a file."""
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir(exist_ok=True)
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    return {"schema": "oeh.policy.v1", "benchmark": "robocasa365", "embodiment": "mobile_arm_eef12", "mode": "review",
            "kernel": str(kernel), "repository": str(REPOSITORY), "output": str(tmp_path / "attempt"),
            "model_id": "synthetic-openwam-fixture", "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64,
            "identity_files": {}, "max_chunk_steps": 4, "native_step_limit": 750, "wall_seconds": 60,
            "decision_seconds": 5, "gripper_state_semantics": "measured_finger_joints", "data_kind": "synthetic",
            "action_limits": {"native_action": "robocasa365_action12", "finite": True},
            "review_workspace": copy.deepcopy(WORKSPACE),
            "review": {"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
                       "task": TASK, "control_hz": CONTROL_HZ,
                       "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                   "base_url": url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                                   "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
                       **review},
            "robocasa365": {"task": TASK, "split": "pretrain", "seed": 0}}


class FixtureContract(RoboCasa365Contract):
    """The reviewed contract; the pinned-source identity check needs the real checkouts."""

    def check_native(self, cfg):
        pass


def state_of(plant):
    return RoboCasa365Contract().project_state(plant.native())


def intent(mode, steps, **extra):
    return {"observation_id": "o", "candidate_id": "c", "mode": mode, "steps": steps, "reason": "r", **extra}


def chunk(rows=4, forward=.4, arm=(.1, 0, 0), mode=-1.0):
    """OpenWAM rows: the grip site 5 mm a row along the base's x, the base forward 2 cm a step, the gripper open."""
    return [np.float32([*arm, 0, 0, 0, -1, forward, 0, 0, 0, mode]) for _ in range(rows)]


def method(tmp_path):
    cfg = RoboCasa365Contract().check_policy(review_config(tmp_path))
    return RoboCasa365ReviewMethod(cfg)


def run(rows, plant, m=None):
    """The official loop over one admitted correction: the first row, then each following row from the newest
    achieved state."""
    executed = []
    for index in range(rows.total):
        row = rows[0] if index == 0 else rows.follow(state_of(plant))
        executed.append(np.asarray(row, dtype=np.float32))
        plant.take(row)
        if m is not None:
            m.acknowledged(row)
    return executed


# ---------------------------------------------------------------- contract and workspace

def test_the_review_workspace_is_a_box_around_the_mobile_base():
    assert check_review_workspace(WORKSPACE)["workspace_bounds_m"] == WORKSPACE["workspace_bounds_m"]
    for change in ({"bounds_frame": "robocasa_world"}, {"workspace_bounds_m": [[.1, 1.1], [-1.1, 1.1], [-.8, 1.45]]},
                   {"bounds_source": f"{PLACEHOLDER}: derive"}, {"bounds_source": " "}, {"extra": True},
                   {"workspace_bounds_m": [[-1.1, 1.1], [-1.1, 1.1]]}):
        with pytest.raises(ValueError):
            check_review_workspace({**WORKSPACE, **change})
    with pytest.raises(ValueError, match="review_workspace"):
        check_review_workspace(None)


def test_the_contract_binds_review_mode_and_refuses_what_robocasa365_does_not_run(tmp_path):
    contract = RoboCasa365Contract()
    bound = contract.check_policy(review_config(tmp_path))
    assert (contract.mode, contract.review_rows) == ("review", 4)
    assert bound["review"]["control_hz"] == CONTROL_HZ == 20.0 and bound["review"]["teacher"]["max_invalid"] == 6
    assert contract.review_cameras == ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
    cfg = review_config(tmp_path)
    for change in ({"brain": {"provider": "codex"}}, {"escalation": {}}, {"primitives": {}}, {"mode": "fast"},
                   {"max_chunk_steps": 0}, {"gripper_state_semantics": "previous_command"},
                   {"first_decision_seconds": 30}, {"checkpoint_sha256": "A" * 64}, {"benchmark": "robotwin"},
                   {"embodiment": "single_arm_eef"},
                   {"review": {**cfg["review"], "control_hz": 25}},
                   {"review": {**cfg["review"], "task": "CloseFridge"}},  # not the episode's task
                   {"review": {**cfg["review"], "task": None}},
                   {"review": {**cfg["review"], "guard": {"enforce": True}}},
                   {"review": {**cfg["review"], "schedule": "on_stall", "on_stall": {}}},
                   {"review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}},
                   {"review_workspace": None}, {"review": None}):
        with pytest.raises(ValueError):
            RoboCasa365Contract().check_policy({**cfg, **change})
    unnoted = review_config(tmp_path)
    unnoted["review"]["task"] = unnoted["robocasa365"]["task"] = "PickPlaceCounterToSink"  # no note: not a target
    with pytest.raises(ValueError, match="no note"):
        RoboCasa365Contract().check_policy(unnoted)
    leaked = copy.deepcopy(cfg)
    leaked["review"]["teacher"]["api_key_file"] = KEY
    with pytest.raises(ValueError, match="never contain a key"):
        RoboCasa365Contract().check_policy(leaked)


def test_review_identity_pins_the_robocasa365_prompt_files(tmp_path):
    paths = review_prompt_paths()
    assert [path.name for path in paths] == ["SKILL.md", "gate_prompt.md", "teacher_context.md", "task_context.json"]
    assert paths[1] == (PROMPT_DIR / "gate_prompt.md").resolve()  # the shared gate prompt, verbatim
    assert all(path.parent == prompt_dir("robocasa365").resolve() for path in paths if path.name != "gate_prompt.md")
    cfg = RoboCasa365Contract().check_policy(review_config(tmp_path))
    with pytest.raises(ValueError, match="teacher prompt file SKILL.md"):
        RoboCasa365Contract().check_native(cfg)


def test_the_pinned_robot_is_what_the_port_assumes(tmp_path):
    facts = check_pinned_robot(FIXTURES / "robocasa", FIXTURES / "robosuite")
    assert facts["control_hz"] == 20.0 and facts["arm_input"] == ["delta", "base", -1, 1]
    assert facts["base_velocity"] == [[-1.0, 1.0], [-1.0, 1.0], [-1.5, 1.5]] and facts["torso_step_m"] == .05
    assert facts["finger_gap_m"] == .08 and facts["torso_range_m"] == [0.0, .34]
    for relative, old, new in (("robocasa/robocasa/environments/kitchen/kitchen.py", "control_freq=20,",
                                "control_freq=40,"),
                               ("robosuite/robosuite/controllers/config/robots/default_pandaomron.json",
                                '"input_ref_frame": "base"', '"input_ref_frame": "world"'),
                               ("robosuite/robosuite/models/assets/bases/omron_mobile_base.xml",
                                'ctrlrange="-1.50 1.50"', 'ctrlrange="-3.00 3.00"')):
        copy_root = tmp_path / relative.split("/")[0] / "copy"
        if copy_root.exists():
            shutil.rmtree(copy_root)
        roots = {"robocasa": FIXTURES / "robocasa", "robosuite": FIXTURES / "robosuite"}
        shutil.copytree(FIXTURES / relative.split("/")[0], copy_root)
        path = copy_root / relative.split("/", 1)[1]
        text = path.read_text(encoding="utf-8")
        assert old in text, relative
        path.write_text(text.replace(old, new), encoding="utf-8")
        roots[relative.split("/")[0]] = copy_root
        with pytest.raises(ValueError, match="differs from what the RoboCasa365 port assumes"):
            check_pinned_robot(roots["robocasa"], roots["robosuite"])


def test_horizons_and_the_50_targets_come_from_the_pinned_registry():
    assert task_horizon(REGISTRY, "OpenDrawer") == 750 and task_horizon(REGISTRY, "SearingMeat") == 4350
    assert task_horizon(REGISTRY, "NavigateKitchen") == 450 and task_horizon(REGISTRY, "WashLettuce") == 1650
    with pytest.raises(ValueError, match="neither dataset table"):
        task_horizon(REGISTRY, "NoSuchTask")
    groups = _registry_tables(REGISTRY)["TARGET_TASKS"]
    assert {name: len(tasks) for name, tasks in groups.items()} == {"atomic_seen": 18, "composite_seen": 16,
                                                                    "composite_unseen": 16}
    listed = [line.split("#")[0].strip() for line in (FIXTURES / "OpenWAM/benchmarks/robocasa365/target_tasks.txt")
              .read_text(encoding="utf-8").splitlines()]
    assert sorted(item for item in listed if item) == sorted(sum(groups.values(), []))


# ---------------------------------------------------------------- the method on a mobile base

def test_the_packet_carries_the_base_and_the_proposals_base_motion(tmp_path):
    m, plant = method(tmp_path), Plant()
    state = state_of(plant)
    m.seed(state)
    packet = m.packet_state(chunk(), state)
    assert list(packet) == ["current_eef", "mobile_base", "episode_start_eef", "home_offset", "student_proposal"]
    assert packet["mobile_base"] == {"position": [1.0, 2.0, .7], "heading_deg": 90.0, "moved_since_start_m": 0.0,
                                     "turned_since_start_deg": 0.0}
    current = packet["current_eef"]["left"]
    # the grip site 0.5 m ahead of a base that faces world +y
    np.testing.assert_allclose(current["position"], [1.0, 2.5, 1.0], atol=1e-4)
    assert current["gripper_command"] == 1.0 and current["gripper_measured_opening"] == pytest.approx(.52)
    assert set(packet["current_eef"]) == {"left"}
    proposal = packet["student_proposal"]
    assert proposal["frame"] == PROPOSAL_FRAME and proposal["rows"] == 4
    assert proposal["base_motion"] == {"forward_m": .08, "side_m": 0.0, "turn_deg": 0.0, "torso_m": 0.0,
                                       "rows_in_base_mode": 0}
    # The table is the arm relative to the base, placed at the base's current pose: 5 mm a row along world +y.
    np.testing.assert_allclose([row[2] for row in proposal["table"]], [2.505, 2.51, 2.515, 2.52], atol=1e-4)
    assert m.packet_state([], state)["student_proposal"]["rows"] == 0
    plant.take(chunk(1, forward=1.0, mode=1.0)[0])  # drive 5 cm forward, in base mode
    moved = m.packet_state(chunk(), state_of(plant))["mobile_base"]
    assert moved["moved_since_start_m"] == pytest.approx(.05, abs=1e-4) and moved["heading_deg"] == 90.0
    turning = [np.float32([0, 0, 0, 0, 0, 0, -1, 0, 0, 1, .4, 1])] * 2
    assert base_motion(turning) == {"forward_m": 0.0, "side_m": 0.0, "turn_deg": round(math.degrees(.15), 1),
                                    "torso_m": .04, "rows_in_base_mode": 2}
    assert base_motion([np.float32([0] * 6 + [-1, 3, -2, 0, 0, -1])])["forward_m"] == .05  # clipped as the base does
    assert heading_deg(rotvec_matrix([0, 0, -math.pi / 2])) == -90.0


def test_student_rows_leave_unchanged_and_corrections_hold_the_base(tmp_path):
    m, plant = method(tmp_path), Plant()
    m.seed(state_of(plant))
    candidate = chunk()
    rows = m.rows(intent("student", 3), candidate, state_of(plant))
    assert [row.tobytes() for row in rows] == [row.tobytes() for row in candidate[:3]]
    assert not isinstance(rows, FollowingRows)
    hold = m.rows(intent("hold", 1), candidate, state_of(plant))
    assert isinstance(hold, FollowingRows) and hold.total == 1
    np.testing.assert_allclose(hold[0], [0, 0, 0, 0, 0, 0, -1, *RC365_HOLD], atol=1e-6)  # still, open, base held
    start = plant.world()
    target = [float(v) for v in start + [.03, 0, 0]]  # 3 cm along world +x: the base's -y (it faces world +y)
    eef = m.rows(intent("eef", 2, target={"left": {"position": target,
                                                  "quaternion_wxyz": matrix_quat(plant.rotation() @ plant.r).tolist(),
                                                  "gripper_closed": True}}), candidate, state_of(plant))
    executed = run(eef, plant, m)
    np.testing.assert_allclose(executed[0][:3], [0, -.4, 0], atol=1e-5)  # 2 cm along the base's -y
    assert all(row[6] == 1.0 and row[7:].tolist() == list(RC365_HOLD) for row in executed)
    np.testing.assert_allclose(plant.world(), start + [.03, 0, 0], atol=1e-5)
    np.testing.assert_allclose(plant.base, [1.0, 2.0, .7], atol=1e-9)  # the base never moved
    edit = m.rows(intent("edit", 2, edit={"left": {"delta_position": [0, 0, .01], "delta_rotation_vector": [0, 0, 0],
                                                  "gripper": "open"}}), candidate, state_of(plant))
    targets = m.executed_rows(edit, state_of(plant))
    proposal = m.space.review_rows(candidate, state_of(plant))
    np.testing.assert_allclose(targets[1]["left_ee_pose"][:3], proposal[1]["left_ee_pose"][:3] + [0, 0, .01],
                               atol=1e-6)
    executed = run(edit, plant, m)
    assert all(row[7:].tolist() == list(RC365_HOLD) and row[6] == -1.0 for row in executed)
    np.testing.assert_allclose(plant.base, [1.0, 2.0, .7], atol=1e-9)


def test_home_is_the_start_posture_where_the_base_now_stands(tmp_path):
    m, plant = method(tmp_path), Plant()
    m.seed(state_of(plant))
    for row in chunk(6, forward=1.0, arm=(0, .2, -.2)):  # OpenWAM drives 30 cm and moves the arm
        plant.take(row)
    for row in [np.float32([0, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, -1])] * 4:  # and turns the base 17 degrees left
        plant.take(row)
    state = state_of(plant)
    packet = m.packet_state(chunk(), state)
    start_here = plant.base + plant.rotation() @ np.array([.5, 0, .3])
    np.testing.assert_allclose(packet["episode_start_eef"]["left"]["position"], start_here, atol=1e-4)
    assert packet["mobile_base"]["turned_since_start_deg"] == pytest.approx(math.degrees(.3), abs=.1)
    home = m.rows(intent("home", 32), chunk(), state)
    run(home, plant)
    np.testing.assert_allclose(plant.p, [.5, 0, .3], atol=1e-4)  # back at the start posture relative to the base
    np.testing.assert_allclose(plant.world(), start_here, atol=1e-4)


def test_correction_rows_stay_in_the_box_around_the_base(tmp_path):
    m, plant = method(tmp_path), Plant()
    m.seed(state_of(plant))
    for row in chunk(40, forward=1.0, arm=(0, 0, 0)):  # the base drives 2 m along world +y
        plant.take(row)
    state = state_of(plant)
    m.packet_state(chunk(), state)  # the review frame follows the base at the next decision
    np.testing.assert_allclose(m.bounds("left"), np.asarray(plant.base)[:, None] + np.asarray(WORKSPACE[
        "workspace_bounds_m"]), atol=1e-5)
    near =[float(v) for v in plant.world() + [0, 0, .03]]  # a lift where the base now stands: accepted
    quaternion = matrix_quat(plant.rotation() @ plant.r).tolist()
    m.rows(intent("eef", 1, target={"left": {"position": near, "quaternion_wxyz": quaternion,
                                            "gripper_closed": False}}), chunk(), state)
    far = Plant(arm=(1.09, 0, .3))
    m2 = method(tmp_path)
    m2.seed(state_of(far))
    out = [float(v) for v in far.world() + [0, .03, 0]]  # 1.12 m ahead of the base: outside the box
    with pytest.raises(ValueError, match="outside the frozen workspace around the mobile base"):
        m2.rows(intent("eef", 1, target={"left": {"position": out, "quaternion_wxyz": quaternion,
                                                 "gripper_closed": False}}), chunk(), state_of(far))
    with pytest.raises(ValueError, match="unit wxyz"):
        m2.check_row({"left_ee_pose": [1, 2, 1, 0, 2, 0, 0], "left_ee_joint_state": [1]})


def test_the_ledger_starts_at_the_measured_opening_and_follows_commands(tmp_path):
    for finger, command in ((.0208, 1.0), (.015, 0.0), (.04, 1.0)):
        m = method(tmp_path)
        m.seed(state_of(Plant(finger=finger)))
        assert m.gripper_commands == {"left": command}
    m.acknowledged(np.float32([0] * 6 + [1, 0, 0, 0, 0, -1]))
    assert m.gripper_commands == {"left": 0.0}
    assert RoboCasa365Action12().openings(np.float32([0] * 6 + [-1] + [0] * 4 + [1])) == {"left": 1.0}


# ---------------------------------------------------------------- the prompt set

def test_the_prompt_set_covers_the_50_targets_and_names_no_model():
    data = json.loads((prompt_dir("robocasa365") / "task_context.json").read_text(encoding="utf-8"))
    groups = _registry_tables(REGISTRY)["TARGET_TASKS"]
    assert list(data["notes"]) == sum(groups.values(), [])  # registry order: atomic, composite seen, unseen
    assert "no_arm_return" not in data  # no RoboCasa check needs the arm back
    assert task_context(TASK, "robocasa365") == {"task": TASK, "process": data["notes"][TASK]}
    text = prompt_text(None, "robocasa365")
    assert text.startswith("# RoboCasa365 hybrid policy agent") and "this persistent agent" in " ".join(text.split())
    assert (PROMPT_DIR / "gate_prompt.md").read_text(encoding="utf-8") in text and "robodojo_execute" in text
    assert "The base moves only through OpenWAM's own rows." in text
    for view in ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right", "256×256", "320×256",
                 "160×128"):
        assert view in text, view
    for path in review_prompt_paths():
        named = re.findall(r"\bGPT\b|\bgpt-|\bClaude\b|\bGemini\b|\bAstra\b|\bLuna\b|\bSol\b|\bCodex\b",
                           path.read_text(encoding="utf-8"))
        assert not named or path.name == "gate_prompt.md", (path.name, named)
        # the teacher sees the review layout only, never the size of the evaluator's unified vector
        assert not re.search(r"\b80\b", path.read_text(encoding="utf-8")), path.name
    robodojo, robocasa = prompt_identity(), prompt_identity(None, "robocasa365")
    assert robocasa["files"]["gate_prompt.md"] == robodojo["files"]["gate_prompt.md"]
    assert robocasa["prompt_sha256"] != robodojo["prompt_sha256"]


# ---------------------------------------------------------------- the template

def _reach(robot: Path, gripper: Path) -> tuple[float, float]:
    """The shoulder's height above the mount and the grip site's largest distance from the shoulder, from the pinned
    Panda arm and gripper models (link1 onward, the hand and the grip site's offsets)."""
    def offsets(path, names):
        bodies = {body.get("name"): body for body in ET.parse(path).getroot().iter("body")}
        return [np.asarray([float(v) for v in bodies[name].get("pos").split()]) for name in names]
    shoulder = offsets(robot, ["link1"])[0][2]
    links = offsets(robot, ["link2", "link3", "link4", "link5", "link6", "link7", "right_hand"])
    tip = offsets(gripper, ["eef"])
    return float(shoulder), float(sum(np.linalg.norm(item) for item in links + tip))


def test_the_review_template_validates_once_the_pod_identities_are_filled(tmp_path):
    template = json.loads((EXAMPLES / "robocasa365-review.template.json").read_text(encoding="utf-8"))
    unfilled = [key for key, value in template["robocasa365"].items() if str(value).startswith("FILL_")]
    assert unfilled == ["checkpoint_file", "expected_checkpoint_sha256", "expected_normalization_sha256"]
    pinned = {"checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {}}
    contract = RoboCasa365Contract()
    cfg = contract.check_policy({**template, **pinned})
    assert (contract.mode, contract.review_rows, cfg["max_chunk_steps"]) == ("review", 32, 32)
    assert cfg["review"]["task"] == cfg["robocasa365"]["task"] == TASK
    assert cfg["native_step_limit"] == task_horizon(REGISTRY, TASK)
    assert cfg["robocasa365"]["split"] == "pretrain"
    frames = int(re.search(r"(?m)^num_frames:\s*(\d+)", (FIXTURES / "OpenWAM/configs/dataloader/robocasa365.yaml")
                           .read_text(encoding="utf-8")).group(1))
    assert cfg["max_chunk_steps"] == frames - 1
    review = cfg["review"]
    official = int(re.search(r"(?m)^request_timeout:\s*(\d+)", (
        FIXTURES / "OpenWAM/benchmarks/robocasa365/policy_config.yml").read_text(encoding="utf-8")).group(1))
    assert review["call_seconds"] + review["first_call_extra_seconds"] == official == 300
    assert (review["teacher"]["api"], review["teacher"]["model"], review["teacher"]["reasoning_effort"]) == (
        "codex_app_server", "gpt-6-astra", "xhigh")
    assert review["teacher"]["codex_accounts_file"] == "/workspace/oeh-campaign/codex-accounts-astra.txt"
    robotwin = json.loads((EXAMPLES / "robotwin-review.template.json").read_text(encoding="utf-8"))["review"]
    assert {key: value for key, value in template["review"].items() if key not in ("control_hz", "task")} == \
        {key: value for key, value in robotwin.items() if key not in ("control_hz", "task")}
    shoulder, reach = _reach(FIXTURES / "robosuite/robosuite/models/assets/robots/panda/robot.xml",
                             FIXTURES / "robosuite/robosuite/models/assets/grippers/panda_gripper.xml")
    assert (round(shoulder, 3), round(reach, 3)) == (.333, 1.083)
    box = cfg["review_workspace"]["workspace_bounds_m"]
    assert box[0][0] <= -reach and box[0][1] >= reach and box[1][0] <= -reach and box[1][1] >= reach
    assert box[2][0] <= shoulder - reach and box[2][1] >= shoulder + reach
    assert template["action_limits"] == {"native_action": "robocasa365_action12", "finite": True}


# ---------------------------------------------------------------- the candidate from the released client

class SyncServer:
    """OpenWAM's server as fa431ec runs it (openwam/deploy/executors/sync_executor.py): a chunk is generated only when
    the buffer is empty, one row is popped per request, and RESET empties the buffer. Each chunk's row k is the compact
    action15 [dxyz 0.1 * (k + 1) in x, rot6d identity, gripper open-scale +1, base forward 0.25 and the state's own
    base x, control -1], so a row tells which observation and chunk it came from."""

    def __init__(self, rows=32):
        from websockets.sync.server import serve
        self.rows, self.buffer, self.generated, self.messages = rows, [], 0, []

        def handler(socket):
            for raw in socket:
                message = json.loads(raw)
                self.messages.append(message["type"])
                if message["type"] == "ping":
                    socket.send(json.dumps({"type": "pong", "representation": "robocasa365"}))
                elif message["type"] == "reset":
                    self.buffer.clear()
                    socket.send(json.dumps({"type": "reset_ack"}))
                elif message["type"] == "obs":
                    assert set(message["images"]) == {"head_camera", "left_wrist_camera", "right_wrist_camera"}
                    if not self.buffer:
                        self.generated += 1
                        state = message["state"]
                        for index in range(self.rows):
                            self.buffer.append([.1 * (index + 1), 0, 0, 1, 0, 0, 0, 1, 0, 1, .25, 0, 0,
                                                state[10] / 10, -1])
                    socket.send(json.dumps({"type": "action", "action": self.buffer.pop(0)}))

        self.server = serve(handler, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.socket.getsockname()[1]

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=3)


@pytest.fixture
def released_client(tmp_path):
    """The vendored released client (XPolicyLab fa431ec benchmarks/robocasa365/openwam2robocasa365_interface.py),
    imported from a copy so its bytecode never lands beside the fixture."""
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    root = tmp_path / "OpenWAM"
    shutil.copytree(FIXTURES / "OpenWAM", root, ignore=shutil.ignore_patterns("__pycache__"))
    path = root / "benchmarks/robocasa365/openwam2robocasa365_interface.py"
    spec = importlib.util.spec_from_file_location("openwam2robocasa365_interface", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        if str(root) in sys.path:
            sys.path.remove(str(root))
        for name in [name for name in sys.modules if name == "benchmarks" or name.startswith("benchmarks.")]:
            del sys.modules[name]


def projected(plant):
    return RoboCasa365Contract().project_observation({"native": plant.native(), "instruction": INSTRUCTION})


def test_review_chunk_is_one_fresh_full_chunk_through_the_released_conversion(released_client):
    server = SyncServer()
    try:
        policy = released_client.OpenWAMRoboCasa365Policy(port=server.port)
        backend = OpenWAMBackend(policy, released_client)
        plant = Plant()
        backend.update_obs(projected(plant))
        first = backend.review_chunk(32)
        assert server.generated == 1 and len(first) == 32 and server.buffer == []
        assert all(row.dtype == np.float32 and row.shape == (12,) for row in first)
        # The released bridge: dxyz clipped, rot6d identity -> no rotation, the open-scale +1 -> gripper_close -1,
        # base4 then control mode; row k carries 0.1 (k + 1) in x and the observed base x / 10 as its torso command.
        np.testing.assert_allclose([row[0] for row in first], np.clip(.1 * np.arange(1, 33), -1, 1), atol=1e-6)
        np.testing.assert_allclose(first[0][3:], [0, 0, 0, -1, .25, 0, 0, .1, -1], atol=1e-6)
        policy.act(backend.native_observation(), INSTRUCTION)  # the direct path's next request: a new chunk
        plant.base[0] = 3.0
        backend.update_obs(projected(plant))
        second = backend.review_chunk(32)  # RESET empties the 31 rows left, so this chunk is fresh, on this base
        assert server.generated == 3 and server.buffer == []
        np.testing.assert_allclose(second[0][10], .3, atol=1e-6)
        assert server.messages.count("reset") == 2 and server.messages.count("obs") == 65
        sliced = sliced_action(released_client, first[0])
        assert set(sliced) == set(released_client.ACTION_SLICES)
        assert flat_action(released_client, sliced).tobytes() == first[0].tobytes()
        with pytest.raises(ValueError):
            sliced_action(released_client, np.float32([0] * 6 + [.3] + [0] * 5))  # not a binarized gripper
        policy.close()
    finally:
        server.close()


# ---------------------------------------------------------------- the endpoint in the official loop's seat

def endpoint_config(tmp_path, monkeypatch, cfg, client):
    cfg["identity_files"] = {str(client): "fixture"}
    cfg["robocasa365"].update(official_client_path=str(client), openwam_root=str(client.parents[2]))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    sidecar = tmp_path / "events.jsonl"
    sidecar.touch()
    monkeypatch.setenv("OEH_POLICY_CONFIG", str(path))
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
    monkeypatch.setattr(RoboCasa365Contract, "check_native", lambda self, cfg: None)
    return path


def test_the_endpoint_refuses_an_official_loop_that_runs_another_episode(tmp_path, monkeypatch):
    from oeh_policy import robocasa365_entry
    client = (FIXTURES / "OpenWAM/benchmarks/robocasa365/openwam2robocasa365_interface.py").resolve()
    endpoint_config(tmp_path, monkeypatch, review_config(tmp_path), client)
    interface = type("Interface", (), {"__file__": str(client)})
    for run_cfg in ({"task": "CloseFridge", "split": "pretrain", "seed": 0},
                    {"task": TASK, "split": "target", "seed": 0}, {"task": TASK, "split": "pretrain", "seed": 7}):
        with pytest.raises(ValueError, match="differs from the frozen configuration"):
            robocasa365_entry.RoboCasa365Endpoint(object(), interface, run_cfg)
    other = type("Interface", (), {"__file__": str(tmp_path / "openwam2robocasa365_interface.py")})
    with pytest.raises(ValueError, match="must be the pinned one"):
        robocasa365_entry.RoboCasa365Endpoint(object(), other, {"task": TASK, "split": "pretrain", "seed": 0})


def test_a_codex_teacher_starts_with_the_endpoint_on_robocasa365s_prompt(tmp_path, monkeypatch):
    from oeh_policy import codex_teacher, robocasa365_entry
    started, runtimes = [], []

    def prestart(teacher, prompt):
        started.append((teacher["api"], prompt))
        future = concurrent.futures.Future()
        future.set_result(("client", {"preflight": "ok"}))
        return future

    class StubRuntime:
        def __init__(self, cfg, backend, **kwargs):
            runtimes.append(kwargs)
            self.calls, self.events, self.drain_cursor = 0, [{"kind": "stub_closed", "payload": {}}], 0

        async def start(self):
            return {"started": True}

        async def close(self, reason):
            return None

        async def drain_events(self):
            values, self.drain_cursor = self.events[self.drain_cursor:], len(self.events)
            return values

    cfg = review_config(tmp_path)
    cfg["review"]["teacher"] = {"api": "codex_app_server", "model": "synthetic-teacher", "reasoning_effort": "high",
                                "codex_accounts_file": str(tmp_path / "codex-accounts.txt"), "request_timeout_s": 10,
                                "max_attempts": 1, "retry_delays_s": [0]}
    client = (FIXTURES / "OpenWAM/benchmarks/robocasa365/openwam2robocasa365_interface.py").resolve()
    endpoint_config(tmp_path, monkeypatch, cfg, client)
    monkeypatch.setattr(codex_teacher, "prestart", prestart)
    monkeypatch.setattr(robocasa365_entry, "Runtime", StubRuntime)
    official = type("Official", (), {"closed": 0, "close": lambda self: setattr(self, "closed", self.closed + 1)})()
    interface = type("Interface", (), {"__file__": str(client)})
    endpoint = robocasa365_entry.RoboCasa365Endpoint(official, interface,
                                                     {"task": TASK, "split": "pretrain", "seed": 0})
    try:
        assert started == [("codex_app_server", prompt_text(None, "robocasa365"))]
        start = endpoint.teacher_start
        endpoint.reset()
        assert runtimes == [{"attempt_id": None, "contract": endpoint.contract, "teacher_start": start}]
        assert endpoint.teacher_start is None  # taken: the runtime owns it from here
        with pytest.raises(RuntimeError, match="one RoboCasa365 episode"):
            endpoint.reset()
    finally:
        endpoint.close()
    assert official.closed == 1  # the released client's connection closes with the endpoint
    sidecar = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["kind"] for row in sidecar] == ["stub_closed"]  # the runtime's remaining events reach the sidecar
    fatal = json.loads((tmp_path / "policy-fatal.json").read_text(encoding="utf-8"))
    assert "one episode" in fatal["reason"]  # the second reset says the endpoint can serve no further episode


# ---------------------------------------------------------------- end to end through the real kernel

class ReviewBackend:
    """OpenWAM on RoboCasa365 as review mode asks it: one whole chunk of native action12 rows on the current
    observation, each moving the grip site 5 mm along the base's x and driving the base 2 cm forward."""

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
        return chunk(rows)


async def official_calls(runtime, contract, plant, calls, bases=None):
    """The official loop's act() and env.step, ``calls`` times: one observation, one admitted action12, one step."""
    executed = []
    for _ in range(calls):
        await runtime.update_obs({"native": plant.native(), "instruction": INSTRUCTION})
        action = contract.validate_action(await runtime.next_action(), runtime.cfg["action_limits"])
        ticket = await runtime.before_action(action)
        plant.take(action)
        if bases is not None:
            bases.append(plant.base.copy())
        await runtime.after_action(ticket, action, contract.project_state(plant.native()), False)
        executed.append(action)
    return executed


def kinds(runtime, kind):
    return [event["payload"] for event in runtime.events if event["kind"] == kind]


def one_arm_fields(packet):
    current = packet["current_eef"]["left"]
    return {"edit": {"left": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}},
            "target": {"left": {"position": current["position"], "quaternion_wxyz": current["quaternion_wxyz"],
                               "gripper_closed": False}}}


@needs_kernel
async def test_robocasa365_review_decisions_run_through_the_kernel_and_only_openwam_drives(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **one_arm_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    def edit(packet, body):
        fields = one_arm_fields(packet)
        fields["edit"]["left"]["delta_position"] = [0, 0, .01]
        return {"request_id": packet["request_id"], "mode": "edit", "steps": 2, "reason": "a little higher",
                **fields, "assessment": assessment("failed")}

    def eef(packet, body):
        fields = one_arm_fields(packet)
        fields["target"]["left"]["position"] = [p + d for p, d in zip(packet["current_eef"]["left"]["position"],
                                                                     [.03, 0, 0])]
        fields["target"]["left"]["gripper_closed"] = True
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "toward the handle",
                **fields, "assessment": assessment(intent="misaligned")}

    teacher = FakeTeacher([student, edit, eef])
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, plant, contract, bases = ReviewBackend(), Plant(), FixtureContract(), []
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, plant, 7, bases)
    finally:
        await runtime.close()
        teacher.close()
    assert len(kinds(runtime, "teacher_packet")) == 3 and backend.chunks == 3
    assert backend.instructions == [INSTRUCTION] * 3
    proposals = kinds(runtime, "vla_full_proposal")
    # Student rows are OpenWAM's own native rows, base motion included, submitted one per official call.
    assert [row.tolist() for row in executed[:3]] == [np.float32(row).tolist() for row in proposals[0]["actions"][:3]]
    np.testing.assert_allclose([base[1] for base in bases[:3]], [2.02, 2.04, 2.06], atol=1e-6)
    # The edit and the eef rows move the arm only: base and torso still, arm mode.
    assert all(row[7:].tolist() == list(RC365_HOLD) for row in executed[3:7])
    np.testing.assert_allclose(bases[3:7], [bases[2]] * 4, atol=1e-9)
    np.testing.assert_allclose([row[2] for row in executed[3:5]], [.1, .1], atol=1e-4)  # +1 cm ramped over 2 rows
    np.testing.assert_allclose([row[1] for row in executed[5:7]], [-.4, -.2], atol=1e-4)  # world +x is the base's -y
    assert [float(row[6]) for row in executed[5:7]] == [1.0, 1.0] and float(executed[4][6]) == -1.0
    assert len(kinds(runtime, "action_executed")) == 7 and not kinds(runtime, "review_harness_action")
    packets = [FakeTeacher.latest_packet(body) for body in teacher.requests]
    first = packets[0]
    assert first["task_context"] == task_context(TASK, "robocasa365")
    assert first["student_proposal"]["frame"] == PROPOSAL_FRAME and first["student_proposal"]["rows"] == 4
    assert first["student_proposal"]["base_motion"]["forward_m"] == .08
    assert first["mobile_base"]["heading_deg"] == 90.0 and set(first["current_eef"]) == {"left"}
    assert first["max_episode_steps"] == 750 and first["instruction"] == INSTRUCTION
    assert packets[1]["sim_time_s"] == round(3 / 20, 2) and packets[1]["mobile_base"]["moved_since_start_m"] == .06
    assert packets[1]["previous_result"]["executed_steps"] == 3
    # Review mode sends the benchmark's Review prompt set (18a4d4d73: the gen72 Review prompt, per benchmark).
    assert teacher.requests[0]["input"][0]["content"] == prompt_text(None, "robocasa365", review=True)
    images = [part for part in teacher.requests[0]["input"][1]["content"] if part["type"] == "input_image"]
    assert len(images) == 3 and "SECRET" not in json.dumps(teacher.requests)
    assert runtime.identity["review"]["teacher_prompt"] == prompt_identity(None, "robocasa365", ("left",), review=True)
    secret_free(Path(cfg["output"]))
    assert validate_attempt(Path(cfg["output"]))["integrity_ok"]


@needs_kernel
async def test_a_late_robocasa365_teacher_gets_a_hold_row_that_keeps_the_base_still(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **one_arm_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, plant, contract, bases = ReviewBackend(), Plant(), FixtureContract(), []
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, plant, 3, bases)
    finally:
        await runtime.close()
        teacher.close()
    holds = kinds(runtime, "review_harness_action")
    assert holds and holds[0]["kind"] == "hold"
    np.testing.assert_allclose(executed[0], [0, 0, 0, 0, 0, 0, -1, *RC365_HOLD], atol=1e-6)
    np.testing.assert_allclose(bases[0], [1.0, 2.0, .7], atol=1e-9)  # held still for one native step
    assert any(base[1] > 2.01 for base in bases[1:])  # then the teacher's student rows drive


@needs_kernel
async def test_robocasa365_review_falls_back_to_openwams_rows_when_the_teacher_is_down(tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"], call_seconds=8)
    backend, plant, contract = ReviewBackend(), Plant(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await official_calls(runtime, contract, plant, 4)
    finally:
        await runtime.close()
        teacher.close()
    assert kinds(runtime, "review_harness_action")[-1]["kind"] == "fallback"
    proposal = kinds(runtime, "vla_full_proposal")[0]["actions"]
    assert [row.tolist() for row in executed] == [np.float32(row).tolist() for row in proposal]
    secret_free(Path(cfg["output"]))
