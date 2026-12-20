"""EBench's review port (oeh_policy.ebench, ebench_review, ebench_bounds): the contract bound to one frozen
configuration, the method on GenManip's ee_pose actions, the per-arm workspace boxes from the pinned files, the prompt
set, the template, the candidate taken from OpenWAM's released EBench driver, and review decisions (student, edit, eef,
a hold, the fallback) through the real kernel, one native ee_pose action per GenManip step as the released bridge loop
submits them. Both conditions end to end (the released bridge loop, a GenManip stand-in, the campaign's evidence) are
in python/oeh-eval/tests/test_ebench.py; its fixture host is reused here. No fixture result is a benchmark result."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading

import numpy as np
import pytest

from oeh_policy.ebench import (ACTION_LIMITS, GENMANIP_COMMIT, EBenchContract, OpenWAMBackend, import_official_bridge,
                               native_view, project, required_identity_paths, review_prompt_paths, task_settings)
from oeh_policy.ebench_boundary import native_action
from oeh_policy.ebench_bounds import KEYS, apply_pinned_bounds, derive_bounds
from oeh_policy.ebench_review import (BASE_COLUMNS, PROPOSAL_FRAME, EBenchReviewMethod, applied_base, base_view,
                                      check_review_workspace)
from oeh_policy.evidence import validate_attempt
from oeh_policy.profiles import PLACEHOLDER
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import PROMPT_DIR, prompt_dir, prompt_identity, prompt_text, task_context

from test_review_mode import KEY, FakeTeacher, assessment, empty_fields, secret_free

EVAL_TESTS = Path(__file__).resolve().parents[2] / "oeh-eval/tests"
sys.path.insert(0, str(EVAL_TESTS))
try:
    import ebench_fixture as fx
finally:
    sys.path.remove(str(EVAL_TESTS))

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LISTING = Path(__file__).resolve().parents[2] / "oeh-eval/ops/panel/ebench-generalist-instances-1958e37.json"
WORKSPACE = {"frame": "ebench_arm_base", "quaternion": "wxyz", "left_xyz_bounds": [[-.66, .66]] * 3,
             "right_xyz_bounds": [[-.66, .66]] * 3, "bounds_source": "synthetic fixture"}
TASK = fx.FAMILY
INSTRUCTION = fx.INSTRUCTION
QUARTER_TURN_Z = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]  # wxyz
STEP = [.004, 0.0, .25]  # the stand-in OpenWAM's base displacement per row: dx m, dy m, dyaw deg
HELD = [0.0, 0.0, 0.0]
needs_kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


def review_config(tmp_path, url="http://127.0.0.1:9/v1", kernel="kernel", **review):
    """A synthetic EBench review configuration on a 1/30 s task: the review workspace, a four-row chunk and a Responses
    API teacher whose key lives in a file."""
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir(exist_ok=True)
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    return {"schema": "oeh.policy.v1", "benchmark": "ebench", "embodiment": "dual_arm_mobile_ee", "mode": "review",
            "kernel": str(kernel), "repository": str(Path(__file__).resolve().parents[3]),
            "output": str(tmp_path / "attempt"), "model_id": "synthetic-openwam-ebench-fixture",
            "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {},
            "max_chunk_steps": 4, "native_step_limit": 40, "wall_seconds": 60, "decision_seconds": 5,
            "gripper_state_semantics": "measured", "data_kind": "synthetic", "action_limits": dict(ACTION_LIMITS),
            "review_workspace": copy.deepcopy(WORKSPACE),
            "ebench": {"config_path": fx.CONFIG_PATH, "task_name": fx.TASK_NAME, "seed": fx.SEED,
                       "physics_dt": 1 / 30, "send_state": True},
            "review": {"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
                       "task": TASK, "control_hz": 30.0,
                       "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                   "base_url": url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                                   "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
                       **review}}


class FixtureContract(EBenchContract):
    """The reviewed contract; the pinned-source identity check needs a frozen checkout (tested on the fixture host)."""

    def check_native(self, cfg):
        pass


class Robot:
    """GenManip's lift2 as the bridge sees it: each arm reaches its commanded pose exactly (in its own base frame), the
    fingers reach their targets and the base moves by the relative base_motion as GenManip clips it. The observation
    has GenManip's keys, including ones no policy reads."""

    def __init__(self, left=(.35, .15, .2), right=(.35, -.15, .2), fingers=(.044, .044, .044, .044),
                 base=(.5, -.2, .1)):
        self.left = [*left, 1.0, 0.0, 0.0, 0.0]
        self.right = [*right, *QUARTER_TURN_Z]
        self.fingers = list(fingers)
        self.base = list(base)

    def native(self):
        rgb = np.zeros((6, 8, 3), np.uint8)
        return {"video.overlook_camera_view": rgb, "video.left_camera_view": rgb + 1,
                "video.right_camera_view": rgb + 2, "video.overlook_depth_view": "SECRET",
                "state.ee_pose": [[self.left[:3], self.left[3:]], [self.right[:3], self.right[3:]]],
                "state.gripper": np.asarray(self.fingers), "state.base": np.asarray(self.base),
                "state.joints": "SECRET", "instruction": INSTRUCTION, "metric": "SECRET"}

    def projected(self):
        return project(self.native())

    def take(self, action):
        (left, left_q, left_f), (right, right_q, right_f) = native_action(action)["action"]
        self.left, self.right, self.fingers = left + left_q, right + right_q, left_f + right_f
        dx, dy, dyaw = applied_base(action)
        self.base = [self.base[0] + dx, self.base[1] + dy, self.base[2] + math.radians(dyaw)]


def native_row(state, dx=0.0, base=STEP):
    """An ee_pose action as OpenWAM's bridge builds it: both arms at the measured pose (the left wrist moved ``dx`` in
    x), the measured fingers and a base step."""
    arms = []
    for index, arm in enumerate(("left", "right")):
        pose = np.asarray(state[arm + "_ee_pose"], dtype=float)
        position = pose[:3].tolist()
        if arm == "left":
            position[0] += dx
        arms.append((position, pose[3:].tolist(), [float(v) for v in state["gripper"][2 * index:2 * index + 2]]))
    return {"action": arms, "control_type": "ee_pose", "is_rel": False, "base_motion": list(base), "base_is_rel": True}


# ---------------------------------------------------------------- contract, method, workspace

def test_the_review_workspace_is_one_box_per_arm_in_that_arms_base_frame():
    assert check_review_workspace(WORKSPACE)["left_xyz_bounds"] == WORKSPACE["left_xyz_bounds"]
    for change in ({"left_xyz_bounds": PLACEHOLDER}, {"bounds_source": f"{PLACEHOLDER}: derive"},
                   {"bounds_source": " "}, {"frame": "robotwin_world"}, {"frame": "env_relative_world"},
                   {"quaternion": "xyzw"}, {"right_xyz_bounds": [[1, 0], [-1, 1], [-1, 1]]}, {"extra": True}):
        with pytest.raises(ValueError):
            check_review_workspace({**WORKSPACE, **change})
    with pytest.raises(ValueError, match="review_workspace"):
        check_review_workspace(None)


def test_the_contract_binds_review_mode_and_refuses_what_ebench_does_not_run(tmp_path):
    contract = EBenchContract()
    bound = contract.check_policy(review_config(tmp_path))
    assert (contract.mode, contract.review_rows) == ("review", 4)
    assert bound["review"]["control_hz"] == 30.0 and bound["review"]["teacher"]["max_invalid"] == 6
    assert contract.review_cameras == ("cam_overlook", "cam_left_wrist", "cam_right_wrist")
    cfg = review_config(tmp_path)
    for change in ({"mode": "fast"}, {"mode": "hybrid"}, {"brain": {"provider": "codex"}}, {"escalation": {}},
                   {"primitives": {}}, {"max_chunk_steps": 0}, {"native_step_limit": 0},
                   {"gripper_state_semantics": "previous_command"}, {"embodiment": "dual_arm_ee16"},
                   {"action_limits": {"native_action": "ee16", "finite": True}},
                   {"action_limits": {**ACTION_LIMITS, "left_xyz_bounds": [[-1, 1]] * 3}},
                   {"checkpoint_sha256": "FILL_FROM_OBSERVED_MANIFEST"}, {"wall_seconds": math.inf},
                   {"review": {**cfg["review"], "control_hz": 60.0}},  # the table-top rate on a 1/30 s task
                   {"ebench": {**cfg["ebench"], "physics_dt": True}},
                   {"review": {**cfg["review"], "guard": {"enforce": True}}},
                   {"review": {**cfg["review"], "schedule": "on_stall", "on_stall": {}}},
                   {"review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}},
                   {"review_workspace": None}, {"review": None}):
        with pytest.raises(ValueError):
            EBenchContract().check_policy({**cfg, **change})
    leaked = copy.deepcopy(cfg)
    leaked["review"]["teacher"]["api_key_file"] = KEY
    with pytest.raises(ValueError, match="never contain a key"):
        EBenchContract().check_policy(leaked)
    # One native step is one physics step: the table-top task files step at 1/60 s, so their control_hz is 60.
    table = {**cfg, "ebench": {**cfg["ebench"], "physics_dt": 0.0166666667},
             "review": {**cfg["review"], "control_hz": 60.0}}
    assert EBenchContract().check_policy(table)["review"]["control_hz"] == 60.0


def test_the_projection_keeps_what_openwams_bridge_reads_and_gives_it_back_unchanged():
    robot = Robot(fingers=(.044, .040, .011, .013))
    native = robot.native()
    projected = project(native)
    assert set(projected) == {"vision", "state", "instruction"} and "SECRET" not in repr(projected)
    assert list(projected["vision"]) == ["cam_overlook", "cam_left_wrist", "cam_right_wrist"]
    assert {key: value.dtype for key, value in projected["state"].items()} == {
        "left_ee_pose": np.float64, "right_ee_pose": np.float64, "gripper": np.float64, "base": np.float64}
    view = native_view(projected)
    for key in ("video.overlook_camera_view", "video.left_camera_view", "video.right_camera_view"):
        assert view[key].tobytes() == native[key].tobytes()
    assert view["state.ee_pose"] == native["state.ee_pose"] and view["instruction"] == INSTRUCTION
    assert view["state.gripper"].tolist() == native["state.gripper"].tolist()
    assert view["state.base"].tolist() == native["state.base"].tolist()
    assert EBenchContract().project_state(projected["state"])["gripper"].tolist() == [.044, .040, .011, .013]
    for change, match in (({"instruction": " "}, "instruction"),
                          ({"video.left_camera_view": np.zeros((6, 8, 3), np.float32)}, "uint8 RGB"),
                          ({"state.ee_pose": [[.35, .15, .2], [1, 0, 0, 0]]}, "14 finite"),
                          ({"state.base": np.array([.5, np.nan, .1])}, "3 finite"),
                          ({"state.gripper": [.044] * 3}, "4 finite")):
        with pytest.raises(ValueError, match=match):
            project({**native, **change})


def test_the_method_keeps_openwams_rows_and_holds_the_base_in_its_own(tmp_path):
    contract = EBenchContract()
    cfg = contract.check_policy(review_config(tmp_path))
    method = contract.make_method(cfg)
    assert isinstance(method, EBenchReviewMethod) and method.arms == ("left", "right")
    state = contract.project_state(Robot(fingers=(.044, .044, .011, .011)).projected()["state"])
    method.seed(state)
    # No gripper command is observed: the ledger starts at the measured opening, mean finger / 0.044 m.
    assert method.gripper_commands == {"left": 1.0, "right": pytest.approx(.25)}
    assert method.base_start == [.5, -.2, 5.73]
    far = native_row(state, dx=5.0)  # far outside the box: OpenWAM's own row is still executed as it came
    candidate = [far, native_row(state, dx=.005, base=[.03, -.02, 2.5])]
    ids = {"observation_id": "o", "candidate_id": "c", "reason": "aligned"}
    rows = method.rows({**ids, "mode": "student", "steps": 2}, candidate, state)
    assert rows == [native_action(row) for row in candidate] and rows[0]["base_motion"] == STEP
    assert all(row is not source for row, source in zip(rows, candidate))

    # A correction's rows hold the base and keep each arm in its own frame.
    edit = {"left": {"delta_position": [0, 0, .01], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"},
            "right": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "closed"}}
    edited = method.rows({**ids, "mode": "edit", "steps": 2, "edit": edit}, [native_row(state)] * 2, state)
    assert [row["base_motion"] for row in edited] == [HELD, HELD]
    np.testing.assert_allclose([row["action"][0][0][2] for row in edited], [.205, .21], atol=1e-6)
    np.testing.assert_allclose(edited[1]["action"][1][1], QUARTER_TURN_Z, atol=1e-6)  # wxyz stays wxyz
    assert [row["action"][1][2] for row in edited] == [[0.0, 0.0]] * 2 and edited[0]["action"][0][2] == [.044, .044]
    target = {arm: {"position": list(np.asarray(state[arm + "_ee_pose"][:3], float)),
                    "quaternion_wxyz": list(np.asarray(state[arm + "_ee_pose"][3:], float)),
                    "gripper_closed": False} for arm in ("left", "right")}
    target["right"]["position"][2] += .03
    eef = method.rows({**ids, "mode": "eef", "steps": 2, "target": target}, candidate, state)
    assert [row["base_motion"] for row in eef] == [HELD, HELD] and all(row["base_is_rel"] is True for row in eef)
    np.testing.assert_allclose([row["action"][1][0][2] for row in eef], [.22, .23], atol=1e-6)  # 2 cm per row
    assert [row["action"][1][2] for row in eef] == [[.044, .044]] * 2  # gripper_closed false opens it
    hold = method.rows({**ids, "mode": "hold", "steps": 1}, candidate, state)[0]
    assert hold["base_motion"] == HELD and hold["action"][0][2] == [.044, .044]
    np.testing.assert_allclose(hold["action"][1][2], [.011, .011], atol=1e-6)  # the ledger's measured opening
    edge = contract.project_state(Robot(left=(.64, .15, .2)).projected()["state"])
    target["left"]["position"] = [.68, .15, .2]  # past the box's x edge 0.66: a correction is refused
    target["right"]["position"] = list(np.asarray(edge["right_ee_pose"][:3], float))
    with pytest.raises(ValueError, match="workspace"):
        method.rows({**ids, "mode": "eef", "steps": 2, "target": target}, candidate, edge)

    packet = method.packet_state(candidate, state)
    view = packet["student_proposal"]
    assert view["frame"] == PROPOSAL_FRAME and view["rows"] == 2 and view["columns"][-3:] == BASE_COLUMNS
    assert view["table"][0][-3:] == STEP and view["table"][1][-3:] == [.015, -.015, 1.0]  # as GenManip clips it
    assert view["diagnostics"]["base"] == {"net_displacement": [.019, -.015, 1.25]}
    assert packet["base"] == {"pose": [.5, -.2, 5.73], "start": [.5, -.2, 5.73]}
    assert packet["current_eef"]["right"]["gripper_measured_opening"] == .25
    assert packet["current_eef"]["right"]["gripper_command"] == .25
    empty = method.packet_state([], state)["student_proposal"]
    assert empty["rows"] == 0 and "base" not in empty["diagnostics"]
    executed = method.executed_rows(candidate, state)
    assert set(executed[0]) == {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}
    assert base_view([0, 0, -math.pi / 2]) == [0.0, 0.0, -90.0]


def test_task_settings_read_the_one_evaluation_config_of_a_pinned_task_file(tmp_path):
    path = tmp_path / "configs/tasks/ebench/x.yml"
    path.parent.mkdir(parents=True)
    path.write_text(fx.task_file("x_task", 2, 40))
    assert task_settings(tmp_path, "ebench/x", "x_task") == {"task_name": "x_task", "num_test": 2, "num_steps": 40,
                                                            "physics_dt": 1 / 30}
    path.write_text(fx.task_file("x_task", 1, 30, 0.0166666667))
    assert task_settings(tmp_path, "ebench/x", "x_task")["physics_dt"] == 0.0166666667
    two = fx.task_file("x_task", 1, 30) + "  - task_name: y_task\n    num_test: 1\n    num_steps: 30\n"
    for text, match in ((two, "exactly one evaluation config"), (fx.task_file("y_task", 1, 30), "not 'x_task'"),
                        (fx.task_file("x_task", 0, 30), "positive integer"),
                        (fx.task_file("x_task", 1, 30, -1), "physics_dt")):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            task_settings(tmp_path, "ebench/x", "x_task")


# ---------------------------------------------------------------- the frozen configuration on the fixture host

@pytest.fixture
def host(tmp_path):
    return fx.build(tmp_path / "host")


def frozen(host, tmp_path, name="policy.json"):
    kernel = tmp_path / "kernel"
    kernel.write_text("fixture kernel, never run")
    path = fx.oeh_config(host, tmp_path / name, kernel=str(kernel),
                         review=fx.review_block("http://127.0.0.1:9/v1", fx.key_file(tmp_path)))
    return json.loads(path.read_text())


def test_the_frozen_configuration_pins_genmanip_the_released_bridge_and_the_prompt_set(host, tmp_path):
    cfg = frozen(host, tmp_path)
    assert EBenchContract().validate_config(cfg)["ebench"]["source_commit"] == host.commit
    derived = derive_bounds(host.genmanip)
    assert cfg["review_workspace"] == {"frame": "ebench_arm_base", "quaternion": "wxyz",
                                       **{key: derived[key] for key in KEYS}}
    pinned = set(cfg["identity_files"])
    for path in (*required_identity_paths(cfg["ebench"]), *review_prompt_paths(), *derived["files"],
                 host.checkpoint / "config.yaml"):
        assert str(Path(path).resolve()) in pinned, path

    def refused(change, match):
        bad = copy.deepcopy(cfg)
        change(bad)
        with pytest.raises(ValueError, match=match):
            EBenchContract().validate_config(bad)

    refused(lambda c: c["identity_files"].pop(str((prompt_dir("ebench") / "SKILL.md").resolve())),
            "teacher prompt file SKILL.md")
    refused(lambda c: c["identity_files"].update({str(host.bridge.resolve()): "0" * 64}), "runtime identity mismatch")
    refused(lambda c: c["identity_files"].pop(str((host.genmanip / "ray_eval_server.py").resolve())),
            "OpenWAM's EBench bridge must be pinned")
    refused(lambda c: c.update(data_kind="simulation"), f"GenManip source must be {GENMANIP_COMMIT}")
    refused(lambda c: c["ebench"].update(send_state=False), "send_state must be true")
    refused(lambda c: c["ebench"].update(seed="002"), "not one of the task's 2 GenManip seeds")
    refused(lambda c: c.update(native_step_limit=41), "native step limit differs")
    refused(lambda c: (c["ebench"].update(physics_dt=1 / 60), c["review"].update(control_hz=60.0)),
            "physics_dt differs from the pinned GenManip task")
    refused(lambda c: c.update(checkpoint_sha256="c" * 64), "EBench checkpoint mismatch")
    refused(lambda c: c.update(normalization_sha256="d" * 64), "EBench normalizer mismatch")
    refused(lambda c: c["ebench"].update(expected_checkpoint_sha256="e" * 64), "released model identity mismatch")
    # A tracked GenManip file no identity file covers, edited after the freeze: the source patch differs.
    (host.genmanip / "configs/miscs/anygrasp.yml").write_text("default: {edited: true}\n")
    refused(lambda c: None, "source patch differs")


# ---------------------------------------------------------------- the workspace boxes from the pinned files

def test_the_workspace_box_is_the_r5a_chains_straight_reach_from_the_pinned_files(host):
    derived = derive_bounds(host.genmanip)
    chain = derived["chain"]
    assert chain["joints"] == [f"joint{index}" for index in range(1, 7)] and chain["reach"] == pytest.approx(.65)
    assert derived["left_xyz_bounds"] == derived["right_xyz_bounds"] == [[-.66, .66]] * 3
    source = derived["bounds_source"]
    assert [path.name for path in derived["files"]] == ["lift2.py", "r5a_left_arm.yml", "r5a_fixture.urdf"]
    for path in derived["files"]:
        assert f"sha256={fx.sha(path)}" in source
    assert "base_link base_link, ee_link link6" in source and "reach 0.6500 m" in source

    lift2 = host.genmanip / "genmanip/extensions/robots/default/r5a/lift2.py"
    curobo = host.genmanip / "saved/assets/miscs/curobo/R5a/r5a_left_arm.yml"
    urdf = host.genmanip / "saved/assets/robots/r5a/r5a_fixture.urdf"
    edits = ((lift2, "right_planner = CuroboPlanner(lift2_cfg", "right_planner = OtherPlanner(lift2_cfg",
              "no longer has the right planner statement"),
             (curobo, '"${ASSETS_DIR}/robots', '"robots', "relative without"),
             (curobo, "ee_link: link6", "ee_link: link9", "no chain from base_link to link9"),
             (urdf, 'type="revolute"', 'type="floating"', "unsupported joint type"))
    for path, old, new, match in edits:
        original = path.read_text()
        path.write_text(original.replace(old, new, 1))
        try:
            with pytest.raises(ValueError, match=match):
                derive_bounds(host.genmanip)
        finally:
            path.write_text(original)
    urdf.unlink()
    with pytest.raises(ValueError, match="is missing"):
        derive_bounds(host.genmanip)


def test_typed_bounds_must_be_the_derivation(host):
    cfg = {"ebench": {"root": str(host.genmanip)}, "review_workspace": copy.deepcopy(WORKSPACE)}
    with pytest.raises(ValueError, match=f"leave it {PLACEHOLDER}"):
        apply_pinned_bounds(cfg)
    derived = derive_bounds(host.genmanip)
    cfg["review_workspace"].update({key: derived[key] for key in KEYS})
    assert apply_pinned_bounds(cfg) == derived["files"]  # the derivation itself, typed in, is accepted
    assert apply_pinned_bounds({"ebench": {"root": str(host.genmanip)}}) == []


# ---------------------------------------------------------------- the prompt set and the template

def test_the_prompt_set_covers_every_generalist_family_and_names_no_model():
    listing = json.loads(LISTING.read_text(encoding="utf-8"))
    families = {item["family"] for item in listing["task_files"]}
    data = json.loads((prompt_dir("ebench") / "task_context.json").read_text(encoding="utf-8"))
    assert sorted(data["notes"]) == sorted(families) and len(families) == 26
    assert task_context(TASK, "ebench") == {"task": TASK, "process": data["notes"][TASK]}
    paths = review_prompt_paths()
    assert [path.name for path in paths] == ["SKILL.md", "gate_prompt.md", "teacher_context.md", "task_context.json"]
    assert paths[1] == (PROMPT_DIR / "gate_prompt.md").resolve()  # the shared gate prompt, verbatim
    assert all(path.parent == prompt_dir("ebench").resolve() for path in paths if path.name != "gate_prompt.md")
    text = prompt_text(None, "ebench")
    assert text.startswith("# EBench hybrid policy agent") and "robodojo_execute" in text
    assert (PROMPT_DIR / "gate_prompt.md").read_text(encoding="utf-8") in text
    for path in paths:
        named = re.findall(r"\bGPT\b|\bgpt-|\bClaude\b|\bGemini\b|\bAstra\b|\bLuna\b|\bSol\b|\bCodex\b",
                           path.read_text(encoding="utf-8"))
        assert not named or path.name == "gate_prompt.md", (path.name, named)
    robodojo, ebench = prompt_identity(), prompt_identity(None, "ebench")
    assert ebench["files"]["gate_prompt.md"] == robodojo["files"]["gate_prompt.md"]
    assert ebench["prompt_sha256"] != robodojo["prompt_sha256"] and ebench["tool_sha256"] == robodojo["tool_sha256"]


def test_the_review_template_validates_once_its_bounds_come_from_the_pinned_files(host):
    template = json.loads((EXAMPLES / "ebench-review.template.json").read_text(encoding="utf-8"))
    pinned = {"checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {}}
    with pytest.raises(ValueError, match="pinned sources"):
        EBenchContract().check_policy({**template, **pinned})
    template["ebench"]["root"] = str(host.genmanip)
    files = apply_pinned_bounds(template)
    assert template["review_workspace"]["left_xyz_bounds"] == derive_bounds(host.genmanip)["left_xyz_bounds"]
    assert files
    contract = EBenchContract()
    cfg = contract.check_policy({**template, **pinned})
    assert (contract.mode, contract.review_rows, cfg["max_chunk_steps"]) == ("review", 32, 32)
    review = cfg["review"]
    official = int(re.search(r"(?m)^request_timeout:\s*(\d+)", (
        fx.FIXTURES / "OpenWAM/benchmarks/ebench/policy_config.yml").read_text(encoding="utf-8")).group(1))
    # The episode's first call (OpenWAM's warm-up) gets what the released bridge allows that request.
    assert review["call_seconds"] + review["first_call_extra_seconds"] == official == 300
    # The same teacher, timings and decision limits as RoboTwin's review condition; only the task and rate differ.
    robotwin = json.loads((EXAMPLES / "robotwin-review.template.json").read_text(encoding="utf-8"))["review"]
    raw = json.loads((EXAMPLES / "ebench-review.template.json").read_text(encoding="utf-8"))["review"]
    assert {key: value for key, value in raw.items() if key not in {"task", "control_hz"}} == \
        {key: value for key, value in robotwin.items() if key not in {"task", "control_hz"}}
    assert (raw["task"], raw["control_hz"]) == (TASK, 30.0)
    assert template["action_limits"] == ACTION_LIMITS  # OpenWAM's rows unbounded, GenManip's native action
    assert template["ebench"]["physics_dt"] == 1 / 30 and template["ebench"]["send_state"] is True


# ---------------------------------------------------------------- the candidate from the released driver

class SyncServer:
    """OpenWAM's server as fa431ec runs it (openwam/deploy/executors/sync_executor.py): a chunk is generated only when
    the buffer is empty, one row is popped per request, and RESET empties the buffer. A generated chunk is the
    request's raw-23 state with the left wrist moved 1 mm per row in x and a base step of 4 mm and 0.25 deg, so a row
    tells which observation and chunk it came from; every request's state is kept."""

    def __init__(self, rows=32):
        from websockets.sync.server import serve
        self.rows, self.buffer, self.generated, self.messages, self.states = rows, [], 0, [], []
        self.ack = "reset_ack"

        def handler(socket):
            for raw in socket:
                message = json.loads(raw)
                self.messages.append(message["type"])
                if message["type"] == "ping":
                    socket.send(json.dumps({"type": "pong"}))
                elif message["type"] == "reset":
                    self.buffer.clear()
                    socket.send(json.dumps({"type": self.ack}))
                elif message["type"] == "obs":
                    self.states.append(message["state"])
                    if not self.buffer:
                        self.generated += 1
                        for index in range(self.rows):
                            action = list(message["state"])
                            action[0] += .001 * (index + 1)
                            action[20:23] = STEP
                            self.buffer.append(action)
                    socket.send(json.dumps({"type": "action", "action": self.buffer.pop(0)}))

        self.server = serve(handler, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.socket.getsockname()[1]

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=3)


@pytest.fixture(scope="module")
def ebench_openwam(tmp_path_factory):
    """The vendored OpenWAM source, copied: importing it writes bytecode beside the copy, never into the fixture."""
    target = tmp_path_factory.mktemp("openwam-ebench") / "OpenWAM"
    shutil.copytree(fx.FIXTURES / "OpenWAM", target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


@pytest.fixture
def released_bridge(ebench_openwam):
    """The vendored released bridge (XPolicyLab fa431ec benchmarks/ebench/openwam2ebench_interface.py)."""
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    root = str(ebench_openwam)
    sys.path.insert(0, root)
    try:
        yield import_official_bridge(ebench_openwam / "benchmarks/ebench/openwam2ebench_interface.py")
    finally:
        while root in sys.path:
            sys.path.remove(root)
        for name in [name for name in sys.modules if name == "benchmarks" or name.startswith("benchmarks.")]:
            del sys.modules[name]


def driver(official, server):
    return official.EBenchOpenWAMDriver(official.WSPolicyClient(f"ws://127.0.0.1:{server.port}", timeout=30),
                                        send_state=True)


def test_review_chunk_is_one_fresh_full_chunk_on_the_current_observation(released_bridge):
    official = released_bridge
    server, direct_server = SyncServer(), SyncServer()
    try:
        backend = OpenWAMBackend(driver(official, server))
        with pytest.raises(RuntimeError, match="observation missing"):
            backend.review_chunk(32)
        robot = Robot()
        backend.update_obs(robot.projected())
        first = backend.review_chunk(32)
        # The released driver starts its episode at the first candidate: RESET, then one chunk on this observation.
        assert server.messages[:2] == ["reset", "obs"] and server.generated == 1 and server.buffer == []
        assert len(first) == 32 and all(native_action(row) == row for row in first)
        np.testing.assert_allclose([row["action"][0][0][0] for row in first], .35 + .001 * np.arange(1, 33), atol=1e-6)
        np.testing.assert_allclose(first[0]["action"][1][1], QUARTER_TURN_Z, atol=1e-6)
        assert all(row["base_motion"] == pytest.approx(STEP) for row in first)
        assert server.states[0][20:23] == [0.0, 0.0, 0.0]  # no base history at the episode's first observation
        # The direct condition's driver on the same first observation sends the same request and gets the same row.
        direct = driver(official, direct_server)
        assert direct.act({**native_view(robot.projected()), "reset": True}) == first[0]
        assert direct_server.states == server.states[:1]

        # Two native steps later (the base moved 5 mm, then 5 mm and 1 deg) the next candidate is fresh: RESET
        # empties nothing left over, and the request carries the base step the direct driver would render there.
        robot.base = [.505, -.2, .1]
        backend.update_obs(robot.projected())
        robot.left[0], robot.base = .36, [.51, -.2, .1 + math.radians(1)]
        backend.update_obs(robot.projected())
        second = backend.review_chunk(32)
        assert server.generated == 2 and server.messages.count("reset") == 2 and server.messages.count("obs") == 64
        np.testing.assert_allclose(server.states[32][20:23], [.005, 0.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(second[0]["action"][0][0][0], .361, atol=1e-6)
        server.ack = "pong"
        with pytest.raises(RuntimeError, match="not acknowledged"):
            backend.review_chunk(32)
    finally:
        server.close()
        direct_server.close()


# ---------------------------------------------------------------- the driver starts a Codex teacher early

def test_a_codex_teacher_starts_with_the_driver_on_ebenchs_prompt_and_the_first_observation_takes_it(
        tmp_path, monkeypatch):
    from oeh_policy import codex_teacher, ebench_entry
    started, runtimes = [], []

    def prestart(teacher, prompt):
        started.append((teacher["api"], prompt))
        future = concurrent.futures.Future()
        future.set_result(("client", {"preflight": "ok"}))
        return future

    class StubRuntime:
        def __init__(self, cfg, backend, **kwargs):
            runtimes.append(kwargs)
            self.calls = 0

        async def start(self):
            return {"started": True}

        async def close(self, reason):
            return None

    cfg = review_config(tmp_path)
    cfg["review"]["teacher"] = {"api": "codex_app_server", "model": "synthetic-teacher", "reasoning_effort": "high",
                                "codex_accounts_file": str(tmp_path / "codex-accounts.txt"), "request_timeout_s": 10,
                                "max_attempts": 1, "retry_delays_s": [0]}
    bridge = (fx.FIXTURES / "OpenWAM/benchmarks/ebench/openwam2ebench_interface.py").resolve()
    cfg["identity_files"] = {str(bridge): "fixture"}
    cfg["ebench"]["official_bridge_path"] = str(bridge)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    sidecar = tmp_path / "events.jsonl"
    sidecar.touch()
    monkeypatch.setenv("OEH_POLICY_CONFIG", str(path))
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
    monkeypatch.delenv("OEH_EVAL_INTERNAL_CONFIG", raising=False)
    monkeypatch.delenv("EBENCH_RUN_ID", raising=False)
    monkeypatch.setattr(EBenchContract, "check_native", lambda self, cfg: None)
    monkeypatch.setattr(codex_teacher, "prestart", prestart)
    monkeypatch.setattr(ebench_entry, "Runtime", StubRuntime)
    released = []
    endpoint = ebench_entry.EBenchEndpoint(lambda south, send_state: released.append((south, send_state)), "south",
                                           send_state=True)
    try:
        assert started == [("codex_app_server", prompt_text(None, "ebench"))] and released == [("south", True)]
        start = endpoint.teacher_start
        endpoint.start()
        assert runtimes == [{"attempt_id": None, "contract": endpoint.contract, "teacher_start": start}]
        assert endpoint.teacher_start is None  # taken: the runtime owns it from here
        with pytest.raises(RuntimeError, match="one EBench episode per policy driver"):
            endpoint.start()
        with pytest.raises(RuntimeError, match="released reconnect"):
            endpoint.invalidate_episode()
    finally:
        endpoint.close_episode({"reason": "test"})
    with pytest.raises(ValueError, match="must send state"):
        ebench_entry.EBenchEndpoint(lambda south, send_state: None, "south", send_state=False)


# ---------------------------------------------------------------- end to end through the real kernel

class ReviewBackend:
    """OpenWAM on EBench as review mode asks it: one whole chunk of native ee_pose actions on the current observation,
    row k moving the left wrist (k + 1) * 5 mm in x and the base one STEP (fingers as measured)."""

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
        return [native_row(self.obs["state"], dx=.005 * (index + 1)) for index in range(rows)]


async def bridge_steps(runtime, contract, robot, steps):
    """The released bridge loop as oeh_policy.ebench_entry drives the runtime, ``steps`` times: one GenManip
    observation, one admitted ee_pose action, one native step."""
    executed = []
    for _ in range(steps):
        await runtime.update_obs({"native": robot.native()})
        action = contract.validate_action(await runtime.next_action(), runtime.cfg["action_limits"])
        ticket = await runtime.before_action(action)
        robot.take(action)
        await runtime.after_action(ticket, action, contract.project_state(robot.native()), False)
        executed.append(action)
    return executed


def kinds(runtime, kind):
    return [event["payload"] for event in runtime.events if event["kind"] == kind]


@needs_kernel
async def test_ebench_review_decisions_run_through_the_kernel_one_action_per_genmanip_step(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    def edit(packet, body):
        fields = empty_fields(packet)
        fields["edit"]["left"]["delta_position"] = [0, 0, .01]
        return {"request_id": packet["request_id"], "mode": "edit", "steps": 2, "reason": "lift a little higher",
                **fields, "assessment": assessment("failed")}

    def eef(packet, body):
        fields = empty_fields(packet)
        fields["target"]["right"]["position"] = [p + d for p, d in zip(packet["current_eef"]["right"]["position"],
                                                                      [0, 0, .03])]
        fields["target"]["right"]["gripper_closed"] = True
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "raise the right arm",
                **fields, "assessment": assessment(intent="misaligned")}

    teacher = FakeTeacher([student, edit, eef])
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await bridge_steps(runtime, contract, robot, 7)
    finally:
        await runtime.close()
        teacher.close()
    assert len(kinds(runtime, "teacher_packet")) == 3 and backend.chunks == 3
    assert backend.instructions == [INSTRUCTION] * 3
    proposals = kinds(runtime, "vla_full_proposal")
    # Student rows are OpenWAM's own native actions, unchanged, base motion included, one per GenManip step.
    assert executed[:3] == [native_action(row) for row in proposals[0]["actions"][:3]]
    np.testing.assert_allclose([row["action"][0][0][0] for row in executed[:3]], [.355, .36, .365], atol=1e-6)
    assert [row["base_motion"] for row in executed[:3]] == [STEP] * 3
    # The corrections hold the base: the edit ramps the left wrist +1 cm in z, the eef raises the right 2 cm per row
    # and closes its fingers.
    np.testing.assert_allclose([row["action"][0][0][2] for row in executed[3:5]], [.205, .21], atol=1e-6)
    np.testing.assert_allclose([row["action"][1][0][2] for row in executed[5:7]], [.22, .23], atol=1e-6)
    assert [row["action"][1][2] for row in executed[5:7]] == [[0.0, 0.0]] * 2
    assert executed[4]["action"][1][2] == [.044, .044] and executed[6]["action"][0][2] == [.044, .044]
    assert [row["base_motion"] for row in executed[3:]] == [HELD] * 4
    assert len(kinds(runtime, "action_executed")) == 7 and not kinds(runtime, "review_harness_action")
    first = FakeTeacher.latest_packet(teacher.requests[0])
    assert first["task_context"] == task_context(TASK, "ebench")
    assert first["student_proposal"]["frame"] == PROPOSAL_FRAME and first["student_proposal"]["rows"] == 4
    assert first["student_proposal"]["columns"][-3:] == BASE_COLUMNS
    assert first["max_episode_steps"] == 40 and first["instruction"] == INSTRUCTION
    assert first["base"] == {"pose": [.5, -.2, 5.73], "start": [.5, -.2, 5.73]}
    np.testing.assert_allclose(first["current_eef"]["right"]["quaternion_wxyz"], QUARTER_TURN_Z, atol=1e-5)
    second = FakeTeacher.latest_packet(teacher.requests[1])
    assert second["sim_time_s"] == round(3 / 30, 2)  # one native step is one 1/30 s physics step
    assert second["base"] == {"pose": [.512, -.2, 6.48], "start": [.5, -.2, 5.73]}
    # Review mode sends the benchmark's Review prompt set (18a4d4d73: the gen72 Review prompt, per benchmark).
    assert teacher.requests[0]["input"][0]["content"] == prompt_text(None, "ebench", review=True)
    images = [part for part in teacher.requests[0]["input"][1]["content"] if part["type"] == "input_image"]
    assert len(images) == 3 and "SECRET" not in json.dumps(teacher.requests)
    assert runtime.identity["review"]["teacher_prompt"] == prompt_identity(None, "ebench", ("left", "right"), review=True)
    secret_free(Path(cfg["output"]))
    assert validate_attempt(Path(cfg["output"]))["integrity_ok"]


@needs_kernel
async def test_a_late_ebench_teacher_gets_a_hold_action_that_keeps_the_base_still(tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"])
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await bridge_steps(runtime, contract, robot, 3)
    finally:
        await runtime.close()
        teacher.close()
    holds = kinds(runtime, "review_harness_action")
    assert holds and holds[0]["kind"] == "hold"
    hold = executed[0]  # the robot held still for one native step: arms at the measured pose, base not moved
    assert hold["base_motion"] == HELD and hold["action"][0][2] == [.044, .044]
    np.testing.assert_allclose(hold["action"][0][0], [.35, .15, .2], atol=1e-6)
    np.testing.assert_allclose(hold["action"][1][1], QUARTER_TURN_Z, atol=1e-6)
    assert any(row["base_motion"] == STEP for row in executed[1:])  # then the teacher's student rows


@needs_kernel
async def test_ebench_review_falls_back_to_openwams_rows_when_the_teacher_is_down(tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    cfg = review_config(tmp_path, teacher.url, os.environ["OEH_TEST_KERNEL"], call_seconds=8)
    backend, robot, contract = ReviewBackend(), Robot(), FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        executed = await bridge_steps(runtime, contract, robot, 4)
    finally:
        await runtime.close()
        teacher.close()
    assert kinds(runtime, "review_harness_action")[-1]["kind"] == "fallback"
    proposal = kinds(runtime, "vla_full_proposal")[0]["actions"]
    assert executed == [native_action(row) for row in proposal]
    secret_free(Path(cfg["output"]))
