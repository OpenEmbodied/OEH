"""VLABench's review port: the absolute end-effector action space, the workspace derived from the pinned files, the
contract and frozen review config, the single-arm review method, the backend over the released client, and the
prompt set (oeh_policy.action_space.VLABenchEE, oeh_policy.vlabench_bounds, oeh_policy.vlabench,
oeh_policy.vlabench_review, oeh_policy.teacher/vlabench).

The pinned upstream files come from the evaluator tests' vendored copies (python/oeh-eval/tests/fixtures/vlabench:
VLABench cf588fe and XPolicyLab fa431ec's OpenWAM, checked against MANIFEST.json there). The end-to-end episode, the
released client against a server and the kernel are python/oeh-eval/tests/test_vlabench.py's.
"""
import ast
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

from oeh_policy import action_space, profiles, teacher
from oeh_policy import vlabench as vlabench_module
from oeh_policy.action_space import (SPACES, VLABenchEE, euler_xyz_matrix, matrix_euler_xyz, matrix_quat, quat_matrix,
                                     vlabench_row)
from oeh_policy.vlabench import (CAMERAS, CLIENT_SETTINGS, CONTROL_HZ, OpenWAMBackend, VLABenchContract,
                                 project_observation, review_prompt_paths, step_limit)
from oeh_policy.vlabench_bounds import PLACEHOLDER, apply_pinned_bounds, derive_bounds
from oeh_policy.vlabench_freeze import freeze
from oeh_policy.vlabench_review import (FRAME, PROPOSAL_FRAME, START_OPENING, VLABenchReviewMethod,
                                        check_review_workspace)

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "python/oeh-eval/tests/fixtures/vlabench"
ROOT = FIXTURES / "VLABench"  # the checkout root: the package is ROOT / "VLABench"
OPENWAM = FIXTURES / "OpenWAM"
TEMPLATE = REPO / "python/oeh-policy/examples/vlabench-review.template.json"
SPEC = REPO / "python/oeh-eval/examples/matrix/vlabench-review-panel50.yaml"
PANEL = REPO / "python/oeh-eval/examples/task-panel-vlabench-panel50.json"
BASE = [0.0, -0.4, 0.78]  # configs/robot_config.json franka position
# What the derivation gives on the pinned files: the shoulder above the base, the all-links-straight reach + 1 cm.
BOX = [[-1.09, 1.09], [-1.49, 0.69], [0.023, 2.203]]
DOWN = euler_xyz_matrix([math.pi, 0, 0])  # the site pointing down: VLABench's working orientation


def load_pinned(relative: str, name: str):
    """A vendored pinned OpenWAM module that imports only numpy (benchmarks/utils/action_conversion.py)."""
    spec = importlib.util.spec_from_file_location(name, OPENWAM / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pinned_euler_to_quaternion():
    """VLABench's utils/utils.py `euler_to_quaternion` (36-49), taken from the vendored file alone: the module
    imports SciPy, Open3D and scikit-learn, the function only numpy."""
    source = (ROOT / "VLABench/utils/utils.py").read_text(encoding="utf-8")
    node = next(item for item in ast.parse(source).body
                if isinstance(item, ast.FunctionDef) and item.name == "euler_to_quaternion")
    assert node.lineno == 36 and node.end_lineno == 49
    namespace = {"np": np}
    exec(compile(ast.Module([node], []), "utils.py", "exec"), namespace)
    return namespace["euler_to_quaternion"]


def state(position=(.1, -.2, 1.0), rotation=DOWN, fingers=(.04, .04), flag=0.0, base=BASE):
    """A projected VLABench state: ee_state [xyz, wxyz, upstream's open flag], the two fingers, the robot base."""
    return {"ee_state": np.array([*position, *matrix_quat(rotation), flag]),
            "finger_qpos": np.array(fingers, dtype=float), "robot_frame": np.array(base, dtype=float)}


def filled(**changes) -> dict:
    """The committed review template with what the freeze fills: the derived workspace from the pinned files, model
    digests and an empty identity (check_policy reads none of the files)."""
    cfg = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cfg["vlabench"]["root"] = str(ROOT)
    apply_pinned_bounds(cfg)
    cfg.update(checkpoint_sha256="a" * 64, normalization_sha256="b" * 64, identity_files={})
    cfg.pop("identity_paths")
    cfg.update(changes)
    return cfg


def method():
    return VLABenchReviewMethod(VLABenchContract().check_policy(filled()))


def intent(mode, steps, **extra):
    return {"observation_id": "o", "candidate_id": "c", "mode": mode, "steps": steps, "reason": "r", **extra}


# -- the action space --------------------------------------------------------------------------------------------

def test_the_registered_space_is_vlabenchs_single_arm():
    assert SPACES["vlabench_ee"] is VLABenchEE
    assert (VLABenchEE.unify_action_map, VLABenchEE.arms, VLABenchEE.arm) == (("0-9",), ("left",), "left")
    profile = profiles.PROFILES["single_arm_ee"]
    assert (profile.benchmarks, profile.arms, profile.cameras) == (("vlabench",), ("left",), ("forward", "wrist",
                                                                                               "right"))
    assert profiles.profile_for("vlabench") is profile and "vlabench" in profiles.REVIEW_BENCHMARKS
    assert profile.primitive_limits == ()  # review mode only: the hybrid primitives are not ported
    # The space's numbers are the pinned files': the finger slide range and the released client's threshold.
    assert 'range="0 0.04"' in (ROOT / "VLABench/assets/robots/franka_emika_panda/panda.xml").read_text()
    conversion = load_pinned("benchmarks/utils/action_conversion.py", "pinned_action_conversion")
    assert (VLABenchEE.OPEN_WIDTH, VLABenchEE.OPEN_THRESHOLD) == (conversion.VLABENCH_GRIPPER_OPEN_WIDTH,
                                                                   conversion.VLABENCH_GRIPPER_OPEN_THRESHOLD)


def test_euler_angles_are_vlabenchs_and_openwams():
    """euler_xyz_matrix is the rotation VLABench's euler_to_quaternion builds for IK; matrix_euler_xyz is OpenWAM's
    rot6d_to_euler_xyz, gimbal-lock branch included, so a harness row reaches VLABench as OpenWAM's own rows do."""
    euler_to_quaternion = pinned_euler_to_quaternion()
    conversion = load_pinned("benchmarks/utils/action_conversion.py", "pinned_action_conversion")
    rng = np.random.default_rng(3)
    for _ in range(200):
        angles = rng.uniform([-math.pi, -math.pi / 2, -math.pi], [math.pi, math.pi / 2, math.pi])
        matrix = euler_xyz_matrix(angles)
        np.testing.assert_allclose(quat_matrix(euler_to_quaternion(*angles)), matrix, atol=1e-12)
        rot6d = np.concatenate([matrix[:, 0], matrix[:, 1]])
        np.testing.assert_allclose(matrix_euler_xyz(matrix), conversion.rot6d_to_euler_xyz(rot6d), atol=1e-12)
        np.testing.assert_allclose(euler_xyz_matrix(matrix_euler_xyz(matrix)), matrix, atol=1e-9)
    for pitch in (math.pi / 2, -math.pi / 2):  # gimbal lock: roll pinned to 0, folded into yaw
        matrix = euler_xyz_matrix([.3, pitch, -.2])
        rot6d = np.concatenate([matrix[:, 0], matrix[:, 1]])
        ours = matrix_euler_xyz(matrix)
        np.testing.assert_allclose(ours, conversion.rot6d_to_euler_xyz(rot6d), atol=1e-12)
        assert ours[0] == 0.0
        np.testing.assert_allclose(euler_xyz_matrix(ours), matrix, atol=1e-6)


def test_review_state_is_the_site_pose_and_the_measured_finger_gap():
    space = VLABenchEE()
    for flag in (0.0, 1.0):  # upstream's inverted open flag is never read
        measured = space.review_state(state(fingers=(.01, .01), flag=flag))
        np.testing.assert_allclose(measured["left_ee_pose"][:3], [.1, -.2, 1.0], atol=1e-6)
        np.testing.assert_allclose(quat_matrix(measured["left_ee_pose"][3:]), DOWN, atol=1e-6)
        assert measured["left_ee_joint_state"].tolist() == [pytest.approx(.25)]
        assert set(measured) == {"left_ee_pose", "left_ee_joint_state"}
    assert space.review_state(state(fingers=(.04, .04)))["left_ee_joint_state"].tolist() == [1.0]
    assert space.review_state(state(fingers=(.05, .05)))["left_ee_joint_state"].tolist() == [1.0]  # clipped
    for bad in ({**state(), "ee_state": np.zeros(7)}, {**state(), "finger_qpos": np.zeros(3)},
                {**state(), "finger_qpos": np.array([np.nan, 0])}):
        with pytest.raises(ValueError):
            space.review_state(bad)


def test_native_rows_and_review_rows_round_trip_as_absolute_targets():
    space = VLABenchEE()
    rng = np.random.default_rng(5)
    for _ in range(100):
        angles = rng.uniform([-math.pi, -1.4, -math.pi], [math.pi, 1.4, math.pi])
        fingers = [.04, .04] if rng.random() < .5 else [0.0, 0.0]
        row = np.array([*rng.normal(scale=.3, size=3), *angles, *fingers])
        [review_row] = space.review_rows([row], state())
        np.testing.assert_allclose(review_row["left_ee_pose"][:3], row[:3], atol=1e-6)
        np.testing.assert_allclose(quat_matrix(review_row["left_ee_pose"][3:]), euler_xyz_matrix(angles), atol=1e-6)
        assert review_row["left_ee_joint_state"].tolist() == [fingers[0] / .04]
        [back] = space.native_rows([review_row], state())
        assert back.dtype == np.float64 and back.shape == (8,)
        np.testing.assert_allclose(back[:3], row[:3], atol=1e-6)
        np.testing.assert_allclose(euler_xyz_matrix(back[3:6]), euler_xyz_matrix(angles), atol=1e-5)
        assert back[6:].tolist() == fingers
    # The opening is thresholded as the released client thresholds its gripper slot: 0.5 or more opens both fingers.
    pose = np.array([.1, -.2, 1.0, *matrix_quat(DOWN)], dtype=np.float32)
    for opening, fingers in ((.5, [.04, .04]), (.49, [0.0, 0.0]), (1.0, [.04, .04]), (0.0, [0.0, 0.0])):
        [native] = space.native_rows([{"left_ee_pose": pose, "left_ee_joint_state": np.array([opening], np.float32)}],
                                     state())
        assert native[6:].tolist() == fingers, opening
    assert space.openings([0, 0, 0, 0, 0, 0, .04, .04]) == {"left": 1.0}
    assert space.openings([0, 0, 0, 0, 0, 0, 0, 0]) == {"left": 0.0}
    assert space.openings([0, 0, 0, 0, 0, 0, .02, .02]) == {"left": pytest.approx(.5)}
    for bad in ([0] * 7, [0] * 7 + [np.nan], [0] * 9):
        with pytest.raises(ValueError, match="8 finite values"):
            vlabench_row(bad)
    with pytest.raises(ValueError):
        space.native_rows([{"right_ee_pose": pose, "right_ee_joint_state": [1.0]}], state())


def test_the_released_clients_conversion_lands_on_the_review_layouts_pose():
    """OpenWAM's reader gives the base-frame position and upstream's flag; its action conversion adds the base back and
    turns rot6d into VLABench's Euler angles. The review layout reads the world-frame pose either way."""
    conversion = load_pinned("benchmarks/utils/action_conversion.py", "pinned_action_conversion")
    space = VLABenchEE()
    rng = np.random.default_rng(11)
    rotation = euler_xyz_matrix(rng.uniform(-1, 1, size=3))
    measured = state(position=(.2, -.1, 1.1), rotation=rotation, fingers=(0.0, 0.0), flag=1.0)
    eef10 = conversion.vlabench_obs_to_eef10(measured["ee_state"], measured["robot_frame"])
    np.testing.assert_allclose(eef10[:3], np.array([.2, -.1, 1.1]) - BASE, atol=1e-6)
    np.testing.assert_allclose(eef10[3:9], np.concatenate([rotation[:, 0], rotation[:, 1]]), atol=1e-6)
    assert eef10[9] == 1.0  # closed fingers: upstream's flag says 1
    pos, euler, grip = conversion.eef10_to_vlabench_ee(np.concatenate([eef10[:9], [.7]]), measured["robot_frame"])
    [review_row] = space.review_rows([np.concatenate([pos, euler, grip])], measured)
    review_state = space.review_state(measured)
    np.testing.assert_allclose(review_row["left_ee_pose"][:3], review_state["left_ee_pose"][:3], atol=1e-6)
    np.testing.assert_allclose(quat_matrix(review_row["left_ee_pose"][3:]), rotation, atol=1e-5)
    assert (review_row["left_ee_joint_state"].tolist(), review_state["left_ee_joint_state"].tolist()) == ([1.0], [0.0])


# -- the workspace -----------------------------------------------------------------------------------------------

def test_the_workspace_is_derived_from_the_pinned_files():
    derived = derive_bounds(ROOT, "select_book")
    assert derived["base_position"] == BASE and derived["left_xyz_bounds"] == BOX
    np.testing.assert_allclose(derived["centre"], [0.0, -0.4, 1.113], atol=1e-9)  # link1 0.333 above the base
    assert derived["reach"] == pytest.approx(0.316 + 0.0825 + math.hypot(-0.0825, 0.384) + 0.088 + 0.2 + 0.01)
    assert derived["series"] == "select_book_series"
    names = ("configs/robot_config.json", "configs/task_config.json", "configs/__init__.py",
             "assets/robots/franka_emika_panda/panda.xml", "robots/base.py", "robots/single_arm/base.py",
             "robots/single_arm/franka.py", "envs/__init__.py", "tasks/dm_task.py")
    assert [path.relative_to(ROOT / "VLABench").as_posix() for path in derived["files"]] == list(names)
    for name in names:
        digest = hashlib.sha256((ROOT / "VLABench" / name).read_bytes()).hexdigest()
        assert f"VLABench/{name} sha256={digest}" in derived["bounds_source"]
    # The statements it cites, at the lines it names.
    for cited, text in (("robots/single_arm/base.py:67", "self.link_base.pos = pos"),
                        ("robots/single_arm/base.py:77", "self.link_base.euler = ori"),
                        ("robots/single_arm/base.py:84", "site_name=self.end_effector_site.full_identifier"),
                        ("robots/single_arm/base.py:94", "return physics.bind(self.end_effector_site).xpos"),
                        ("robots/single_arm/franka.py:25", 'return self._mjcf_model.find("body", "link0")'),
                        ("envs/__init__.py:44", 'robot_config_overide = default_config.get("robot", {})'),
                        ("tasks/dm_task.py:272", "self._arena.attach(entity)")):
        assert cited in derived["bounds_source"]
        name, line = cited.split(":")
        assert text in (ROOT / "VLABench" / name).read_text().splitlines()[int(line) - 1], cited


def test_every_panel_task_shares_the_one_franka_box_and_a_robot_override_is_refused():
    tasks = sorted({case["task_name"] for case in json.loads(PANEL.read_text())["benchmarks"]["vlabench"]["cases"]})
    assert len(tasks) == 12
    for task in tasks:
        assert derive_bounds(ROOT, task)["left_xyz_bounds"] == BOX, task
    # Series that put another robot in the scene (load_env's robot override): the box would be another robot's.
    for task, series in (("select_billiards", "select_billiards_series"), ("select_ingredient",
                                                                           "select_ingredient_series")):
        with pytest.raises(ValueError, match=f"task_config.json {series} overrides the robot config"):
            derive_bounds(ROOT, task)


def test_a_changed_pinned_statement_or_file_is_refused(tmp_path):
    root = tmp_path / "VLABench"
    shutil.copytree(ROOT, root)
    franka = root / "VLABench/robots/single_arm/franka.py"
    franka.write_text(franka.read_text().replace('find("body", "link0")', 'find("body", "link1")'))
    with pytest.raises(ValueError, match="no longer has the link_base is link0 statement"):
        derive_bounds(root, "select_book")
    shutil.copy(ROOT / "VLABench/robots/single_arm/franka.py", franka)
    (root / "VLABench/assets/robots/franka_emika_panda/panda.xml").unlink()
    with pytest.raises(ValueError, match="panda.xml is missing"):
        derive_bounds(root, "select_book")


def test_the_frozen_box_is_never_typed_by_hand():
    cfg = json.loads(TEMPLATE.read_text())
    assert all(PLACEHOLDER in str(cfg["review_workspace"][key]) for key in ("base_position", "left_xyz_bounds",
                                                                           "bounds_source"))
    cfg["vlabench"]["root"] = str(ROOT)
    files = apply_pinned_bounds(cfg)
    assert (cfg["review_workspace"]["base_position"], cfg["review_workspace"]["left_xyz_bounds"]) == (BASE, BOX)
    assert len(files) == 9
    assert apply_pinned_bounds(copy.deepcopy(cfg)) == files  # a frozen value equal to the derivation stands
    cfg["review_workspace"]["left_xyz_bounds"] = [[-1, 1], [-1, 1], [0, 2]]
    with pytest.raises(ValueError, match="left_xyz_bounds differs from the pinned derivation"):
        apply_pinned_bounds(cfg)


def test_the_review_workspace_is_vlabenchs_world_frame_and_complete():
    workspace = filled()["review_workspace"]
    assert check_review_workspace(workspace)["left_xyz_bounds"] == BOX
    for label, change, message in (
            ("frame", {"frame": "robot_base"}, "VLABench's world frame"),
            ("quaternion", {"quaternion": "xyzw"}, "wxyz quaternions"),
            ("base", {"base_position": PLACEHOLDER}, "base_position still needs its value"),
            ("short base", {"base_position": [0, 0]}, "three finite numbers"),
            ("source", {"bounds_source": " "}, "must cite the pinned files"),
            ("box", {"left_xyz_bounds": [[1, -1], [0, 1], [0, 1]]}, "left_xyz_bounds")):
        with pytest.raises(ValueError, match=message):
            check_review_workspace({**workspace, **change})
    with pytest.raises(ValueError, match="exactly"):
        check_review_workspace({**workspace, "right_xyz_bounds": BOX})


# -- the contract and the frozen config ----------------------------------------------------------------------------

def test_the_template_is_review_mode_on_vlabenchs_clock_with_one_openwam_chunk_per_decision():
    contract = VLABenchContract()
    cfg = contract.check_policy(filled())
    assert (contract.mode, contract.review_rows, cfg["review"]["control_hz"]) == ("review", 32, CONTROL_HZ)
    client = yaml.safe_load((OPENWAM / "benchmarks/vlabench/policy_config.yml").read_text())
    assert {key: client[key] for key in CLIENT_SETTINGS} == CLIENT_SETTINGS
    # The first call gets what the released client gives one OpenWAM request.
    assert cfg["review"]["call_seconds"] + cfg["review"]["first_call_extra_seconds"] == client["request_timeout"]
    frames = yaml.safe_load((OPENWAM / "configs/dataloader/vlabench.yaml").read_text())["num_frames"]
    assert cfg["max_chunk_steps"] == frames - 1
    assert cfg["native_step_limit"] == step_limit(ROOT, cfg["vlabench"]["task_name"]) == 200
    assert step_limit(ROOT, "add_condiment") == 300 and step_limit(ROOT, "select_poker") == 100
    # 10 Hz: 100 physics substeps of 1 ms per native step, one env.step per predict.
    assert "NUM_SUBSTEPS = 100" in (ROOT / "VLABench/tasks/dm_task.py").read_text()
    assert 'timestep="0.001"' in (ROOT / "VLABench/assets/base/default.xml").read_text()
    assert "max_substeps=1," in (OPENWAM / "benchmarks/vlabench/single_eval.py").read_text()
    assert cfg["gripper_state_semantics"] == "measured_finger_gap"
    assert (cfg["review_workspace"]["frame"], cfg["action_limits"]) == (FRAME, {"native_action": "vlabench_ee",
                                                                                "finite": True})


def test_the_contract_refuses_what_vlabench_does_not_run():
    def review(**changes):
        cfg = filled()
        cfg["review"] = {**cfg["review"], **changes}
        return cfg

    def teacher_change(**changes):
        cfg = filled()
        cfg["review"]["teacher"] = {**cfg["review"]["teacher"], **changes}
        return cfg
    guard = yaml.safe_load((REPO / "python/oeh-eval/examples/matrix/robodojo-review-panel60-guard.yaml")
                           .read_text())["review"]["guard"]
    cases = {
        "review mode only": filled(mode="fast"),
        "never brain, escalation or primitives": filled(brain={"provider": "codex"}),
        "VLABench review mode configures its teacher under review.teacher": filled(escalation={}),
        "native step rate 10.0 Hz": review(control_hz=250 / 15),
        "review.task must be the episode's VLABench task": review(task="select_fruit"),
        "review.guard is calibrated on RoboDojo and not ported to vlabench": review(guard=guard),
        "review.teacher.channel brain runs on RoboDojo only": teacher_change(channel="brain"),
        "a configuration must name the key file, never contain a key": teacher_change(
            codex_accounts_file="sk-fixture"),
        "measured_finger_gap": filled(gripper_state_semantics="previous_command"),
        "unclipped": filled(action_limits={"native_action": "vlabench_ee", "finite": True, "clip": True}),
        "first_call_extra_seconds": filled(first_decision_seconds=40),
        "does not match benchmark 'vlabench'": filled(embodiment="single_arm_eef"),
        "missing VLABench policy fields": {k: v for k, v in filled().items() if k != "review_workspace"},
        "vlabench.episode must be a track episode index": filled(vlabench={**filled()["vlabench"], "episode": -1}),
        "frozen checkpoint_sha256 required": filled(checkpoint_sha256="FILL_FROM_OBSERVED_DOWNLOAD"),
        "positive integer max_chunk_steps required": filled(max_chunk_steps=0),
    }
    for message, cfg in cases.items():
        with pytest.raises(ValueError, match=re.escape(message)):
            VLABenchContract().check_policy(cfg)
    workspace = filled()
    workspace["review_workspace"]["left_xyz_bounds"] = PLACEHOLDER
    with pytest.raises(ValueError, match="left_xyz_bounds"):
        VLABenchContract().check_policy(workspace)


@pytest.fixture
def pod(tmp_path, monkeypatch):
    """A frozen review config on a fixture checkout of the vendored pinned files (a git repository whose head stands
    for the pin), the vendored OpenWAM client, fixture weights and kernel; the freeze is the real one."""
    root = tmp_path / "VLABench"
    shutil.copytree(ROOT, root)
    track = root / "VLABench/configs/evaluation/tracks/track_1_in_distribution.json"
    track.parent.mkdir(parents=True)
    track.write_text(json.dumps({"select_book": [{"fixture_episode": index} for index in range(50)]}))
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=OEH Test", "-c", "user.email=test@example.invalid",
                                                    "commit", "-qm", "fixture"]):
        subprocess.run(["git", "-C", str(root), *command], check=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(vlabench_module, "VLABENCH_COMMIT", head)
    openwam = tmp_path / "OpenWAM"
    shutil.copytree(OPENWAM, openwam)
    checkpoint = tmp_path / "checkpoints/OpenWAM-Alpha-Sim-VLABench"
    checkpoint.mkdir(parents=True)
    (checkpoint / "checkpoint_step_1.safetensors").write_bytes(b"fixture weights")
    (checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer")
    kernel = tmp_path / "oeh"
    kernel.write_bytes(b"fixture kernel")
    cfg = json.loads(TEMPLATE.read_text())
    cfg.update(repository=str(REPO), kernel=str(kernel), output=str(tmp_path / "runtime"))
    client = openwam / "benchmarks/vlabench"
    cfg["vlabench"].update(
        root=str(root), openwam_root=str(openwam), official_client_path=str(client / "openwam2vlabench_interface.py"),
        single_eval_path=str(client / "single_eval.py"), checkpoint_file=str(checkpoint / "checkpoint_step_1.safetensors"),
        normalization_file=str(checkpoint / "normalization_stats.npy"),
        expected_checkpoint_sha256=hashlib.sha256(b"fixture weights").hexdigest(),
        expected_normalization_sha256=hashlib.sha256(b"fixture normalizer").hexdigest())
    template = tmp_path / "review.template.json"
    template.write_text(json.dumps(cfg))
    frozen = freeze(template, tmp_path / "review.frozen.json")
    return {"cfg": frozen, "root": root, "openwam": openwam, "path": tmp_path / "review.frozen.json"}


def test_the_freeze_pins_the_official_loop_the_prompts_and_the_model(pod):
    cfg = pod["cfg"]
    assert VLABenchContract().validate_config(cfg)["vlabench"]["source_commit"] == vlabench_module.VLABENCH_COMMIT
    identity = set(cfg["identity_files"])
    for name in ("evaluation/evaluator/base.py", "envs/dm_env.py", "configs/evaluation/tracks/track_1_in_distribution.json",
                 "assets/robots/franka_emika_panda/panda.xml"):
        assert str((pod["root"] / "VLABench" / name).resolve()) in identity, name
    for name in ("benchmarks/vlabench/single_eval.py", "benchmarks/vlabench/openwam2vlabench_interface.py",
                 "benchmarks/utils/action_conversion.py", "openwam/deploy/server.py", "configs/dataloader/vlabench.yaml"):
        assert str((pod["openwam"] / name).resolve()) in identity, name
    assert {str(path) for path in review_prompt_paths()} <= identity
    assert any(path.endswith("/oeh_policy/vlabench_entry.py") for path in identity)
    assert (cfg["vlabench"]["tracked_diff_sha256"], cfg["review_workspace"]["left_xyz_bounds"]) == (
        hashlib.sha256(b"").hexdigest(), BOX)
    assert "identity_paths" not in cfg and pod["path"].read_text().count("sk-") == 0


def test_the_native_check_refuses_another_case_source_or_model(pod):
    cfg = pod["cfg"]

    def refused(change, message):
        changed = copy.deepcopy(cfg)
        change(changed)
        with pytest.raises(ValueError, match=message):
            VLABenchContract().validate_config(changed)
    refused(lambda c: c.update(native_step_limit=300), "native step limit differs from the pinned VLABench task")
    refused(lambda c: c["vlabench"].update(episode=50), "track_1_in_distribution has no episode 50 of select_book")
    refused(lambda c: c["identity_files"].pop(str(review_prompt_paths()[0])), "must pin the teacher prompt file")
    refused(lambda c: c["vlabench"].update(expected_checkpoint_sha256="0" * 64), "released model identity mismatch")
    refused(lambda c: c["vlabench"].update(source_commit="0" * 40), "VLABench source must be")
    single_eval = str((pod["openwam"] / "benchmarks/vlabench/single_eval.py").resolve())
    refused(lambda c: c["identity_files"].pop(single_eval), "official VLABench evaluation and OpenWAM client files "
                                                             "must be pinned")
    # A changed pinned file, or a checkout moved off the frozen commit.
    (pod["openwam"] / "benchmarks/vlabench/policy_config.yml").write_text("head_camera_index: 1\n")
    with pytest.raises(ValueError, match="runtime identity mismatch"):
        VLABenchContract().validate_config(cfg)
    shutil.copy(OPENWAM / "benchmarks/vlabench/policy_config.yml", pod["openwam"] / "benchmarks/vlabench")
    (pod["root"] / "NOTES").write_text("local\n")
    subprocess.run(["git", "-C", str(pod["root"]), "add", "NOTES"], check=True)
    subprocess.run(["git", "-C", str(pod["root"]), "-c", "user.name=OEH Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "moved"], check=True)
    with pytest.raises(ValueError, match="VLABench source must be"):
        VLABenchContract().validate_config(cfg)


# -- the review method -------------------------------------------------------------------------------------------

def test_the_ledger_starts_open_on_the_frozen_robot_base():
    m = method()
    with pytest.raises(ValueError, match="is not the frozen workspace's"):
        m.seed(state(base=[0.0, -0.399, 0.78]))
    assert m.home is None
    m.seed(state(fingers=(0.0, 0.0)))  # the ledger is the command, never the measured gap
    assert m.gripper_commands == {"left": START_OPENING} == {"left": 1.0}
    np.testing.assert_allclose(m.home["left_ee_pose"][:3], [.1, -.2, 1.0], atol=1e-6)
    m.seed(state(position=(.3, .3, .9)))  # later observations never overwrite them
    np.testing.assert_allclose(m.home["left_ee_pose"][:3], [.1, -.2, 1.0], atol=1e-6)


def test_openwams_rows_leave_unchanged_and_unbounded():
    m = method()
    current = state()
    m.seed(current)
    far = [5.0, 5.0, 5.0, math.pi, 0.0, 0.0, 0.04, 0.04]  # far outside the workspace: OpenWAM's own row stands
    candidate = [np.array([.1, -.2, 1.0 - .01 * k, math.pi, 0, 0, .04, .04]) for k in range(3)] + [np.array(far)]
    rows = m.rows(intent("student", 4), candidate, current)
    assert len(rows) == 4 and all(row.dtype == np.float64 for row in rows)
    for row, original in zip(rows, candidate):
        np.testing.assert_array_equal(row, original)
        assert row is not original
    with pytest.raises(ValueError, match="student prefix exceeds the candidate"):
        m.rows(intent("student", 5), candidate, current)


def test_corrections_leave_as_absolute_targets_inside_the_workspace():
    m = method()
    current = state()
    m.seed(current)
    up = {"left": {"position": [.1, -.2, 1.03], "quaternion_wxyz": matrix_quat(DOWN).tolist(), "gripper_closed": False}}
    rows = m.rows(intent("eef", 2, target=up), None, current)
    assert [row.shape for row in rows] == [(8,), (8,)]
    np.testing.assert_allclose([row[2] for row in rows], [1.02, 1.03], atol=1e-6)  # 2 cm per row, then the target
    for row in rows:
        np.testing.assert_allclose(row[:2], [.1, -.2], atol=1e-6)
        np.testing.assert_allclose(euler_xyz_matrix(row[3:6]), DOWN, atol=1e-6)
        assert row[6:].tolist() == [.04, .04]
    closed = {"left": {**up["left"], "gripper_closed": True}}
    assert [row[6:].tolist() for row in m.rows(intent("eef", 1, target=closed), None, current)] == [[0.0, 0.0]]
    [hold] = m.rows(intent("hold", 1), None, current)
    np.testing.assert_allclose(hold[:3], [.1, -.2, 1.0], atol=1e-6)
    assert hold[6:].tolist() == [.04, .04]  # the ledger's command (open), not a measurement
    # A correction target outside the frozen box is refused; the measured pose outside it holds at the nearest inside.
    outside = state(position=(.1, -.2, 0.01))  # below the box's floor (0.023 m)
    m.seed(outside)
    [held] = m.rows(intent("hold", 1), None, outside)
    assert held[2] == pytest.approx(0.023, abs=1e-6)
    low = {"left": {**up["left"], "position": [.1, -.2, 0.0]}}
    with pytest.raises(ValueError, match="outside the frozen VLABench workspace"):
        m.rows(intent("eef", 1, target=low), None, state(position=(.1, -.2, 0.03)))


def test_the_packet_shows_one_arm_the_measured_opening_and_the_proposal_frame():
    m = method()
    current = state(fingers=(.01, .01))
    m.seed(current)
    candidate = [np.array([.1, -.2, 1.0 - .01 * k, math.pi, 0, 0, .04, .04]) for k in range(1, 4)]
    packet = m.packet_state(candidate, current)
    assert list(packet) == ["current_eef", "episode_start_eef", "home_offset", "student_proposal"]
    assert set(packet["current_eef"]) == {"left"}
    left = packet["current_eef"]["left"]
    assert (left["gripper_command"], left["gripper_measured_opening"]) == (1.0, .25)
    proposal = packet["student_proposal"]
    assert (proposal["rows"], proposal["frame"]) == (3, PROPOSAL_FRAME)
    assert proposal["columns"] == ["i", "left_x", "left_y", "left_z", "left_roll", "left_pitch", "left_yaw",
                                   "left_opening"]
    assert [line[3] for line in proposal["table"]] == [.99, .98, .97]
    assert "frame" not in m.packet_state(None, current)["student_proposal"]  # no candidate, no table


# -- the backend over the released client --------------------------------------------------------------------------

class ReleasedClient:
    """The released OpenWAMVLABenchPolicy's surface the backend uses (its attributes as the vendored file sets them),
    answering each predict with the next row of a chunk generated at the last reset."""

    def __init__(self, head=2, left=3, right=0, send_state=True):
        self._head_idx, self._left_idx, self._right_idx, self._send_state = head, left, right, send_state
        self.calls = []
        self.row = 0

    def reset(self):
        self.calls.append("reset")
        self.row = 0

    def predict(self, obs, **kwargs):
        self.calls.append(("predict", obs))
        self.row += 1
        return np.array([.1, -.2, 1.0 - .01 * self.row]), np.array([math.pi, 0, 0]), np.full(2, .04)


def native_observation():
    rgb = np.stack([np.full((4, 4, 3), index * 40, np.uint8) for index in range(4)])
    return {"native": {"rgb": rgb, "ee_state": state()["ee_state"], "robot_frame": np.array(BASE),
                       "instruction": "Select the toy"}, "finger_qpos": np.array([.04, .04])}


def test_the_backend_asks_the_released_client_for_one_fresh_chunk_per_decision():
    source = (OPENWAM / "benchmarks/vlabench/openwam2vlabench_interface.py").read_text()
    for attribute in ("self._head_idx = int(head_camera_index)", "self._left_idx = ", "self._right_idx = ",
                      "self._send_state = bool(send_state)"):
        assert attribute in source
    client = ReleasedClient()
    backend = OpenWAMBackend(client)
    with pytest.raises(RuntimeError, match="observation missing"):
        backend.review_chunk(3)
    projected = project_observation(native_observation())
    assert list(projected["vision"]) == [name for name, _ in CAMERAS] == ["forward", "wrist", "right"]
    backend.update_obs(projected)
    rows = backend.review_chunk(3)
    assert client.calls[0] == "reset" and [call[0] for call in client.calls[1:]] == ["predict"] * 3
    assert [row.tolist()[2] for row in rows] == [pytest.approx(.99), pytest.approx(.98), pytest.approx(.97)]
    assert all(row.dtype == np.float64 and row.shape == (8,) for row in rows)
    sent = client.calls[1][1]
    original = native_observation()["native"]
    for index in (0, 2, 3):  # the views the released client sends sit at their native indices
        np.testing.assert_array_equal(sent["rgb"][index], original["rgb"][index])
    assert not sent["rgb"][1].any()  # index 1 is never sent to OpenWAM
    np.testing.assert_array_equal(sent["ee_state"], original["ee_state"])
    np.testing.assert_array_equal(sent["robot_frame"], original["robot_frame"])
    assert sent["instruction"] == "Select the toy"
    assert all(call[1] is sent or call[1]["instruction"] == sent["instruction"] for call in client.calls[1:])
    for other in (ReleasedClient(head=1), ReleasedClient(right=None), ReleasedClient(send_state=False)):
        with pytest.raises(ValueError, match="the released VLABench client reads cameras"):
            OpenWAMBackend(other)


# -- the prompt set ------------------------------------------------------------------------------------------------

def test_the_prompt_set_covers_every_panel_task_and_names_no_model():
    paths = review_prompt_paths()
    assert [path.relative_to(path.parents[1]).as_posix() for path in paths] == [
        "vlabench/SKILL.md", "teacher/gate_prompt.md", "vlabench/teacher_context.md", "vlabench/task_context.json"]
    tasks = {case["task_name"] for case in json.loads(PANEL.read_text())["benchmarks"]["vlabench"]["cases"]}
    for task in sorted(tasks):
        context = teacher.task_context(task, "vlabench")
        assert context["task"] == task and context["process"].strip(), task
    notes = json.loads((teacher.prompt_dir("vlabench") / "task_context.json").read_text())["notes"]
    assert sorted(notes) == sorted(tasks)
    # No model the study runs is named to the teacher, nor OpenWAM's unified vector (its 80 slots).
    spec = yaml.safe_load(SPEC.read_text())
    models = {spec["review"]["teacher"]["model"], spec["brain"]["model"]}
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.parent.name == "vlabench")
    for model in models:
        assert model.lower() not in text.lower()
    assert not re.search(r"\b80\b|80-slot|unified vector", text)
    assert "sim_time_s" in text and "native step" in text  # what the teacher reads time from (fc7daa5)
