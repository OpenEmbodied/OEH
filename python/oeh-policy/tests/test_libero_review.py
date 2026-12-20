"""LIBERO's review port: the OSC delta action space, the single-arm review method, the contract's review hooks and the
frozen review condition (oeh_policy.action_space.LiberoEEF10, oeh_policy.libero_review, oeh_policy.libero_runtime)."""
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oeh_policy import review, teacher
from oeh_policy.action_space import (LiberoEEF10, SPACES, Toward, bounded_osc, check_review_row, matrix_quat,
                                     quat_matrix)
from oeh_policy.contracts import digest
from oeh_policy.gateway import FollowingRows
from oeh_policy.libero_config import check as check_frozen
from oeh_policy.libero_review import PROPOSAL_FRAME, LiberoReviewMethod, check_review_workspace
from oeh_policy.libero_runtime import LiberoBackend, LiberoContract, decode_view
from oeh_policy.osc_controller import OscScale, read_osc_pose
from oeh_policy.single_arm import matrix_rotvec, rotvec_matrix

from libero_fixtures import FIXTURE, mirror_convert

DOWN = rotvec_matrix([math.pi, 0, 0])  # gripper pointing down: LIBERO's working orientation
WORKSPACE = {"bounds_frame": "home_anchored_base_axes", "workspace_bounds_m": [[-.5, .5], [-.5, .5], [-.5, .5]],
             "bounds_source": "fixture"}


def scale():
    return OscScale(read_osc_pose(FIXTURE))


def eef10(position, rotation=DOWN, grip=1.0):
    """The achieved EEF10 the released client sends: position, rot6d (two columns), measured open scale."""
    r = np.asarray(rotation, dtype=float)
    return np.concatenate([position, r[:, 0], r[:, 1], [grip]]).astype(np.float32).tolist()


def space():
    return LiberoEEF10(scale(), LiberoBackend(None, mirror_convert))


def method():
    m = LiberoReviewMethod({"osc_controller": read_osc_pose(FIXTURE), "review_workspace": WORKSPACE,
                            "native": {"settle_action": [0, 0, 0, 0, 0, 0, -1]}, "review": {}},
                           LiberoBackend(None, mirror_convert))
    return m


class Arm:
    """robosuite OSC_POSE delta semantics (goal = measured pose + scaled delta; an exactly zero rotation keeps the
    orientation goal) with a first-order lag toward each goal, and a gripper that follows its command."""

    def __init__(self, position, rotation=DOWN, lag=.5, width=.08):
        self.scale = scale()
        self.p, self.r = np.asarray(position, dtype=float), np.asarray(rotation, dtype=float)
        self.goal_r = self.r.copy()
        self.lag, self.width = lag, width

    def state(self):
        return eef10(self.p, self.r, float(np.clip(2 * self.width / .08 - 1, -1, 1)))

    def step(self, row):
        physical = self.scale.to_physical(np.asarray(row, dtype=float)[:6])
        goal = self.p + physical[:3]
        if np.any(physical[3:] != 0):
            self.goal_r = rotvec_matrix(physical[3:]) @ self.r
        self.p = self.p + self.lag * (goal - self.p)
        self.r = rotvec_matrix(self.lag * matrix_rotvec(self.goal_r @ self.r.T)) @ self.r
        self.width = .08 if row[6] < 0 else .02  # an object 2 cm wide stops a closing gripper


def run(rows, arm):
    """The official loop over one admitted correction: the first row, then each following row from the newest
    achieved state, every row converted by the released client before it reaches the arm."""
    executed = []
    for index in range(rows.total):
        row = rows[0] if index == 0 else rows.follow(arm.state())
        native = mirror_convert(np.asarray(rows.follow.space.codec.raw_for(row), dtype=np.float32))
        np.testing.assert_allclose(native, row, atol=1e-5)
        executed.append(row)
        arm.step(native)
    return executed


def intent(mode, steps, **extra):
    return {"observation_id": "o", "candidate_id": "c", "mode": mode, "steps": steps, "reason": "r", **extra}


# -- the action space --------------------------------------------------------------------------------------------

def test_quaternions_round_trip_in_the_gripper_down_hemisphere():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = rotvec_matrix(rng.normal(size=3))
        q = matrix_quat(r)
        assert abs(np.linalg.norm(q) - 1) < 1e-12 and (q[1] > 0 or (q[1] == 0 and q[0] >= 0))
        np.testing.assert_allclose(quat_matrix(q), r, atol=1e-9)
        np.testing.assert_allclose(quat_matrix(-q), r, atol=1e-9)
    np.testing.assert_allclose(matrix_quat(DOWN), [0, 1, 0, 0], atol=1e-12)
    # Near gripper-down the sign stays put where a w >= 0 convention would flip between packets.
    for angle in (-.2, .2):
        assert matrix_quat(rotvec_matrix([math.pi + angle, 0, 0]))[1] > .99
    with pytest.raises(ValueError):
        quat_matrix([0, 0, 0, 0])


def test_bounded_osc_keeps_the_direction_of_a_large_move():
    s = scale()
    command = bounded_osc(s, [.1, .05, 0, 0, 0, 1.0])  # 2x the translation range, 2x the rotation range
    np.testing.assert_allclose(command, [1, .5, 0, 0, 0, 1])
    np.testing.assert_allclose(bounded_osc(s, [.01, -.02, .005, .1, 0, -.05]), [.2, -.4, .1, .2, 0, -.1])
    np.testing.assert_allclose(s.to_physical(bounded_osc(s, [.01, 0, 0, 0, .2, 0])), [.01, 0, 0, 0, .2, 0])


def test_the_registered_space_is_the_libero_family_single_arm():
    assert SPACES["libero_eef10"] is LiberoEEF10 and LiberoEEF10.arms == ("left",)
    with pytest.raises(ValueError, match="OSC_POSE scale"):
        LiberoEEF10().review_rows([[0] * 7], eef10([0, 0, 1]))
    with pytest.raises(ValueError, match="official OSC conversion"):
        LiberoEEF10(scale()).native_rows([LiberoEEF10._pose_row(np.zeros(3), DOWN, 1)], eef10([0, 0, 1]))


def test_review_state_reports_the_measured_opening_and_openings_the_command():
    s = space()
    state = s.review_state(eef10([.1, -.2, 1.0], DOWN, grip=-.5))  # fingers 2 cm apart
    np.testing.assert_allclose(state["left_ee_pose"], [.1, -.2, 1.0, 0, 1, 0, 0], atol=1e-6)
    assert state["left_ee_joint_state"].tolist() == [pytest.approx(.25)]
    assert set(state) == {"left_ee_pose", "left_ee_joint_state"} and state["left_ee_pose"].dtype == np.float32
    assert s.openings([0, 0, 0, 0, 0, 0, -1]) == {"left": 1.0}
    assert s.openings([0, 0, 0, 0, 0, 0, 1]) == {"left": 0.0}
    assert s.openings([0, 0, 0, 0, 0, 0, .2]) == {"left": pytest.approx(.4)}


def test_review_rows_chain_the_osc_goals_from_the_measured_pose():
    s, start = space(), [.0, .1, 1.0]
    rows = [[.2, 0, -.4, 0, 0, 0, -1], [.2, 0, -.4, 0, 0, .1, -1], [0, 0, 0, 0, 0, 0, 1]]
    targets = s.review_rows(rows, eef10(start))
    positions = [t["left_ee_pose"][:3] for t in targets]
    np.testing.assert_allclose(positions, [[.01, .1, .98], [.02, .1, .96], [.02, .1, .96]], atol=1e-6)
    # Rotation: none on row 0 (the goal keeps the measured orientation), 0.05 rad about z on row 1, kept on row 2.
    np.testing.assert_allclose(quat_matrix(targets[0]["left_ee_pose"][3:]), DOWN, atol=1e-6)
    turned = rotvec_matrix([0, 0, .05]) @ DOWN
    for target in targets[1:]:
        np.testing.assert_allclose(quat_matrix(target["left_ee_pose"][3:]), turned, atol=1e-6)
    assert [float(t["left_ee_joint_state"][0]) for t in targets] == [1.0, 1.0, 0.0]
    # They are the goals an arm that reached every goal would follow.
    arm = Arm(start, lag=1.0)
    for row, target in zip(rows, targets):
        arm.step(row)
        np.testing.assert_allclose(arm.p, target["left_ee_pose"][:3], atol=1e-6)


def test_native_rows_track_their_targets_from_the_newest_pose():
    s, arm = space(), Arm([0, 0, 1.0], lag=.5)
    start = s.review_state(arm.state())
    goal = start["left_ee_pose"].astype(float)
    goal[:3] += [.03, -.02, .01]
    target = {"left_ee_pose": np.concatenate([goal[:3], matrix_quat(rotvec_matrix([0, 0, .1]) @ DOWN)]),
              "left_ee_joint_state": np.array([0.0])}
    rows = s.native_rows([target] * 8, arm.state())
    assert isinstance(rows, FollowingRows) and rows.total == 8 and len(rows) == 1
    assert isinstance(rows.follow, Toward) and len(rows.follow.targets) == 8
    executed = run(rows, arm)
    assert all(row[6] == 1.0 for row in executed)  # closed: the target's opening 0
    # A lagging arm closes on the target because every row starts from where the arm is (1 cm reached in the
    # first step's goal, the rest converging geometrically).
    np.testing.assert_allclose(arm.p, goal[:3], atol=1e-3)
    np.testing.assert_allclose(arm.r, rotvec_matrix([0, 0, .1]) @ DOWN, atol=2e-3)
    with pytest.raises(RuntimeError, match="exhausted"):
        rows.follow(arm.state())
    with pytest.raises(ValueError):
        s.native_rows([], arm.state())


def test_a_far_target_is_approached_along_its_own_direction():
    s, arm = space(), Arm([0, 0, 1.0], lag=1.0)
    target = {"left_ee_pose": np.array([.12, .06, 1.0, 0, 1, 0, 0]), "left_ee_joint_state": np.array([1.0])}
    first = s.native_rows([target], arm.state())[0]
    np.testing.assert_allclose(first[:6], [1, .5, 0, 0, 0, 0], atol=1e-6)


# -- the review method -------------------------------------------------------------------------------------------

def candidate(rows=10):
    return [np.asarray([.2, 0, -.2, 0, 0, 0, -1], np.float32).tolist() for _ in range(rows)]


def test_the_ledger_starts_at_the_settle_command_and_follows_commands_only():
    m = method()
    m.seed(eef10([0, 0, 1.0], grip=.2))  # the measured gap never seeds the ledger
    assert m.gripper_commands == {"left": 1.0}
    home = m.home["left_ee_pose"].copy()
    m.seed(eef10([.3, 0, 1.0]))
    np.testing.assert_array_equal(m.home["left_ee_pose"], home)
    m.acknowledged([0, 0, 0, 0, 0, 0, 1])
    assert m.gripper_commands == {"left": 0.0}
    np.testing.assert_allclose(m.bounds("left"), [[-.5, .5], [-.5, .5], [.5, 1.5]], atol=1e-6)


def test_student_rows_are_openwams_native_rows_unchanged():
    m = method()
    state = eef10([0, 0, 1.0])
    m.seed(state)
    chunk = candidate()
    rows = m.rows(intent("student", 10), chunk, state)
    assert rows == chunk and not isinstance(rows, FollowingRows)
    record = m.executed_rows(rows, state)
    np.testing.assert_allclose(record[-1]["left_ee_pose"][:3], [.1, 0, .9], atol=1e-6)
    with pytest.raises(ValueError, match="exceeds the candidate"):
        m.rows(intent("student", 11), chunk, state)


def test_hold_edit_eef_and_home_leave_as_following_osc_rows():
    m, arm = method(), Arm([0, 0, 1.0])
    m.seed(arm.state())
    chunk = candidate()
    hold = m.rows(intent("hold", 1), chunk, arm.state())
    assert isinstance(hold, FollowingRows) and hold.total == 1
    np.testing.assert_allclose(hold[0], [0, 0, 0, 0, 0, 0, -1], atol=1e-6)  # stay, keep the open command
    edit = m.rows(intent("edit", 3, edit={"left": {"delta_position": [0, 0, .03], "delta_rotation_vector": [0, 0, 0],
                                                  "gripper": "keep"}}), chunk, arm.state())
    targets = m.executed_rows(edit, arm.state())
    assert edit.total == 3 and len(targets) == 3
    proposal = m.space.review_rows(chunk, arm.state())
    np.testing.assert_allclose(targets[2]["left_ee_pose"][:3], proposal[2]["left_ee_pose"][:3] + [0, 0, .03], atol=1e-6)
    run(edit, arm)
    measured = m.space.review_state(arm.state())["left_ee_pose"]
    pose = [float(v) for v in measured[:3] + np.array([.03, 0, -.02])]
    eef = m.rows(intent("eef", 5, target={"left": {"position": pose, "quaternion_wxyz": measured[3:].tolist(),
                                                  "gripper_closed": True}}), chunk, arm.state())
    assert eef.total == 5 and all(float(t["left_ee_joint_state"][0]) == 0.0 for t in m.executed_rows(eef, arm.state()))
    executed = run(eef, arm)
    assert executed[0][6] == 1.0  # closing
    for row in executed:
        m.acknowledged(row)
    with pytest.raises(ValueError, match="open both grippers"):
        m.rows(intent("home", 4), chunk, arm.state())
    m.acknowledged([0, 0, 0, 0, 0, 0, -1])
    home = m.rows(intent("home", 32), chunk, arm.state())
    assert home.total == 32
    lag = Arm(arm.p, arm.r, lag=.5)
    run(home, lag)
    np.testing.assert_allclose(lag.p, m.home["left_ee_pose"][:3], atol=1e-3)


def test_correction_rows_stay_inside_the_home_anchored_box():
    m = method()
    m.seed(eef10([0, 0, 1.0]))
    far = eef10([.49, 0, 1.0])
    with pytest.raises(ValueError, match="outside the frozen home-anchored workspace"):
        m.rows(intent("eef", 1, target={"left": {"position": [.53, 0, 1.0], "quaternion_wxyz": [0, 1, 0, 0],
                                                "gripper_closed": False}}), candidate(), far)
    outside = eef10([.7, 0, 1.0])  # pushed out under student rows: the hold keeps the arm at the box edge
    hold = m.rows(intent("hold", 1), candidate(), outside)
    assert m.clip == {"mode": "hold", "arms": {"left": {"measured": [.7, 0, 1.0], "held": [.5, 0, 1.0]}}}
    assert hold[0][0] == pytest.approx(-1.0)  # back toward the edge at the OSC limit
    with pytest.raises(ValueError, match="unit wxyz"):
        m.check_row({"left_ee_pose": [0, 0, 1, 0, 2, 0, 0], "left_ee_joint_state": [1]})


def test_the_packet_names_one_arm_and_both_openings():
    m = method()
    state = eef10([0, 0, 1.0], grip=0.0)
    m.seed(state)
    packet = m.packet_state(candidate(), state)
    assert list(packet) == ["current_eef", "episode_start_eef", "home_offset", "student_proposal"]
    assert packet["current_eef"]["left"]["gripper_command"] == 1.0
    assert packet["current_eef"]["left"]["gripper_measured_opening"] == .5
    assert set(packet["episode_start_eef"]) == {"left"} and packet["home_offset"]["left"]["distance_m"] == 0
    proposal = packet["student_proposal"]
    assert proposal["rows"] == 10 and proposal["frame"] == PROPOSAL_FRAME
    assert proposal["columns"] == review.proposal_columns(("left",)) and len(proposal["table"][0]) == 8
    assert proposal["diagnostics"]["left"]["net_displacement_m"] == pytest.approx([.1, 0, -.1], abs=1e-4)
    empty = m.packet_state([], state)
    assert empty["student_proposal"] == {"rows": 0, "table": [], "columns": [], "diagnostics": {}}


def test_the_teacher_tool_and_validation_take_one_arm():
    m = method()
    state = eef10([0, 0, 1.0])
    m.seed(state)
    packet = {"request_id": "r", "decision": 1, "native_step": 10, "remaining_steps": 590,
              **m.packet_state(candidate(), state)}
    current = packet["current_eef"]["left"]
    target = {"left": {"position": [current["position"][0] + .02, *current["position"][1:]],
                      "quaternion_wxyz": current["quaternion_wxyz"], "gripper_closed": False}}
    answer = {"request_id": "r", "mode": "eef", "steps": 2, "reason": "move", "target": target,
              "edit": {"left": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}},
              "assessment": {"task_progress": {"verified_completed": [], "currently_attempting": "reach",
                                               "remaining": []}, "current_subgoal": "reach",
                             "execution_status": "failed", "execution_evidence": "missed",
                             "expected_next_intent": "reach", "predicted_next_intent": "reach",
                             "intent_status": "aligned", "intent_evidence": "same"}}
    decision = review.validate_teacher_response(answer, packet, m.limits, arms=m.arms)
    assert set(decision["target"]) == {"left"}
    rows = m.rows(review.intent_from_decision(decision, "o", "c"), candidate(), state)
    assert rows.total == 2
    clipped = review.validate_teacher_response({**answer, "mode": "student", "steps": 11}, packet, m.limits, arms=m.arms)
    assert clipped["steps"] == 10 and clipped["requested_steps"] == 11
    assert '"right"' not in json.dumps(review.tool_spec(m.arms))  # one arm, OpenWAM-α's left block


def test_the_workspace_block_is_checked():
    assert check_review_workspace(WORKSPACE)["workspace_bounds_m"] == [[-.5, .5]] * 3
    for change in ({"bounds_frame": "world"}, {"workspace_bounds_m": [[.1, .5], [-.5, .5], [-.5, .5]]},
                   {"bounds_source": " "}, {"extra": 1}):
        with pytest.raises(ValueError):
            check_review_workspace({**WORKSPACE, **change})


def test_the_method_needs_the_official_conversion():
    with pytest.raises(ValueError, match="official OSC conversion"):
        LiberoReviewMethod({"osc_controller": read_osc_pose(FIXTURE), "review_workspace": WORKSPACE,
                            "native": {"settle_action": [0, 0, 0, 0, 0, 0, -1]}, "review": {}}, None)


# -- the contract and the frozen condition -------------------------------------------------------------------------

def _png(array):
    stream = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def test_views_are_decoded_upright_and_unmirrored():
    true = np.zeros((4, 6, 3), np.uint8)
    true[0, 0] = [255, 0, 0]  # top left of the scene
    raw = true[::-1]  # robosuite's opengl convention: rows bottom to top
    wire = raw[::-1, ::-1]  # the released client's rotate_180
    contract = LiberoContract("libero_plus")
    views = contract.review_views({"images": {"head_camera": _png(wire), "left_wrist_camera": _png(wire * 0 + 7)}})
    assert list(views) == list(contract.review_cameras) == ["agentview", "eye_in_hand"]
    np.testing.assert_array_equal(views["agentview"], true)
    assert views["eye_in_hand"].shape == (4, 6, 3) and views["eye_in_hand"].dtype == np.uint8
    with pytest.raises(ValueError, match="left_wrist_camera"):
        contract.review_views({"images": {"head_camera": _png(wire), "left_wrist_camera": None}})
    with pytest.raises(ValueError, match="base64 PNG"):
        decode_view("not an image")
    stream = io.BytesIO()
    Image.fromarray(true).save(stream, format="BMP")
    with pytest.raises(ValueError, match="base64 PNG"):  # an image, but not the PNG the client sends
        decode_view(base64.b64encode(stream.getvalue()).decode())


class Official:
    """The released server's sync executor: a reset empties its buffer; each predict pops one planned row."""

    def __init__(self):
        self.resets, self.predicts = 0, []

    def reset(self):
        self.resets += 1

    def predict(self, payload):
        self.predicts.append(payload["prompt"])
        step = len(self.predicts)
        return {"action": [.01 * step, 0, 0, 1, 0, 0, 0, 1, 0, 1], "step": step, "latency_ms": 1.0}


def test_a_candidate_is_one_fresh_official_chunk_through_the_released_conversion():
    official = Official()
    backend = LiberoBackend(official, mirror_convert)
    contract = LiberoContract("libero_plus")
    contract.review, contract.candidate_rows = True, 10
    backend.update_obs({"images": {"head_camera": _png(np.zeros((2, 2, 3)))}, "prompt": "put the bowl",
                        "state": eef10([0, 0, 1.0])})
    rows = contract.review_chunk(backend)
    assert official.resets == 1 and len(official.predicts) == 10 and len(rows) == 10
    assert [row[0] for row in rows] == pytest.approx([.01 * i for i in range(1, 11)])
    for row in rows:  # each row's raw EEF10 is the one the client will convert
        assert mirror_convert(np.asarray(backend.raw_for(row), np.float32)).tolist() == row
    with pytest.raises(ValueError):
        backend.chunk(0)


def test_review_is_frozen_for_libero_plus_only(tmp_path, robosuite_python, monkeypatch):
    from test_libero_boundary import _synthetic_frozen
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero_plus", "review", libero_python=robosuite_python)
    check_frozen(frozen)
    contract = LiberoContract("libero_plus")
    assert contract.validate_config(frozen)["mode"] == "review" and contract.candidate_rows == 10
    assert isinstance(contract.make_method(frozen, LiberoBackend(None, mirror_convert)), LiberoReviewMethod)
    assert frozen["review"]["control_hz"] == 20 and frozen["review"]["teacher"]["api"] == "codex_app_server"
    assert frozen["review_workspace"]["workspace_bounds_m"] == [[-.5, .5]] * 3
    assert frozen["osc_controller"]["output_max"] == [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]
    prompts = {str(path) for path in teacher.prompt_files("libero_plus").values()}
    prompts.add(str(teacher.prompt_dir("libero_plus") / "task_context.json"))
    assert prompts <= set(frozen["identity_files"])
    for change in ({"max_chunk_steps": 1}, {"review": {**frozen["review"], "control_hz": 25}},
                   {"review": {**frozen["review"], "guard": {}}},
                   {"review": {**frozen["review"], "teacher": {**frozen["review"]["teacher"], "channel": "brain"}}},
                   {"review": {**frozen["review"], "task": " "}}, {"first_decision_seconds": 300},
                   {"review_workspace": {**frozen["review_workspace"], "bounds_frame": "world"}}):
        with pytest.raises(ValueError):
            check_frozen({**frozen, **change})
    # A task without a note would reach the teacher with no task context and no error.
    with pytest.raises(ValueError, match="has no note in the libero_plus teacher's task_context.json"):
        check_frozen({**frozen, "review": {**frozen["review"], "task": "pick_up_the_bowl_table_14"}})
    for benchmark in ("libero", "libero_plus"):
        fast, _, _ = _synthetic_frozen(tmp_path / f"fast-{benchmark}", benchmark, "fast")
        with pytest.raises(ValueError, match="only the review condition"):
            check_frozen({**fast, "review": frozen["review"]})
    plain = {key: value for key, value in frozen.items() if key not in {
        "source_hashes", "checkpoint_sha256", "normalization_sha256", "training_config_sha256",
        "deploy_config_sha256", "kernel_sha256", "source_git", "benchmark_git", "policy_code_hashes",
        "configuration_sha256", "repository", "action_limits", "identity_files"}}
    from oeh_policy import contracts
    from oeh_policy.libero_config import freeze
    # A LIBERO-family benchmark off the review list is refused (LIBERO itself reviews too).
    monkeypatch.setattr(contracts, "REVIEW_BENCHMARKS", tuple(n for n in contracts.REVIEW_BENCHMARKS if n != "libero"))
    with pytest.raises(ValueError, match="review mode is implemented for"):
        freeze({**plain, "benchmark": "libero", "native": {**plain["native"], "seed": 42, "rng_mode": "environment"}})
    with pytest.raises(ValueError):
        LiberoContract("libero").validate_config({**frozen, "benchmark": "libero"})


def test_a_changed_prompt_file_breaks_the_frozen_identity(tmp_path, robosuite_python, monkeypatch):
    from test_libero_boundary import _synthetic_frozen
    prompts = tmp_path / "teacher"
    prompts.mkdir()
    for name in ("gate_prompt.md",):
        (prompts / name).write_text((teacher.PROMPT_DIR / name).read_text())
    own = prompts / "libero_plus"
    own.mkdir()
    for path in teacher.prompt_dir("libero_plus").iterdir():
        (own / path.name).write_text(path.read_text())
    monkeypatch.setattr(teacher, "PROMPT_DIR", prompts)
    frozen, _, _ = _synthetic_frozen(tmp_path / "attempt", "libero_plus", "review", libero_python=robosuite_python)
    check_frozen(frozen)
    (own / "SKILL.md").write_text((own / "SKILL.md").read_text() + "\nchanged\n")
    with pytest.raises(ValueError, match="identities changed"):
        check_frozen(frozen)


def test_task_context_names_the_base_task_goal():
    notes = json.loads((teacher.prompt_dir("libero_plus") / "task_context.json").read_text())["notes"]
    assert len(notes) == 40 and "no_arm_return" not in notes
    context = teacher.task_context("KITCHEN_SCENE8_put_both_moka_pots_on_the_stove", "libero_plus")
    assert context["task"] == "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove" and "requires_arm_return" not in context
    assert "switched on" in context["process"]
    assert teacher.task_context(None, "libero_plus") is None
    text = teacher.prompt_text(None, "libero_plus")
    assert "LIBERO-Plus" in text and "# Unchanged baseline gate prompt" in text and "RoboDojo dual" not in text
    identity = teacher.prompt_identity(None, "libero_plus", ("left",))
    assert identity["tool_sha256"] == digest(review.tool_spec(("left",)))
    assert identity["prompt_sha256"] != teacher.prompt_identity()["prompt_sha256"]


def test_review_rows_are_single_arm_rows():
    row = LiberoEEF10._pose_row(np.zeros(3), DOWN, .3)
    assert set(check_review_row(row, ("left",))) == {"left_ee_pose", "left_ee_joint_state"}


# -- end to end: the released call order, the real kernel, a fake teacher ----------------------------------------

def one_arm_fields(packet):
    current = packet["current_eef"]["left"]
    return {"edit": {"left": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}},
            "target": {"left": {"position": current["position"], "quaternion_wxyz": current["quaternion_wxyz"],
                               "gripper_closed": False}}}


async def test_libero_plus_review_end_to_end(tmp_path, monkeypatch, robosuite_python):
    """LiberoService on the real kernel: OpenWAM's chunk as the candidate, a teacher's student, eef and late decisions
    (a harness hold in between), every row admitted, authorized and acknowledged in the released client's order."""
    import os
    import time
    from oeh_policy.evidence import validate_attempt
    from oeh_policy.libero_server import LiberoService
    from test_libero_boundary import _png, _synthetic_frozen
    from test_review_mode import KEY, FakeTeacher, assessment

    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")

    def student(steps):
        def answer(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": steps, "reason": "aligned",
                    **one_arm_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}
        return answer

    def lift(packet, body):
        fields = one_arm_fields(packet)
        fields["target"]["left"]["position"] = [p + d for p, d in zip(fields["target"]["left"]["position"],
                                                                     [0, 0, .03])]
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 3, "reason": "lift clear of the rim",
                **fields, "assessment": assessment(intent="misaligned")}

    def late(packet, body):
        time.sleep(3.0)  # beyond call_seconds - hold_reserve_s: the harness holds meanwhile
        return student(4)(packet, body)

    teacher_api = FakeTeacher([student(10), lift, late, student(10)])
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir()
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    task = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero_plus", "review", Path(kernel), libero_python=robosuite_python,
                                     review={"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30,
                                             "turn_seconds": 200, "first_call_extra_seconds": 0, "task": task,
                                             "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high",
                                                         "api_key_file": str(key), "base_url": teacher_api.url,
                                                         "request_timeout_s": 10, "max_attempts": 1,
                                                         "retry_delays_s": [0], "prices_usd_per_million":
                                                             {"input": 10, "cached_input": 1, "output": 50}}})
    monkeypatch.setattr("oeh_policy.libero_server.load_official_conversion", lambda *args: mirror_convert)
    official = Official()
    service = LiberoService(frozen, official_server=official)
    arm = Arm([0, 0, 1.0])
    view = _png()
    executed, heights = [], []
    steps = 24
    try:
        await service.reset()
        for step in range(steps):
            response = await service.predict({"type": "obs", "images": {"head_camera": view,
                                              "left_wrist_camera": view}, "prompt": task.replace("_", " "),
                                              "state": arm.state(), "oracle_success": "SECRET"})
            native = mirror_convert(np.asarray(response["action"], dtype=np.float32))
            assert digest(native.tolist()) == response["oeh_ticket"]["action_sha256"]
            arm.step(native)
            executed.append(native.tolist())
            heights.append(float(arm.p[2]))
            state = arm.state()
            ack = await service.receipt({"type": "oeh_receipt", "ticket": response["oeh_ticket"],
                                         "action": native.tolist(), "terminal": step == steps - 1, "state": state,
                                         "state_sha256": digest(state)})
            assert ack["type"] == "oeh_receipt_ack"
    finally:
        await service.close("synthetic_test_end")
        teacher_api.close()
    events = service.runtime.events
    kinds = [event["kind"] for event in events]
    # Decision 0: OpenWAM's ten rows, unchanged (the official chunk after one reset).
    assert [round(row[0], 6) for row in executed[:10]] == pytest.approx([.01 * i for i in range(1, 11)])
    assert all(row[6] == -1 for row in executed[:10])
    # Decision 1: three rows toward a 3 cm lift, each computed from the newest achieved pose.
    assert all(row[2] > 0 for row in executed[10:13]) and heights[12] - heights[9] > .02
    holds = [e["payload"] for e in events if e["kind"] == "review_harness_action" and e["payload"]["kind"] == "hold"]
    assert holds and holds[0]["native_step"] == 13
    assert executed[13][:3] == pytest.approx([0, 0, 0], abs=1e-3)  # the hold keeps the arm where it is
    assert kinds.count("teacher_packet") >= 4 and kinds.count("action_executed") == steps
    packets = [FakeTeacher.latest_packet(body) for body in teacher_api.requests]
    first = packets[0]
    assert first["task_context"] == {"task": task, "process": teacher.task_context(task, "libero_plus")["process"]}
    assert first["student_proposal"]["rows"] == 10 and first["student_proposal"]["frame"] == PROPOSAL_FRAME
    assert set(first["current_eef"]) == {"left"} and first["max_episode_steps"] == 600
    assert first["instruction"] == task.replace("_", " ") and first["sim_time_s"] == 0
    assert packets[1]["previous_result"]["executed_steps"] == 10 and packets[1]["native_step"] == 10
    assert packets[2]["previous_result"]["mode"] == "eef"
    request = json.dumps(teacher_api.requests[0])
    assert "LIBERO-Plus hybrid policy agent" in request and "two RGB views" in request
    assert "SECRET" not in json.dumps(teacher_api.requests)
    images = [c for c in teacher_api.requests[0]["input"][1]["content"] if c["type"] == "input_image"]
    assert len(images) == 2
    assert len(official.predicts) >= 40 and official.resets >= 5  # one reset and ten predicts per candidate
    report = validate_attempt(Path(frozen["output"]))
    assert report["integrity_ok"], report
    assert report["executed_steps"] == steps


def test_a_review_call_is_bounded_inside_the_official_request_timeout():
    from oeh_policy.libero_eval import check_request_timeout, transport_timeout
    cfg = {"mode": "review", "decision_seconds": 60, "review": {"call_seconds": 90, "first_call_extra_seconds": 185}}
    assert transport_timeout(cfg) == 105 and transport_timeout(cfg, first=True) == 290
    check_request_timeout(cfg, {"request_timeout": 300})
    check_request_timeout(cfg, {})  # single_eval.py's default is the pinned value, 300
    with pytest.raises(RuntimeError, match="request_timeout 120"):
        check_request_timeout(cfg, {"request_timeout": 120})
    check_request_timeout({"mode": "hybrid", "decision_seconds": 180}, {"request_timeout": 120})  # unchanged paths


def test_the_server_prestarts_a_codex_teacher_with_the_benchmark_prompt(monkeypatch):
    from oeh_policy import codex_teacher
    from oeh_policy.libero_server import discard_prestart, teacher_prestart
    started, discarded = [], []
    monkeypatch.setattr(codex_teacher, "prestart", lambda cfg, prompt: started.append((cfg, prompt)) or "start")
    monkeypatch.setattr(codex_teacher, "discard", discarded.append)
    codex = {"api": "codex_app_server", "model": "m"}
    assert teacher_prestart({"mode": "hybrid"}) is None
    assert teacher_prestart({"mode": "review", "review": {"teacher": {"api": "openai_responses"}}}) is None
    assert teacher_prestart({"mode": "review", "benchmark": "libero_plus", "review": {"teacher": codex}}) == "start"
    assert started == [(codex, teacher.prompt_text(None, "libero_plus"))]
    discard_prestart(None)
    discard_prestart("start")
    assert discarded == ["start"]
