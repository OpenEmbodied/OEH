"""The review port (docs/benchmark-adapters/README.md): what a benchmark plugs into review mode, and that RoboDojo's
own path through it is the one the formal rounds froze.

test_frozen_review_parity pins the prompt, tool, template and limits; this file pins the seams the port added: the
packet's composition and key order (the teacher reads the packet as compact JSON, so order is teacher-visible), the
per-benchmark prompt sets and intros, the arm-parametrised schemas, the RoboDojo-only settings, that a method on
another action space returns that space's native rows, and the unified space: OpenWAM-α's 80 slots, each space's slot
map and the arms it names, that every space fills them with one meaning, and how OpenWAM's own readers fill them,
against the pinned OpenWAM when OEH_TEST_OPENWAM_ROOT is set.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType

import numpy as np
import pytest

from oeh_policy import action_space, contracts, profiles, review, teacher
from oeh_policy.action_space import RoboDojoEE, RoboTwinEE16, check_review_row, dual_to_ee16, ee16_to_dual
from oeh_policy.claude_code_teacher import CC_FIRST_INTRO, cc_intro
from oeh_policy.codex_teacher import CODEX_FIRST_INTRO, codex_intro
from oeh_policy.contracts import plain, project_state
from oeh_policy.osc_controller import OscScale, read_osc_pose
from oeh_policy.single_arm import rotvec_matrix

from libero_fixtures import FIXTURE

BOUNDS = [[-2, 2], [-2, 2], [-2, 3]]
# XPolicyLab fa431ec's OpenWAM checkout: OEH_TEST_OPENWAM_ROOT (OPENWAM_SOURCE_ROOT is the older name), no default path
# (test_libero_boundary.py).
OPENWAM = Path(os.environ.get("OEH_TEST_OPENWAM_ROOT") or os.environ.get("OPENWAM_SOURCE_ROOT") or "/nonexistent")


def pose(rng, centre):
    q = rng.normal(size=4)
    return np.concatenate([np.asarray(centre, float) + rng.normal(scale=.01, size=3), q / np.linalg.norm(q)])


def robodojo_state(seed=0):
    rng = np.random.default_rng(seed)
    return {"left_ee_pose": pose(rng, [.3, .2, .9]).astype(np.float32),
            "left_ee_joint_state": np.array([1.0], np.float32),
            "right_ee_pose": pose(rng, [.3, -.2, .9]).astype(np.float32),
            "right_ee_joint_state": np.array([.4], np.float32)}


def chunk(state, rows=6):
    return [{"left_ee_pose": (state["left_ee_pose"] + [.002 * i, 0, 0, 0, 0, 0, 0]).astype(np.float32),
             "left_ee_joint_state": np.array([1.0 - .1 * i], np.float32),
             "right_ee_pose": (state["right_ee_pose"] + [0, .002 * i, 0, 0, 0, 0, 0]).astype(np.float32),
             "right_ee_joint_state": np.array([.4], np.float32)} for i in range(rows)]


def method(cls=review.ReviewMethod):
    return cls({"max_chunk_steps": 32, "action_limits": {"left_xyz_bounds": BOUNDS, "right_xyz_bounds": BOUNDS}})


def test_robodojo_packet_state_is_the_frozen_composition():
    """The four packet fields 1ae5f03 built inline in Runtime._review_wake, in the same order and bytes."""
    start, now = robodojo_state(0), robodojo_state(1)
    candidate = chunk(now)
    m = method()
    m.seed(start)
    m.acknowledged(candidate[2])
    measured = project_state(now)
    truncated = {"valid_rows": 6, "of": 8, "reason": "x"}
    expected = {"current_eef": review.eef_view(measured, m.gripper_commands),
                "episode_start_eef": review.eef_view(m.home, None),
                "home_offset": review.home_offset(measured, m.home),
                "student_proposal": {**review.proposal_view(candidate, measured), "truncated": truncated}}
    got = m.packet_state(candidate, now, truncated)
    assert json.dumps(plain(got), separators=(",", ":")) == json.dumps(plain(expected), separators=(",", ":"))
    empty = m.packet_state([], now)
    assert empty["student_proposal"] == {"rows": 0, "table": [], "columns": [], "diagnostics": {}}


def test_robodojo_space_is_the_identity_and_the_default():
    state, space = robodojo_state(), RoboDojoEE()
    rows = chunk(state)
    assert review.ReviewMethod.space.name == "robodojo_ee" and space.arms == review.ARMS
    assert space.review_rows(rows, state) is rows and space.native_rows(rows, state) is rows
    assert plain(space.review_state(state)) == plain(project_state(state))
    assert space.openings(rows[3]) == {"left": pytest.approx(.7), "right": pytest.approx(.4)}


def test_robotwin_ee16_round_trips_through_the_review_layout():
    state = robodojo_state(2)
    row = {key: np.asarray(value, np.float32) for key, value in state.items()}
    native = dual_to_ee16(row)
    assert native.shape == (16,) and native.dtype == np.float32
    assert plain(ee16_to_dual(native)) == plain(row)
    endpose = {"left_endpose": native[0:7], "left_gripper": native[7:8],
               "right_endpose": native[8:15], "right_gripper": native[15:16]}
    space = RoboTwinEE16()
    assert plain(space.review_state(endpose)) == plain(row)
    assert space.openings(native) == {"left": 1.0, "right": pytest.approx(.4)}
    with pytest.raises(ValueError):
        ee16_to_dual(native[:15])


class EE16Method(review.ReviewMethod):
    """The smallest port onto another action space: RoboTwin's EE16 vectors leave the method, never dict rows."""

    space = RoboTwinEE16()

    def student_rows(self, candidate, steps):
        return [np.asarray(row, np.float32).copy() for row in candidate[:steps]]


def test_a_method_on_another_space_returns_that_space_native_rows():
    start = robodojo_state(3)
    endpose = {"left_endpose": start["left_ee_pose"], "left_gripper": start["left_ee_joint_state"],
               "right_endpose": start["right_ee_pose"], "right_gripper": start["right_ee_joint_state"]}
    candidate = [dual_to_ee16(row) for row in chunk(start)]
    m = method(EE16Method)
    m.seed(endpose)
    assert m.gripper_commands == {"left": 1.0, "right": pytest.approx(.4)}
    edit = {arm: {"delta_position": [.01, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}
            for arm in ("left", "right")}
    base = {"observation_id": "o", "candidate_id": "c", "reason": "r"}
    for params in ({"mode": "hold", "steps": 1}, {"mode": "edit", "steps": 3, "edit": edit},
                   {"mode": "student", "steps": 4}):
        rows = m.rows({**base, **params}, candidate, endpose)
        assert rows and all(isinstance(row, np.ndarray) and row.shape == (16,) for row in rows), params["mode"]
    student = m.rows({**base, "mode": "student", "steps": 4}, candidate, endpose)
    assert all(np.array_equal(a, b) for a, b in zip(student, candidate[:4]))
    packet = m.packet_state(candidate, endpose)
    assert packet["student_proposal"]["rows"] == len(candidate)
    m.acknowledged(candidate[5])
    assert m.gripper_commands["left"] == pytest.approx(.5)


def gr1_eef33(rng) -> np.ndarray:
    """A GR1 EEF33 [l_xyz, l_rot6d, l_hand6, r_xyz, r_rot6d, r_hand6, waist3] with orthonormal rot6d blocks."""
    row = []
    for centre in ([.35, .2, .1], [.35, -.2, .1]):
        rotation = action_space.quat_matrix(rng.normal(size=4))
        row += [np.asarray(centre) + rng.normal(scale=.01, size=3), rotation[:, 0], rotation[:, 1],
                rng.uniform(0, 1.5, 6)]
    return np.concatenate([*row, rng.uniform(-.2, .2, 3)]).astype(np.float32)


def test_review_rows_are_checked_for_the_arms_they_name():
    state = robodojo_state()
    assert set(check_review_row(state, review.ARMS)) == set(action_space.review_row_keys(review.ARMS))
    one = {"left_ee_pose": state["left_ee_pose"], "left_ee_joint_state": state["left_ee_joint_state"]}
    assert check_review_row(one, ("left",))["left_ee_pose"].dtype == np.float32
    with pytest.raises(ValueError):
        check_review_row(one, review.ARMS)
    with pytest.raises(ValueError):
        check_review_row(state, ("left",))
    with pytest.raises(ValueError):
        check_review_row({**one, "left_ee_pose": [np.nan] * 7}, ("left",))


def test_schemas_and_tool_follow_the_arms():
    assert review.tool_spec() == review.tool_spec(review.ARMS)
    single = review.tool_spec(("left",))
    assert single["name"] == "robodojo_execute"  # one tool name on every benchmark (README, decisions)
    text = json.dumps(single)
    assert '"left"' in text and '"right"' not in text
    assert review.intent_schema(32) == review.intent_schema(32, review.ARMS)
    assert review.proposal_columns(("left",)) == review.PROPOSAL_COLUMNS[:8]  # a single arm's table is the left half


ASSESSMENT = {"task_progress": {"verified_completed": [], "currently_attempting": "reach", "remaining": ["place"]},
              "current_subgoal": "reach", "execution_status": "failed", "execution_evidence": "missed",
              "expected_next_intent": "reach", "predicted_next_intent": "drift", "intent_status": "misaligned",
              "intent_evidence": "drift"}


def test_arms_without_a_gripper_have_no_gripper_field_anywhere():
    """GR1's review seam (ActionSpace.gripper False): the schemas, the tool, the decision, the proposal table and the
    record carry no gripper field; ``gripper=True`` is the default and RoboDojo's output."""
    assert review.tool_spec(review.ARMS, True) == review.tool_spec()
    assert review.intent_schema(32, review.ARMS, True) == review.intent_schema(32)
    for schema in (review.tool_spec(review.ARMS, False), review.intent_schema(32, review.ARMS, False)):
        text = json.dumps(schema)
        assert "gripper" not in text and '"delta_position"' in text and '"quaternion_wxyz"' in text
    assert review.proposal_columns(review.ARMS, False) == [
        column for column in review.PROPOSAL_COLUMNS if not column.endswith("_opening")]

    current = {arm: {"position": [.3, y, .1], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
               for arm, y in (("left", .2), ("right", -.2))}
    packet = {"request_id": "r", "decision": 2, "native_step": 40, "student_proposal": {"rows": 8},
              "current_eef": current}
    edit = {arm: {"delta_position": [.01, 0, 0], "delta_rotation_vector": [0, 0, .1]} for arm in review.ARMS}
    target = {arm: {"position": [.31, y, .1], "quaternion_wxyz": [1, 0, 0, 0]} for arm, y in (("left", .2),
                                                                                             ("right", -.2))}
    response = {"request_id": "r", "steps": 3, "reason": "fix the reach", "edit": edit, "target": target,
                "assessment": ASSESSMENT}
    decision = review.validate_teacher_response({**response, "mode": "edit"}, packet, review.DEFAULT_LIMITS,
                                                gripper=False)
    assert decision["edit"]["left"] == {"delta_position": [.01, 0, 0], "delta_rotation_vector": [0, 0, .1]}
    decision = review.validate_teacher_response({**response, "mode": "eef"}, packet, review.DEFAULT_LIMITS,
                                                gripper=False)
    assert set(decision["target"]["right"]) == {"position", "quaternion_wxyz"}
    with pytest.raises(ValueError, match="no gripper field"):
        review.validate_teacher_response({**response, "mode": "edit", "edit": {
            **edit, "left": {**edit["left"], "gripper": "keep"}}}, packet, review.DEFAULT_LIMITS, gripper=False)
    with pytest.raises(ValueError, match="no gripper_closed field"):
        review.validate_teacher_response({**response, "mode": "eef", "target": {
            **target, "right": {**target["right"], "gripper_closed": True}}}, packet, review.DEFAULT_LIMITS,
            gripper=False)
    with pytest.raises(ValueError, match="gripper must be keep, open or closed"):
        review.validate_teacher_response({**response, "mode": "edit"}, packet, review.DEFAULT_LIMITS)

    state = {arm + "_ee_pose": np.array([.3, y, .1, 1, 0, 0, 0], np.float32) for arm, y in (("left", .2),
                                                                                         ("right", -.2))}
    rows = [{arm + "_ee_pose": pose + np.float32([.01 * k, 0, 0, 0, 0, 0, 0]) for arm, pose in
             (("left", state["left_ee_pose"]), ("right", state["right_ee_pose"]))} for k in range(3)]
    view = review.proposal_view(rows, state, gripper=False)
    assert view["columns"] == review.proposal_columns(review.ARMS, False) and len(view["table"][0]) == 13
    assert set(view["diagnostics"]["left"]) == {"net_displacement_m", "path_length_m", "max_step_m"}
    record = review.executed_record(1, {"mode": "edit", "steps": 3, "reason": "r"}, rows, 2, "teacher", "both", None,
                                    review.ARMS, False)
    assert "executed_gripper_closed" not in record and record["executed_steps"] == 2
    assert list(review.executed_record(1, {"mode": "hold", "steps": 1}, [], 0, "harness", None, None)) == [
        "decision", "mode", "requested_steps", "executed_steps", "source", "takeover_trigger",
        "executed_gripper_closed", "reason"]  # RoboDojo's frozen record, key order included


def test_intros_name_the_view_count_and_keep_robodojo_text():
    assert teacher.first_intro(3) == teacher.FIRST_INTRO and "three RGB views" in teacher.FIRST_INTRO
    assert codex_intro() == CODEX_FIRST_INTRO and cc_intro() == CC_FIRST_INTRO
    for intro in (teacher.first_intro(2), codex_intro(2), cc_intro(2)):
        assert "two RGB views" in intro and "three RGB views" not in intro
    assert review.rgb_views(5) == "5 RGB views"


def test_prompt_sets_share_the_gate_prompt_and_keep_robodojo_in_place():
    assert teacher.prompt_dir() == teacher.PROMPT_DIR == teacher.prompt_dir("robodojo")
    assert teacher.prompt_dir("libero-plus") == teacher.PROMPT_DIR / "libero_plus"
    files = teacher.prompt_files("robotwin")
    assert list(files) == list(teacher.PROMPT_FILES)
    assert files["gate_prompt.md"] == teacher.PROMPT_DIR / "gate_prompt.md"
    assert files["SKILL.md"] == teacher.PROMPT_DIR / "robotwin" / "SKILL.md"
    assert teacher.prompt_identity() == teacher.prompt_identity(None, "robodojo", review.ARMS)


def test_every_review_benchmark_has_a_complete_prompt_set():
    for name in profiles.REVIEW_BENCHMARKS:
        for path in teacher.prompt_files(name).values():
            assert path.is_file() and path.read_text(encoding="utf-8").strip(), path
        notes = json.loads((teacher.prompt_dir(name) / "task_context.json").read_text(encoding="utf-8"))
        assert isinstance(notes.get("notes"), dict), name


def test_task_context_reports_arm_return_only_where_the_file_lists_it(tmp_path, monkeypatch):
    own = tmp_path / "libero_plus"
    own.mkdir()
    (own / "task_context.json").write_text(json.dumps({"notes": {"put_bowl": "pick the bowl"}}), encoding="utf-8")
    monkeypatch.setattr(teacher, "PROMPT_DIR", tmp_path)
    assert teacher.task_context("put_bowl", "libero_plus") == {"task": "put_bowl", "process": "pick the bowl"}
    assert teacher.task_context("unknown", "libero_plus") is None
    assert teacher.task_context(None, "libero_plus") is None


def test_review_mode_is_refused_off_the_review_benchmarks(monkeypatch):
    assert profiles.REVIEW_BENCHMARKS[0] == "robodojo"
    assert contracts.check_review_benchmark("robodojo", {"guard": {}, "schedule": "on_stall"}) == "robodojo"
    # LIBERO reviews too: a registered benchmark left off the list is refused.
    monkeypatch.setattr(contracts, "REVIEW_BENCHMARKS", tuple(n for n in contracts.REVIEW_BENCHMARKS if n != "libero"))
    with pytest.raises(ValueError, match="review mode is implemented for"):
        contracts.check_review_benchmark("libero", {})
    with pytest.raises(ValueError):
        contracts.check_review_benchmark("not_a_benchmark")


def test_robodojo_only_settings_stay_on_robodojo(monkeypatch):
    monkeypatch.setattr(contracts, "REVIEW_BENCHMARKS", ("robodojo", "robotwin"))
    assert contracts.check_review_benchmark("robotwin", {"teacher": {"channel": "python"}}) == "robotwin"
    for review_block, words in (({"guard": {"enforce": True}}, "review.guard"),
                                ({"schedule": "on_stall"}, "on_stall"),
                                ({"on_stall": {}}, "on_stall"),
                                ({"teacher": {"channel": "brain"}}, "channel brain")):
        with pytest.raises(ValueError, match=words):
            contracts.check_review_benchmark("robotwin", copy.deepcopy(review_block))


def test_every_registered_space_is_a_complete_action_space():
    assert action_space.SPACES["robodojo_ee"] is RoboDojoEE and action_space.SPACES["robotwin_ee16"] is RoboTwinEE16
    for name, cls in action_space.SPACES.items():
        space = cls()
        assert space.name == name and space.native and space.arms
        for hook in ("review_state", "review_rows", "native_rows", "openings"):
            assert getattr(cls, hook) is not getattr(action_space.ActionSpace, hook), (name, hook)


def test_the_unified_space_is_openwam_alphas_80_slots():
    """Each arm's 10-slot end-effector block [xyz, rot6d, gripper] then its 24 hand joints, 12 reserved slots, no
    gaps (openwam-alpha-finetuning.md)."""
    assert action_space.UNIFY_DIM == 80
    spans = sorted(action_space.SLOTS.values())
    assert spans[0][0] == 0 and spans[-1][1] == 80 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert action_space.SLOTS["reserved"] == (68, 80) and action_space.EEF_SLOTS == {"left": 0, "right": 34}
    for arm, start in action_space.EEF_SLOTS.items():
        assert [action_space.SLOTS[arm + part] for part in ("_eef_xyz", "_eef_rot6d", "_gripper", "_hand")] == [
            (start, start + 3), (start + 3, start + 9), (start + 9, start + 10), (start + 10, start + 34)]


def test_slot_maps_read_openwams_spec_and_name_the_arms():
    assert action_space.slot_map(["0-9", "34-43"]) == tuple(range(10)) + tuple(range(34, 44))
    # unify_action.py's own example: raw 0..8 -> 0..8, raw 9 -> 31, raw 10..17 -> 33..40.
    assert action_space.slot_map(["0-8", 31, "33-40"]) == tuple(range(9)) + (31,) + tuple(range(33, 41))
    for bad in ([], ["5-3"], ["0-9", "9"], ["79-80"], ["x"], ["1-x"], [-1], [True]):
        with pytest.raises(ValueError):
            action_space.slot_map(bad)
    assert action_space.unified_arms(["0-9", "34-43"]) == ("left", "right")
    assert action_space.unified_arms(["0-9"]) == ("left",) and action_space.unified_arms(["34-43"]) == ("right",)
    # Hands and part of a block have no review fields on arms with a gripper: OpenWAM's GR1 map (arms without a
    # gripper slot, hands, a waist) and a bare position + rot6d.
    for spec in (["0-8", "10-15", "34-42", "44-49", "68-70"], ["0-8"], ["0-9", "10-15"]):
        with pytest.raises(ValueError, match="whole end-effector blocks"):
            action_space.unified_arms(spec)
    # A space without gripper slots (GR1) reads 9-slot pose blocks; its arms' hand slots and the reserved slots are
    # carried natively, a gripper slot or another arm's hand never.
    gr1 = ["0-8", "10-15", "34-42", "44-49", "68-70"]
    assert action_space.unified_arms(gr1, gripper=False) == ("left", "right")
    assert action_space.unified_arms(["0-8", "10-33"], gripper=False) == ("left",)
    assert action_space.carried_slots(gr1, gripper=False) == (*range(10, 16), *range(44, 50), 68, 69, 70)
    assert action_space.carried_slots(["0-9", "34-43", "68-70"]) == action_space.reserved_slots(
        ["0-9", "34-43", "68-70"])
    for spec in (["0-9"], ["0-8", "43"], ["0-8", "44-49"], ["10-15"], ["0-7"], ["0-8", "34-41"]):
        with pytest.raises(ValueError, match="without a gripper slot"):
            action_space.unified_arms(spec, gripper=False)
    # Reserved slots ride along natively, outside the unified meaning: OpenWAM's EBench (a base) and RoboCasa365 (base
    # motion and a control mode) maps.
    assert action_space.unified_arms(["0-9", "34-43", "68-70"]) == ("left", "right")
    assert action_space.unified_arms(["0-9", "68-72"]) == ("left",)
    assert action_space.reserved_slots(["0-9", "34-43", "68-70"]) == (68, 69, 70)
    assert action_space.reserved_slots(["0-9", "68-72"]) == tuple(range(68, 73))
    assert action_space.reserved_slots(["0-9", "34-43"]) == ()


def test_every_space_declares_openwams_slot_map_and_its_arms_follow():
    assert {name: cls.unify_action_map for name, cls in action_space.SPACES.items()} == {
        "robodojo_ee": ("0-9", "34-43"), "robotwin_ee16": ("0-9", "34-43"), "libero_eef10": ("0-9",),
        "robocasa_gr1_eef33": ("0-8", "10-15", "34-42", "44-49", "68-70"),
        "vlabench_ee": ("0-9",), "robocasa365_action12": ("0-9", "68-72"),
        "ebench_ee": ("0-9", "34-43", "68-70")}
    for cls in action_space.SPACES.values():
        assert cls.arms == action_space.unified_arms(cls.unify_action_map, cls.gripper)
        # A space names what it carries outside its arms' blocks exactly when its map fills some.
        assert bool(cls.carried) == bool(action_space.carried_slots(cls.unify_action_map, cls.gripper)), cls.__name__
        if cls.gripper:
            assert bool(cls.carried) == bool(action_space.reserved_slots(cls.unify_action_map)), cls.__name__
    assert action_space.LiberoEEF10.arms == ("left",) and action_space.LiberoEEF10.arm == "left"
    assert not action_space.RoboCasaGR1EEF33.gripper and action_space.RoboCasaGR1EEF33.arms == ("left", "right")
    assert {name: profile.arms for name, profile in profiles.PROFILES.items()} == {
        "single_arm_eef": ("left",), "dual_arm_ee16": ("left", "right"), "gr1_eef33": ("left", "right"),
        "single_arm_ee": ("left",), "mobile_arm_eef12": ("left",),
        "dual_arm_mobile_ee": ("left", "right")}


def test_review_rows_round_trip_through_the_unified_vector():
    state = robodojo_state(4)
    vector, mask = action_space.to_unified(state, review.ARMS)
    assert vector.shape == (80,) and vector.dtype == np.float32
    assert mask.tolist() == [slot in action_space.slot_map(RoboDojoEE.unify_action_map) for slot in range(80)]
    np.testing.assert_allclose(vector[0:3], state["left_ee_pose"][:3])
    np.testing.assert_allclose(vector[34:37], state["right_ee_pose"][:3])
    rotation = action_space.quat_matrix(state["left_ee_pose"][3:])
    np.testing.assert_allclose(vector[3:9], np.concatenate([rotation[:, 0], rotation[:, 1]]), atol=1e-6)
    assert vector[9] == pytest.approx(1.0) and vector[43] == pytest.approx(-.2)  # 2 * opening - 1: +1 open
    assert not vector[~mask].any()
    back = action_space.from_unified(vector, review.ARMS)
    for arm in review.ARMS:
        np.testing.assert_allclose(back[arm + "_ee_pose"][:3], state[arm + "_ee_pose"][:3], atol=1e-6)
        assert review.angle_between(back[arm + "_ee_pose"][3:], state[arm + "_ee_pose"][3:]) < 1e-3  # sign-free
        np.testing.assert_allclose(back[arm + "_ee_joint_state"], state[arm + "_ee_joint_state"], atol=1e-6)
    single = {"left_ee_pose": state["left_ee_pose"], "left_ee_joint_state": np.array([0.0], np.float32)}
    vector, mask = action_space.to_unified(single, ("left",))
    assert mask[:10].all() and not mask[10:].any() and vector[9] == -1.0
    with pytest.raises(ValueError):
        action_space.to_unified(single, review.ARMS)
    with pytest.raises(ValueError):
        action_space.from_unified(np.zeros(80), ("left",))  # a zero rot6d is no rotation
    with pytest.raises(ValueError):
        action_space.from_unified(np.zeros(20), ("left",))


def test_every_benchmark_fills_the_80_slots_with_one_meaning():
    """The re-adjusted unified space: a state and its rows land in the same slots with the same meaning on every
    benchmark, metres in its world frame, the rot6d of the actual orientation, the gripper as 2 * opening - 1 and
    rows as absolute targets, where OpenWAM's own readers differ by dataset (module docstring)."""
    state = robodojo_state(3)
    robodojo = RoboDojoEE()
    vector, mask = robodojo.unified_state(state)
    expected, expected_mask = action_space.to_unified(state, robodojo.arms)
    np.testing.assert_array_equal(vector, expected)
    assert mask.tolist() == expected_mask.tolist() and mask.sum() == 20
    rows = chunk(state, 4)
    vectors, row_mask = robodojo.unified_rows(rows, state)
    assert vectors.shape == (4, 80) and vectors.dtype == np.float32 and row_mask.tolist() == mask.tolist()
    np.testing.assert_allclose(vectors[:, 34:37], [row["right_ee_pose"][:3] for row in rows], atol=1e-6)
    np.testing.assert_allclose(vectors[:, 9], [2 * row["left_ee_joint_state"][0] - 1 for row in rows], atol=1e-6)
    with pytest.raises(ValueError):
        robodojo.unified_rows([], state)

    # RoboTwin's native identity orientation is the identity rot6d here; OpenWAM's reader, reading the wxyz
    # quaternion as xyzw, fills a half turn about x instead (the pinned test below).
    native = {"left_endpose": [.1, .2, .9, 1, 0, 0, 0], "left_gripper": [1.0],
              "right_endpose": [.1, -.2, .9, 1, 0, 0, 0], "right_gripper": [0.0]}
    robotwin = RoboTwinEE16()
    vector, mask = robotwin.unified_state(native)
    for start in action_space.EEF_SLOTS.values():
        np.testing.assert_allclose(vector[start + 3:start + 9], [1, 0, 0, 0, 1, 0], atol=1e-7)
    np.testing.assert_allclose(vector[[0, 1, 2, 34, 35, 36]], [.1, .2, .9, .1, -.2, .9], atol=1e-6)
    assert vector[9] == 1.0 and vector[43] == -1.0 and mask.sum() == 20
    ee16 = [dual_to_ee16(row) for row in chunk(state, 3)]
    vectors, _ = robotwin.unified_rows(ee16, native)
    np.testing.assert_array_equal(vectors, [action_space.to_unified(ee16_to_dual(row), review.ARMS)[0] for row in ee16])

    # LIBERO: the state block is the achieved EEF10 OpenWAM is given, and the rows hold the absolute targets their
    # deltas command from the measured pose, where OpenWAM's action block holds the normalized OSC delta itself.
    scale = OscScale(read_osc_pose(FIXTURE))
    libero = action_space.LiberoEEF10(scale)
    down = rotvec_matrix([np.pi, 0, 0])
    eef10 = np.concatenate([[.1, 0, 1.0], down[:, 0], down[:, 1], [.5]]).astype(np.float32)
    vector, mask = libero.unified_state(eef10)
    np.testing.assert_allclose(vector[:10], eef10, atol=1e-6)
    assert mask[:10].all() and not mask[10:].any() and not vector[10:].any()
    step = scale.to_physical([.2, 0, 0, 0, 0, 0])[0]
    vectors, _ = libero.unified_rows([[.2, 0, 0, 0, 0, 0, -1]] * 3, eef10)
    np.testing.assert_allclose(vectors[:, 0], [.1 + step * k for k in (1, 2, 3)], atol=1e-6)
    np.testing.assert_allclose(vectors[:, 3:9], np.tile(eef10[3:9], (3, 1)), atol=1e-6)
    assert vectors[:, 9].tolist() == [1.0, 1.0, 1.0]  # LIBERO's -1 opens; the unified gripper says +1, open

    # RoboCasa GR1: the EEF33 pose blocks in the fixed robot-base frame, absolute targets; no gripper slot, and the
    # hands and the waist OpenWAM's map puts in hand and reserved slots are carried natively (0 and masked here).
    gr1 = action_space.RoboCasaGR1EEF33()
    eef33 = gr1_eef33(np.random.default_rng(5))
    vector, mask = gr1.unified_state({"eef33": eef33})
    assert mask.tolist() == [slot in (*range(0, 9), *range(34, 43)) for slot in range(80)]
    np.testing.assert_allclose(vector[0:9], eef33[0:9], atol=1e-6)  # an orthonormal rot6d reads back unchanged
    np.testing.assert_allclose(vector[34:43], eef33[15:24], atol=1e-6)
    assert not vector[~mask].any() and vector[9] == 0 and vector[43] == 0
    rows = [eef33 + np.r_[[.01 * k, 0, 0], np.zeros(30)].astype(np.float32) for k in (1, 2)]
    vectors, row_mask = gr1.unified_rows(rows, {"eef33": eef33})
    assert row_mask.tolist() == mask.tolist()
    np.testing.assert_allclose(vectors[:, 0], [eef33[0] + .01, eef33[0] + .02], atol=1e-6)
    # VLABench: the measured end-effector site pose in its world frame and the measured finger gap as the opening,
    # where OpenWAM's reader fills the base-frame position and upstream's inverted open flag (the pinned test below);
    # rows are the absolute world-frame targets the released client hands VLABench's evaluator.
    vlabench = action_space.VLABenchEE()
    flagged = {"ee_state": [.1, -.2, 1.0, *action_space.matrix_quat(down), 1.0], "finger_qpos": [.01, .01],
               "robot_frame": [0, -.4, .78]}
    vector, mask = vlabench.unified_state(flagged)
    assert mask[:10].all() and not mask[10:].any() and not vector[10:].any()
    np.testing.assert_allclose(vector[:9], [.1, -.2, 1.0, *down[:, 0], *down[:, 1]], atol=1e-6)
    assert vector[9] == pytest.approx(-.5)  # fingers 1 cm each: opening .25; upstream's flag (1) is not read
    rows = [[.1, -.2, 1.0 - .01 * k, np.pi, 0, 0, .04, .04] for k in (1, 2, 3)]
    vectors, _ = vlabench.unified_rows(rows, flagged)
    np.testing.assert_allclose(vectors[:, :3], [row[:3] for row in rows], atol=1e-6)
    np.testing.assert_allclose(vectors[:, 3:9], np.tile(vector[3:9], (3, 1)), atol=1e-6)
    assert vectors[:, 9].tolist() == [1.0, 1.0, 1.0]  # both fingers 0.04: open
    # RoboCasa365: the arm rides a mobile base. The state block is the grip site's world pose (the base's world pose
    # times the base-frame pose OpenWAM is given), the rows the arm's targets placed in the world at the current base
    # pose, and the base motion and control mode OpenWAM's map puts in reserved slots 68-72 stay masked.
    robocasa = action_space.RoboCasa365Action12()
    turn, down = rotvec_matrix([0, 0, np.pi / 2]), rotvec_matrix([np.pi, 0, 0])  # the base faces world +y
    native = {"base_position": [1.0, 2.0, .7], "base_rotation": [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)],
              "end_effector_position_relative": [.5, 0, .3], "end_effector_rotation_relative": [1, 0, 0, 0],
              "gripper_qpos": [.04, -.04]}
    vector, mask = robocasa.unified_state(native)
    np.testing.assert_allclose(vector[:3], [1.0, 2.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(vector[3:9], np.concatenate([(turn @ down)[:, 0], (turn @ down)[:, 1]]), atol=1e-6)
    assert vector[9] == pytest.approx(1.0) and mask[:10].all() and not mask[10:].any() and not vector[10:].any()
    driving = [[.2, 0, 0, 0, 0, 0, -1, .5, 0, 0, 0, 1]] * 3  # the arm forward in the base frame while the base drives
    vectors, row_mask = robocasa.unified_rows(driving, native)
    np.testing.assert_allclose(vectors[:, 1], [2.5 + .01 * k for k in (1, 2, 3)], atol=1e-6)  # base +x is world +y
    np.testing.assert_allclose(vectors[:, [0, 2]], [[1.0, 1.0]] * 3, atol=1e-6)
    assert row_mask.tolist() == mask.tolist() and not vectors[:, 10:].any()
    assert vectors[:, 9].tolist() == [1.0, 1.0, 1.0]  # gripper_close -1 opens
    # EBench: each arm's block holds its pose in that arm's own base frame (GenManip publishes no world pose of the arm
    # bases, EBenchEE) and the opening mean finger / 0.044 m; the base displacement OpenWAM's map puts in 68-70 rides
    # natively, 0 and masked here, and a correction's rows hold the base.
    ebench = action_space.EBenchEE()
    measured = {"left_ee_pose": [.3, .2, .1, 1, 0, 0, 0], "right_ee_pose": [.3, -.2, .1, 0, 0, 0, 1],
                "gripper": [.044, .044, .011, .011], "base": [.5, -.2, .1]}
    vector, mask = ebench.unified_state(measured)
    np.testing.assert_allclose(vector[[0, 1, 2, 34, 35, 36]], [.3, .2, .1, .3, -.2, .1], atol=1e-6)
    np.testing.assert_allclose(vector[3:9], [1, 0, 0, 0, 1, 0], atol=1e-7)
    np.testing.assert_allclose(vector[37:43], [-1, 0, 0, 0, -1, 0], atol=1e-6)  # half a turn about z
    assert vector[9] == 1.0 and vector[43] == pytest.approx(-.5) and mask.sum() == 20 and not mask[68:].any()
    native = {"action": [([.31, .2, .1], [1.0, 0, 0, 0], [.022, .022]), ([.3, -.2, .12], [0, 0, 0, 1.0], [0.0, 0.0])],
              "control_type": "ee_pose", "is_rel": False, "base_motion": [.01, 0.0, .5], "base_is_rel": True}
    vectors, row_mask = ebench.unified_rows([native] * 2, measured)
    np.testing.assert_allclose(vectors[:, [0, 36]], [[.31, .12]] * 2, atol=1e-6)
    np.testing.assert_allclose(vectors[:, [9, 43]], [[0.0, -1.0]] * 2, atol=1e-6)
    assert row_mask.tolist() == mask.tolist() and not vectors[:, 68:].any()
    back = ebench.native_rows(ebench.review_rows([native], measured), measured)[0]
    assert back["base_motion"] == [0.0, 0.0, 0.0] and back["base_is_rel"] is True and back["is_rel"] is False
    for ours, theirs in zip(back["action"], native["action"]):
        np.testing.assert_allclose(sum(map(list, ours), []), sum(map(list, theirs), []), atol=1e-6)
    assert ebench.openings(native) == {"left": pytest.approx(.5), "right": 0.0}


@pytest.fixture
def pinned_openwam(monkeypatch):
    """Loads pinned OpenWAM source files without their packages' heavyweight __init__ (torch, h5py), and forgets every
    openwam module they imported afterwards."""
    if not (OPENWAM / "openwam/dataloader/utils/unify_action.py").is_file():
        pytest.skip("pinned OpenWAM source not available (set OEH_TEST_OPENWAM_ROOT)")
    before = {key for key in sys.modules if key.split(".")[0] == "openwam"}
    for package in ("openwam", "openwam.dataloader", "openwam.dataloader.utils"):
        stub = ModuleType(package)
        stub.__path__ = [str(OPENWAM / package.replace(".", "/"))]
        monkeypatch.setitem(sys.modules, package, stub)

    def load(relative):
        name = relative[:-3].replace("/", ".") if relative.startswith("openwam/") else "pinned_" + Path(relative).stem
        spec = importlib.util.spec_from_file_location(name, OPENWAM / relative)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    yield load
    for key in [key for key in sys.modules if key.split(".")[0] == "openwam" and key not in before]:
        del sys.modules[key]


def test_the_unified_space_and_slot_maps_are_the_pinned_openwams(pinned_openwam):
    """XPolicyLab fa431ec's OpenWAM: its UNIFY_DIM and slot table, each benchmark's unify_action_map, its spec parser
    on every map its dataloader configs declare, and its own packers: RoboDojo's (before its reader moves each pose
    into its arm's base frame) and LIBERO's state fill the blocks as the unified space does, while RoboTwin's builds
    rot6d from the native wxyz quaternion read as xyzw, one of the differences the unified space re-adjusts."""
    unify = pinned_openwam("openwam/dataloader/utils/unify_action.py")
    assert unify.UNIFY_DIM == action_space.UNIFY_DIM
    contract = (OPENWAM / "assets/openwam_usage_docs/openwam-alpha-finetuning.md").read_text(encoding="utf-8")
    table = {}
    for low, high, words in re.findall(r"^(\d+)(?::(\d+))?\s+((?:left|right|reserved)\b.*)$", contract, re.M):
        table[(int(low), int(high or int(low) + 1))] = words
    assert sorted(table) == sorted(action_space.SLOTS.values())
    for name, span in action_space.SLOTS.items():
        assert table[span].split()[0] == name.split("_")[0], name
    maps = {}
    for config in sorted((OPENWAM / "configs/dataloader").rglob("*.yaml")):
        for key, value in re.findall(r"^(unify_(?:action|state)_map):\s*(\[.*\])", config.read_text(), re.M):
            maps[f"{config.stem}.{key}"] = json.loads(value)
            assert action_space.slot_map(maps[f"{config.stem}.{key}"]) == tuple(unify.parse_unify_spec(
                maps[f"{config.stem}.{key}"]).tolist()), config.name
    for name, benchmark in (("robodojo_ee", "robodojo"), ("robotwin_ee16", "robotwin"), ("libero_eef10", "libero"),
                            ("robocasa_gr1_eef33", "robocasa_gr1"), ("robocasa365_action12", "robocasa365")):
        assert list(action_space.SPACES[name].unify_action_map) == maps[benchmark + ".unify_action_map"], name

    rng = np.random.default_rng(7)
    state = robodojo_state(5)
    dual = unify.parse_unify_spec(list(RoboDojoEE.unify_action_map))
    poses = pinned_openwam("openwam/dataloader/utils/poses.py")
    packed = poses.arms_to_eef20(state["left_ee_pose"], state["left_ee_joint_state"], state["right_ee_pose"],
                                 state["right_ee_joint_state"])
    theirs, their_mask = unify.map_to_unify(packed.astype(np.float64), dual)
    ours, mask = RoboDojoEE().unified_state(state)
    assert mask.tolist() == their_mask.tolist()
    grips = [9, 43]  # RoboDojo's raw gripper is the opening; min-max normalization makes it 2 * opening - 1
    np.testing.assert_allclose(np.delete(ours, grips), np.delete(theirs, grips), atol=2e-6)
    np.testing.assert_allclose(ours[grips], 2 * theirs[grips] - 1, atol=1e-6)

    conversion = pinned_openwam("benchmarks/utils/action_conversion.py")
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    position = np.array([.1, -.2, 1.0])
    width = .03
    eef10 = conversion.libero_obs_to_eef10(position, quaternion[[1, 2, 3, 0]], [width / 2, -width / 2])
    libero = action_space.LiberoEEF10()
    ours, mask = libero.unified_state(eef10)
    theirs, their_mask = unify.map_to_unify(eef10.astype(np.float64), unify.parse_unify_spec(["0-9"]))
    assert mask.tolist() == their_mask.tolist()
    np.testing.assert_allclose(ours, theirs, atol=2e-6)  # the state OEH reads is the proprio OpenWAM is given

    endpose = np.concatenate([position, quaternion])  # RoboTwin's native wxyz (transforms3d mat2quat)
    eef20 = conversion.robotwin_endpose_to_eef20d(endpose, endpose, [1.0], [0.0])
    native = {"left_endpose": endpose, "left_gripper": [1.0], "right_endpose": endpose, "right_gripper": [0.0]}
    ours, _ = action_space.RoboTwinEE16().unified_state(native)
    reordered = action_space.to_unified({"left_ee_pose": np.concatenate([position, quaternion[[3, 0, 1, 2]]]),
                                         "left_ee_joint_state": [1.0]}, ("left",))[0]
    np.testing.assert_allclose(eef20[:3], ours[:3], atol=1e-6)
    np.testing.assert_allclose(eef20[3:9], reordered[3:9], atol=2e-6)
    assert not np.allclose(eef20[3:9], ours[3:9], atol=1e-3)
    identity = conversion.quat_xyzw_to_rot6d(np.array([[1.0, 0, 0, 0]]))[0]  # native identity, read as xyzw
    np.testing.assert_allclose(identity, [1, 0, 0, 0, -1, 0], atol=1e-6)  # a half turn about x

    # VLABench: OpenWAM's reader fills the position relative to the robot base and upstream's open flag (1 when the
    # fingers are nearly closed); the unified state keeps the world-frame position and the measured opening. The
    # rot6d is the same, and the released client's conversion of an EEF10 row lands on the same world-frame pose.
    assert list(action_space.SPACES["vlabench_ee"].unify_action_map) == maps["vlabench.unify_action_map"]
    base = np.array([0, -.4, .78])
    native = {"ee_state": np.concatenate([position, quaternion, [1.0]]), "finger_qpos": [0.0, 0.0],
              "robot_frame": base}
    eef10 = conversion.vlabench_obs_to_eef10(native["ee_state"], base)
    ours, _ = action_space.VLABenchEE().unified_state(native)
    np.testing.assert_allclose(eef10[:3] + base, ours[:3], atol=1e-6)
    np.testing.assert_allclose(eef10[3:9], ours[3:9], atol=2e-6)
    assert (eef10[9], ours[9]) == (1.0, -1.0)  # closed fingers: upstream's flag 1, the unified gripper -1
    pos, euler, grip = conversion.eef10_to_vlabench_ee(np.concatenate([eef10[:9], [1.0]]), base)
    vectors, _ = action_space.VLABenchEE().unified_rows([np.concatenate([pos, euler, grip])], native)
    np.testing.assert_allclose(vectors[0, :9], ours[:9], atol=2e-6)
    assert vectors[0, 9] == 1.0  # an EEF10 gripper of 1 opens both fingers


def test_the_gr1_space_is_the_pinned_openwams_eef33(pinned_openwam):
    """OpenWAM's GR1 kinematics (fa431ec, openwam/dataloader/utils/gr1_kinematics.py): the EEF33 layout, its unified
    destinations and the rot6d convention the GR1 space reads and writes, so a correction's row is the pose the IK
    solves for and keeps the hands and the waist it is given."""
    kinematics = pinned_openwam("openwam/dataloader/utils/gr1_kinematics.py")
    space = action_space.RoboCasaGR1EEF33
    assert kinematics.EEF33_DIM == space.DIM
    assert kinematics.EEF33_SLICES == {"left_pose": space.POSE["left"], "left_hand": space.HAND["left"],
                                       "right_pose": space.POSE["right"], "right_hand": space.HAND["right"],
                                       "waist": space.WAIST}
    assert tuple(kinematics.EEF33_UNIFY_DST.tolist()) == action_space.slot_map(space.unify_action_map)
    eef33 = gr1_eef33(np.random.default_rng(11))
    skewed = eef33.copy()
    skewed[3:9] += np.float32([.05, -.02, .01, .03, .02, -.04])  # OpenWAM's rows need not be orthonormal
    for row in (eef33, skewed):
        poses = space.poses(row)
        held = space.carried_values(eef33)
        native = space(hold=lambda: held).native_rows([poses], {"eef33": eef33})[0]
        for arm in ("left", "right"):
            wanted = kinematics.rot6d_to_matrix(row[space.POSE[arm]][3:9])  # what the released IK solves for
            np.testing.assert_allclose(action_space.quat_matrix(poses[arm + "_ee_pose"][3:]), wanted, atol=2e-6)
            np.testing.assert_allclose(kinematics.rot6d_to_matrix(native[space.POSE[arm]][3:9]), wanted, atol=2e-6)
            np.testing.assert_allclose(native[space.POSE[arm]][:3], row[space.POSE[arm]][:3], atol=1e-6)
            np.testing.assert_array_equal(native[space.HAND[arm]], eef33[space.HAND[arm]])
        np.testing.assert_array_equal(native[space.WAIST], eef33[space.WAIST])

def test_ebench_fills_the_blocks_as_openwams_ebench_bridge_does(pinned_openwam):
    """XPolicyLab fa431ec's EBench bridge helpers (benchmarks/utils/action_conversion.py) against EBenchEE: the slot
    map is configs/dataloader/ebench.yaml's; the proprio packer fills each arm block with the xyz and the rot6d of the
    wxyz quaternion in that arm's base frame, as the unified space does, and the mean finger in metres, where the
    unified gripper is 2 * mean / 0.044 - 1; it puts the rendered base displacement in 68-70, which the unified space
    leaves 0 and masked; and the action converter's dicts are the native rows EBenchEE reads and writes."""
    unify = pinned_openwam("openwam/dataloader/utils/unify_action.py")
    config = (OPENWAM / "configs/dataloader/ebench.yaml").read_text(encoding="utf-8")
    declared = json.loads(re.search(r"^unify_action_map:\s*(\[.*\])", config, re.M).group(1))
    assert list(action_space.EBenchEE.unify_action_map) == declared
    conversion = pinned_openwam("benchmarks/utils/action_conversion.py")
    rng = np.random.default_rng(11)
    poses = {"left": pose(rng, [.35, .1, .2]), "right": pose(rng, [.35, -.1, .2])}
    nested = [[poses[arm][:3].tolist(), poses[arm][3:].tolist()] for arm in ("left", "right")]
    gripper = np.array([.044, .040, .011, .013], dtype=np.float32)
    rendered = conversion.ebench_render_state_base([.51, -.2, .1], [.5, -.2, .09])
    raw23 = conversion.ebench_obs_to_raw23(nested, gripper, rendered)
    theirs, their_mask = unify.map_to_unify(raw23.astype(np.float64), unify.parse_unify_spec(declared))
    state = {"left_ee_pose": poses["left"], "right_ee_pose": poses["right"], "gripper": gripper.astype(float),
             "base": [.51, -.2, .1]}
    ebench = action_space.EBenchEE()
    ours, mask = ebench.unified_state(state)
    assert mask.tolist() == [bool(their_mask[slot]) and slot < 68 for slot in range(80)]
    grips = [9, 43]
    np.testing.assert_allclose(np.delete(ours[:68], grips), np.delete(theirs[:68], grips), atol=2e-6)
    np.testing.assert_allclose(ours[grips], 2 * theirs[grips] / 0.044 - 1, atol=1e-5)
    assert their_mask[68:71].all() and not their_mask[71:].any() and not mask[68:].any() and not ours[68:].any()
    np.testing.assert_allclose(theirs[68:71], rendered, atol=1e-6)

    # OpenWAM's raw-23 action -> the bridge's dict, which the space reads back to the same targets; a correction row
    # built from those targets is the same dict with the base held.
    action = raw23.astype(np.float64).copy()
    action[9], action[19], action[20:23] = .05, .011, [.01, -.002, .5]  # a grip beyond the range, clipped to 0.044
    native = conversion.raw23_to_ebench_action(action)
    rows = ebench.review_rows([native], state)
    for arm, start in (("left", 0), ("right", 10)):
        np.testing.assert_allclose(rows[0][arm + "_ee_pose"][:3], action[start:start + 3], atol=1e-6)
        rotation = action_space.quat_matrix(rows[0][arm + "_ee_pose"][3:])
        np.testing.assert_allclose(np.concatenate([rotation[:, 0], rotation[:, 1]]), action[start + 3:start + 9],
                                   atol=2e-6)
    assert rows[0]["left_ee_joint_state"][0] == 1.0 and rows[0]["right_ee_joint_state"][0] == pytest.approx(.25)
    back = ebench.native_rows(rows, state)[0]
    assert back["base_motion"] == [0.0, 0.0, 0.0] and native["base_motion"] == pytest.approx([.01, -.002, .5])
    for ours_arm, their_arm in zip(back["action"], native["action"]):
        for mine, other in zip(ours_arm, their_arm):
            np.testing.assert_allclose(mine, other, atol=1e-6)
