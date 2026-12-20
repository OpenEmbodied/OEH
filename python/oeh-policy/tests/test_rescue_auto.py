"""Review ladder L3: truth-triggered program rescue cells (oeh_policy.rescue_auto)."""
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from oeh_policy import rescue_auto
from oeh_policy.contracts import digest, validate_review
from oeh_policy.review_rescue_cell import check_source
from oeh_policy.runtime import Runtime
from oeh_policy.sim_truth import tool_center

from test_review_replay import REFERENCE, REFERENCE_DIGEST
from test_review_judgement import QUIET
from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config
from test_review_rescue_cell import GUARD, events_of, payloads

KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
LIMITS = {"correction_max_translation_m": 0.05, "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
          "row_max_translation_m": 0.02, "row_max_rotation_rad": 0.1, "student_max_steps": 32, "home_max_steps": 32,
          "home_open_threshold": 0.8}
AUTO = {"rescue_cell": True, "judgement": True, "guard": {**GUARD, "release_check": 2},
        "sim_truth": {"objects": ["car", "box"]}, "rescue_auto": {}}
VALID = {**REFERENCE, **AUTO}


def test_validate_rescue_auto_and_its_needs():
    out = validate_review(VALID)["rescue_auto"]
    assert out == {**rescue_auto.DEFAULTS, "triggers": rescue_auto.DEFAULT_TRIGGERS}
    assert validate_review({**VALID, "rescue_auto": {"rows": 8, "triggers": {"max_mismatch_m": 0.08}}})["rescue_auto"][
        "triggers"]["max_mismatch_m"] == 0.08
    for review, message in (
            ({**VALID, "rescue_cell": False, "rescue_auto": {}}, "rescue_cell"),
            ({k: v for k, v in VALID.items() if k != "sim_truth"}, "sim_truth"),
            ({**VALID, "guard": {"enforce": True, "release_check": 2}}, "hold_grip"),
            ({**VALID, "rescue_auto": {"rows": 0}}, "rows"),
            ({**VALID, "rescue_auto": {"x": 1}}, "takes"),
            ({**VALID, "rescue_auto": {"triggers": {"y": 1}}}, "triggers takes"),
            ({**VALID, "rescue_auto": {"probe": 1}}, "boolean")):
        with pytest.raises(ValueError, match=message):
            validate_review(review)


def test_without_the_keys_the_review_block_and_its_hash_are_unchanged():
    assert digest(validate_review(REFERENCE)) == REFERENCE_DIGEST


def packet(arm="right", position=(0.35, 0.0, 1.05), quaternion=(1, 0, 0, 0), grip=0.5, decision=3):
    other = "left" if arm == "right" else "right"
    return {"decision": decision, "native_step": 10 * decision, "request_id": f"r{decision}", "remaining_steps": 500,
            "task_started": True, "review_guard": {"release_looked": True, "release_rows": {arm: 3}},
            "current_eef": {arm: {"gripper_command": grip, "position": list(position), "quaternion_wxyz": list(quaternion),
                                  "rpy_deg": [0, 0, 0]},
                            other: {"gripper_command": 1.0, "position": [-0.3, 0.3, 1.0], "quaternion_wxyz": [1, 0, 0, 0],
                                    "rpy_deg": [0, 0, 0]}}}


def truth(car_pos, right_pos, right_quat=(1, 0, 0, 0), car_quat=(1, 0, 0, 0), qualifies=False, checks=None):
    checks = checks if checks is not None else {
        "is_pointA_in_B_functional_bbox(label_A=car, label_B=box, B_functional_tag=box_bottom)": qualifies,
        "is_axis_aligned(label_A=car, axis_A=[-1, 0, 0], world_axis=[1, 0, 0], align_threshold=60)": True}
    return {"native_step": 1, "objects": {"car": {"pos": list(car_pos), "quat": list(car_quat), "qualifies": qualifies,
                                                   "checks": checks},
                                          "box": {"pos": [0.6, 0.0, 1.0], "quat": [1, 0, 0, 0]}},
            "arms": {"left": {"pos": [-0.3, 0.3, 1.0], "quat": [1, 0, 0, 0], "opening": 1.0},
                     "right": {"pos": list(right_pos), "quat": list(right_quat), "opening": 0.5}}}


def cfg(**more):
    return {**rescue_auto.DEFAULTS, "triggers": dict(rescue_auto.DEFAULT_TRIGGERS), "_locate": False, **more}


def test_regrip_is_one_closed_row_and_a_hold():
    plan = rescue_auto.Plan("regrip", "right", "car", {"kind": "truth_carry_slip", "measured": {}}, LIMITS, cfg())
    spec = plan.next_cell(packet(), truth((0.5, 0, 1.02), (0.35, 0, 1.05)))
    assert spec["phase"] == "regrip" and spec["rows"] == 4 and spec["gripper"] == "closed"
    check_source(spec["code"])
    assert '"gripper": "closed"' in spec["code"] and "HOLD = 3" in spec["code"]
    plan.cells.append({"status": "completed"})
    assert plan.next_cell(packet(), truth((0.5, 0, 1.02), (0.35, 0, 1.05))) is None and plan.why == "done"


def test_regrasp_chains_open_lift_approach_descend_close_lift_within_the_envelope():
    plan = rescue_auto.Plan("regrasp", "right", "car", {"kind": "truth_carry_slip", "measured": {}}, LIMITS, cfg())
    p = packet(position=(0.35, 0.0, 1.05))
    dropped = truth((0.62, 0.08, 0.80), (0.35, 0.0, 1.05))
    phases, targets = [], []
    for _ in range(40):
        spec = plan.next_cell(p, dropped)
        if spec is None:
            break
        check_source(spec["code"])
        phases.append(spec["phase"])
        goals = json.loads(spec["code"].split("GOALS = ", 1)[1].split("\n", 1)[0])
        start = np.asarray(p["current_eef"]["right"]["position"])
        for g in goals:
            assert np.linalg.norm(np.asarray(g["pose"]["position"]) - start) <= 0.05 + 1e-6, (spec["phase"], g)
        assert spec["rows"] <= cfg()["rows"]
        targets.append(goals[-1]["pose"]["position"])
        plan.cells.append({"status": "completed"})
        p = packet(position=goals[-1]["pose"]["position"])  # the arm arrives where the cell aimed
        if spec["phase"] == "lift":
            dropped = truth((0.62, 0.08, 0.80), p["current_eef"]["right"]["position"])
            dropped["objects"]["car"]["pos"] = tool_center(dropped["arms"]["right"])  # it is in the fingers now
    assert phases[0] == "open_lift" and "approach" in phases and "descend" in phases
    assert phases[-3:] == ["close", "lift"][-2:] or phases[-2:] == ["close", "lift"]
    assert plan.why == "done"
    tcp_before_close = tool_center({"pos": targets[phases.index("close") - 1], "quat": [1, 0, 0, 0]})
    assert abs(tcp_before_close[0] - 0.62) < 0.02 and abs(tcp_before_close[1] - 0.08) < 0.02
    assert abs(tcp_before_close[2] - (0.80 + rescue_auto.GRASP_DZ)) < 0.02


def test_regrasp_leaves_a_far_object_to_the_model():
    plan = rescue_auto.Plan("regrasp", "right", "car", {"kind": "truth_carry_slip", "measured": {}}, LIMITS, cfg())
    assert plan.next_cell(packet(), truth((1.5, 0, 0.8), (0.35, 0, 1.05))) is None
    assert plan.why == "object_out_of_reach"


def test_prerelease_turns_about_z_then_moves_toward_the_box():
    checks = {"is_axis_aligned(label_A=car, axis_A=[-1, 0, 0], world_axis=[1, 0, 0], align_threshold=60)": False,
              "is_pointA_in_B_functional_bbox(label_A=car, label_B=box, B_functional_tag=box_bottom)": False}
    plan = rescue_auto.Plan("prerelease", "right", "car", {"kind": "truth_release_check", "measured": {}}, LIMITS, cfg())
    p = packet(position=(0.40, 0.0, 1.05))
    t = truth((0.55, 0.0, 1.03), (0.40, 0.0, 1.05), car_quat=(1, 0, 0, 0), checks=checks)  # -x axis points to -x: 180 off
    spec = plan.next_cell(p, t)
    assert spec["phase"] == "turn" and spec["extra"]["axis_angle_deg"] == 180.0
    assert abs(abs(spec["extra"]["delta_rad"]) - 0.35) < 1e-6  # clamped to one cell's envelope
    goals = json.loads(spec["code"].split("GOALS = ", 1)[1].split("\n", 1)[0])
    q = goals[0]["pose"]["quaternion_wxyz"]
    assert abs(2 * math.acos(abs(q[0])) - 0.35) < 1e-3 and goals[0]["rows"] == 4
    # the tool centre stays put under the turn
    assert np.linalg.norm(np.asarray(tool_center({"pos": goals[0]["pose"]["position"], "quat": q}))
                          - np.asarray(tool_center({"pos": [0.40, 0, 1.05], "quat": [1, 0, 0, 0]}))) < 1e-3
    plan.cells.append({"status": "completed"})
    aligned = copy.deepcopy(t)
    aligned["objects"]["car"]["quat"] = [0, 0, 0, 1]  # turned 180: axis now aligned
    aligned["objects"]["car"]["checks"][next(iter(checks))] = True
    spec = plan.next_cell(p, aligned)
    assert spec["phase"] == "centre"
    goals = json.loads(spec["code"].split("GOALS = ", 1)[1].split("\n", 1)[0])
    assert 0.04 < np.linalg.norm(np.asarray(goals[0]["pose"]["position"]) - np.asarray([0.40, 0, 1.05])) <= 0.05
    assert goals[0]["pose"]["position"][0] > 0.40
    plan.cells.append({"status": "completed"})
    assert plan.next_cell(p, truth((0.60, 0.0, 1.03), (0.40, 0.0, 1.05), qualifies=True)) is None
    assert plan.why == "done"


def test_probe_code_makes_at_least_ten_calls_and_passes_the_source_check():
    plan = rescue_auto.Plan("probe", "right", None, {"kind": "probe", "measured": None}, LIMITS, cfg())
    spec = plan.next_cell(packet(), truth((0.5, 0, 1.02), (0.35, 0, 1.05)))
    check_source(spec["code"])
    code = spec["code"]  # 3 state + 2x3 eef_target + 2 hold = 11 calls at run time
    assert code.count("api.state()") == 3 and code.count("range(3)") == 2 and code.count("api.hold(1)") == 2
    assert "api.locate" not in code
    from oeh_policy.code_execution.planner_cells import RESCUE_LOCATE_METHODS
    locate = rescue_auto.Plan("probe", "right", None, {"kind": "probe", "measured": None}, LIMITS, cfg(_locate=True))
    code = locate.next_cell(packet(), None)["code"]
    check_source(code, RESCUE_LOCATE_METHODS)
    assert code.count("api.locate") == 2


# -- on the real Kernel ------------------------------------------------------------------------------------------------

def student(packet, steps=4):
    return {'request_id': packet['request_id'], 'mode': 'student', 'steps': steps, 'reason': 'go', 'rescue': None,
            **empty_fields(packet), 'assessment': assessment(first=not packet['task_started']), 'judgement': QUIET}


async def run_with_truth(runtime, observation, calls, truth_of):
    """The official loop with the gateway's sim_truth on every acknowledgement: ``truth_of(step, state)``."""
    got = []
    await runtime.update_obs(observation)
    for index in range(calls):
        rows = await runtime.get_action()
        got.append(rows)
        for row in rows:
            ticket = await runtime.before_action(row)
            observation["state"].update(copy.deepcopy(row))
            await runtime.after_action(ticket, row, observation["state"], False,
                                       sim_truth=truth_of(runtime.gate.step, observation["state"]))
            await runtime.update_obs(observation)
    return got


def truth_from_state(dropped_after):
    """The right arm carries the car until ``dropped_after`` steps; then the car lies on the table."""
    def truth_of(step, state):
        right = np.asarray(state["right_ee_pose"], dtype=float).ravel()
        pose = {"pos": right[:3].tolist(), "quat": right[3:7].tolist(), "opening": 0.5}
        car = tool_center(pose) if step < dropped_after else [0.5, -0.1, 0.3]
        return {"objects": {"car": {"pos": car, "quat": [1, 0, 0, 0], "qualifies": False,
                                    "checks": {"is_pointA_in_B_functional_bbox(label_A=car, label_B=box, B_functional_tag=box_bottom)": False}},
                            "box": {"pos": [0.6, 0.0, 0.3], "quat": [1, 0, 0, 0]}},
                "arms": {"left": {"pos": [0.2, 0.1, 0.5], "quat": [1, 0, 0, 0], "opening": 0.1}, "right": pose},
                "stages": [], "success_checks": [False], "stage_count": 0, "success": False}
    return truth_of


@KERNEL
async def test_a_carry_slip_starts_a_regrasp_chain_the_model_never_sees(config, observation, tmp_path):
    observation["state"]["right_ee_joint_state"] = np.array([.5], np.float32)  # a closed grip (the ledger reads 0.9 open)
    teacher = FakeTeacher([lambda packet, body: student(packet)])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **AUTO)
    cfgd["review"]["rescue_auto"] = {"rows": 6, "max_cells": 3}
    cfgd["native_step_limit"] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        # the first packet's ledger says the right gripper is open (0.9); make the student close it: the fake chunk
        # keeps the joint state, so set the command the ledger reads
        runtime.method.gripper_commands["right"] = 0.5
        got = await run_with_truth(runtime, observation, 40, truth_from_state(dropped_after=5))
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    kinds = [e["kind"] for e in events]
    assert "sim_truth" in kinds and "rescue_auto_trigger" in kinds
    [plan] = payloads(events, "rescue_auto_plan")
    assert plan["program"] == "regrasp" and plan["arm"] == "right"
    cells = payloads(events, "rescue_auto_cell")
    assert cells and cells[0]["phase"] == "open_lift"
    results = payloads(events, "rescue_cell_result")
    assert all(r["status"] in ("completed", "expired") for r in results), results
    checks = payloads(events, "rescue_auto_truth_check")
    assert checks and all(c["truth"] is not None for c in checks)
    [done] = payloads(events, "rescue_auto_result")
    assert done["cells"] and done["why"] in ("max_cells", "done", "regrasp_missed")
    # the packets the cells ran on never reached the model; the model's next packet carries the chain
    seen = [teacher.latest_packet(body) for body in teacher.requests]
    assert all("rescue_cell" in p for p in seen)
    carried = [p for p in seen if p["rescue_cell"].get("last_result", {}).get("auto")]
    assert carried and carried[0]["rescue_cell"]["last_result"]["auto"]["program"] == "regrasp"
    identity = json.loads(Path(cfgd["output"], "identity.json").read_text())
    assert identity["review"]["rescue_auto"]["schema"] == rescue_auto.SCHEMA


# ------------------------------------------------------------------------------------------- H3e: model chain

def test_model_switch_is_boolean_and_excludes_the_probe():
    base = {**VALID, "rescue_auto": {"model": True}}
    assert validate_review(copy.deepcopy(base))["rescue_auto"]["model"] is True
    with pytest.raises(ValueError, match="model must be boolean"):
        validate_review({**VALID, "rescue_auto": {"model": 1}})
    with pytest.raises(ValueError, match="exclude each other"):
        validate_review({**VALID, "rescue_auto": {"model": True, "probe": True}})


def test_the_required_view_names_the_subgoal_and_the_tool_centre():
    plan = rescue_auto.ModelPlan("right", "car", {"kind": "truth_carry_slip", "measured": {}}, {"max_cells": 3})
    truth = {"objects": {"car": {"pos": [0.5, 0, 0.3], "quat": [1, 0, 0, 0], "qualifies": False, "checks": {"a": False}},
                         "box": {"pos": [0.6, 0, 0.3], "quat": [1, 0, 0, 0]}},
             "arms": {"right": {"pos": [0.3, 0, 0.5], "quat": [1, 0, 0, 0], "opening": 0.2}}}
    view = rescue_auto._required_view(plan, {"native_step": 7}, truth, {"max_cells": 3, "_rescue_cell_rows": 4}, LIMITS)
    assert view["subgoal"] == {"object": "car", "arm": "right", "qualifies": False, "checks": {"a": False},
                               "gripper_open": False, "done": False}
    assert view["truth"]["tcp"]["right"] == [0.45, 0.0, 0.5] and view["chain"]["cells_left"] == 3
    assert "mode rescue" in view["instructions"] and "0.05" in view["instructions"]
    truth["objects"]["car"]["qualifies"] = True
    truth["arms"]["right"]["opening"] = 0.9
    assert plan.subgoal(truth)["done"] is True


def truth_model(dropped_after, done_after):
    """The car slips at ``dropped_after``; from ``done_after`` on the simulator says it is in the box and released."""
    base = truth_from_state(dropped_after)

    def truth_of(step, state):
        truth = base(step, state)
        if step >= done_after:
            truth["objects"]["car"]["qualifies"] = True
            truth["arms"]["right"]["opening"] = 0.9
        return truth
    return truth_of


@KERNEL
async def test_a_carry_slip_asks_the_model_for_cells_until_the_truth_says_done(config, observation, tmp_path):
    from test_review_rescue_cell import STEP_RIGHT, rescue as rescue_answer
    observation["state"]["right_ee_joint_state"] = np.array([.5], np.float32)
    declined = []

    def answer(packet, body):
        required = packet.get("rescue_cell", {}).get("required")
        if required and not declined:
            declined.append(packet["decision"])  # once: a student answer while required is refused
            return student(packet)
        if required:
            return rescue_answer(packet, STEP_RIGHT, steps=4)
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **AUTO)
    cfgd["review"]["rescue_auto"] = {"model": True, "rows": 6, "max_cells": 4}
    cfgd["native_step_limit"] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        runtime.method.gripper_commands["right"] = 0.5
        got = await run_with_truth(runtime, observation, 40, truth_model(dropped_after=5, done_after=40))
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    kinds = [e["kind"] for e in events]
    assert "rescue_auto_trigger" in kinds and "rescue_auto_required" in kinds
    [plan] = payloads(events, "rescue_auto_plan")
    assert plan["program"] == "model" and plan["arm"] == "right" and plan["object"] == "car"
    invalid = [row["error"] for row in payloads(events, "teacher_invalid")]
    assert any("rescue_cell.required" in error for error in invalid), invalid
    cells = payloads(events, "rescue_auto_cell")
    assert cells and all(c["program"] == "model" for c in cells)
    results = payloads(events, "rescue_cell_result")
    assert results and all(r["status"] == "completed" and r["acknowledged_rows"] == 2 for r in results), results
    [done] = payloads(events, "rescue_auto_result")
    assert done["why"] in ("subgoal_done", "max_cells") and len(done["cells"]) == len(cells)
    seen = [teacher.latest_packet(body) for body in teacher.requests]
    required = [p["rescue_cell"]["required"] for p in seen if p.get("rescue_cell", {}).get("required")]
    assert required and required[0]["subgoal"]["object"] == "car" and "instructions" in required[0]
    # a second required packet follows the first cell directly: OpenWAM did not run in between
    steps = sorted({p["native_step"] for p in seen if p.get("rescue_cell", {}).get("required")})
    assert len(steps) >= 2 and all(b - a == 2 for a, b in zip(steps, steps[1:])), steps
    identity = json.loads(Path(cfgd["output"], "identity.json").read_text())
    assert identity["review"]["rescue_auto"]["model"] is True
