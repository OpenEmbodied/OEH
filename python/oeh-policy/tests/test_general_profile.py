"""review.profile general (oeh_policy.general): one task-agnostic configuration (docs/general-trunk/README.md)."""
import copy
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from oeh_policy.contracts import digest, validate_review
from oeh_policy.general import profile, prompt, skills, takeover, task_text
from oeh_policy.general.cell import GeneralCell
from oeh_policy.general.observation import extras, with_cameras
from oeh_policy.review import DEFAULT_LIMITS, ReviewMethod
from oeh_policy.review_guard import ReviewGuard
from oeh_policy.runtime import Runtime

from test_review_replay import REFERENCE, REFERENCE_DIGEST
from test_review_judgement import GOOD
from test_review_mode import ChunkBackend, FakeTeacher, assessment, review_config
from test_review_rescue_cell import events_of, payloads, rescue, seen_packets, student
from test_rescue_auto import run_with_truth

KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
DESCRIPTION = "## Description\n\nMove the thing onto the marker.\n\n## Scoring\n\n- 0: not there.\n- 100: there."
SHIM = {"schema": "oeh.general.description-shim.v1", "repository": "https://example.invalid/benchmark", "commit": "0" * 40,
        "commit_date": "2026-01-01T00:00:00+00:00", "retrieved": "2026-01-02", "table_sha256": "1" * 64}
GENERAL = {
    "profile": "general", "judgement": True, "rescue_cell": True, "rescue_cell_rows": 400,
    "guard": {"enforce": True, "handback_failed": 3, "handback_still": 2, "wrist_turn_deg": 120, "show_bounds": True,
              "even_eef": True, "home_lift": True},
    "rescue_skills": {"enabled": True, "primitives": ["move_to", "move_both", "set_opening", "locate"],
                      "truth_in_cell": False, "model_cells": True,
                      "locate": {"provider": "general", "socket": "/nonexistent/general-locate.sock"}},
    "takeover_program": {"budget_steps": 400, "max_programs": 6, "cooldown": 1, "advisory": True, "lock_mode": "advise",
                         "observed_only": True, "triggers": {"truth": [], "start": False, "model": True}},
    "task_text": {"source": "shim", "detailed_instruction": DESCRIPTION, "shim": SHIM}}
VALID = {**{key: value for key, value in REFERENCE.items() if key != "task"}, **GENERAL}
# What must not be in anything the model is shown under the profile: the benchmark's return and open checks, the
# tool-centre offset measured from the simulator, base-model statistics of earlier rounds, and task content.
NEVER = (r"(?<![\d.])0\.15(?!\d)", r"(?<!\d)20 degrees", r"(?<![\d.])0\.8(?!\d)", r"(?<![\d.])0\.75(?!\d)",
         r"(?<![\d.])0\.6(?!\d)", "make_kong", "ten tasks", r"62\.6", r"π0\.5", r"api\.truth", "task_context",
         "requires_arm_return", "recipe", r"takeover\.evidence", "simulator's", "tool cent(re|er)")


def never(text):
    """The first of NEVER found in ``text``, or None."""
    import re
    return next((pattern for pattern in NEVER if re.search(pattern, text)), None)


def test_without_the_key_the_review_block_and_its_hash_are_unchanged():
    assert digest(validate_review(copy.deepcopy(REFERENCE))) == REFERENCE_DIGEST
    with pytest.raises(ValueError, match='task_text belongs to review.profile general'):
        validate_review({**REFERENCE, "task_text": {"source": "observation"}})


def test_the_block_validates_and_has_no_open_threshold():
    review = validate_review(copy.deepcopy(VALID))
    assert review["profile"] == "general" and review["task"] is None
    assert review["limits"] == profile.limits() and "home_open_threshold" not in review["limits"]
    assert set(DEFAULT_LIMITS) - set(review["limits"]) == {"home_open_threshold"}
    assert validate_review(copy.deepcopy(review)) == review  # a frozen block validates to itself
    assert review["takeover_program"] == {"budget_steps": 400, "max_programs": 6, "cooldown": 1, **takeover.FIXED}


@pytest.mark.parametrize("change, message", [
    ({"sim_truth": {"objects": ["a"]}}, "takes no"),
    ({"rescue_auto": {}}, "takes no"),
    ({"replay_prefix": {"file": "x", "native_steps": 1}}, "takes no"),
    ({"task_protocol": "press_by_number-public-v1"}, "takes no"),
    ({"rescue_progress": {"socket": "/x"}}, "takes no"),
    ({"notes_store": {}}, "takes no"),
    ({"student_subgoal": True}, "takes no"),
    ({"task": "classify_objects"}, "review.task must be left out"),
    ({"limits": {"home_open_threshold": 0.8}}, "default review limits"),
    ({"guard": {**GENERAL["guard"], "handback_home": True}}, "benchmark check"),
    ({"guard": {**GENERAL["guard"], "grip_note": True, "hold_grip": True}}, "benchmark check"),
    ({"guard": {**GENERAL["guard"], "final_home_steps": 40}}, "benchmark check"),
    ({"guard": {**GENERAL["guard"], "release_check": 2}}, "benchmark check"),
    ({"rescue_skills": {**GENERAL["rescue_skills"], "primitives": ["move_to", "locate", "regrasp"]}}, "exactly"),
    ({"rescue_skills": {**GENERAL["rescue_skills"], "truth_in_cell": True}}, "truth_in_cell false"),
    ({"rescue_skills": {**GENERAL["rescue_skills"], "pose_provider": "truth"}}, "takes exactly"),
    ({"rescue_skills": {**GENERAL["rescue_skills"], "locate": {"provider": "perception", "socket": "/x"}}}, "provider"),
    ({"takeover_program": {**GENERAL["takeover_program"], "recipes": {"a": "b"}}}, "takes exactly"),
    ({"takeover_program": {**GENERAL["takeover_program"], "observed_only": False}}, "observed_only"),
    ({"takeover_program": {**GENERAL["takeover_program"], "triggers": {"truth": [], "start": True, "model": True}}}, "triggers"),
    ({"takeover_program": {**GENERAL["takeover_program"], "budget_steps": 401}}, r"budget_steps must be 1\.\.400"),
    ({"task_text": {"source": "recipe"}}, "task_text takes source"),
    ({"task_text": {"source": "shim", "detailed_instruction": DESCRIPTION}}, "detailed_instruction and shim"),
    ({"judgement": False}, "judgement and review.rescue_cell"),
    ({"profile": "other"}, "must be 'general'")])
def test_everything_per_task_or_from_the_truth_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        validate_review({**copy.deepcopy(VALID), **change})


def test_the_prompt_is_one_text_with_no_check_number_and_no_task():
    text = prompt.text()
    assert text == prompt.text() and prompt.identity({})["prompt_sha256"] == digest(text)
    shown = text + skills.TOOL_TEXT + takeover.INSTRUCTIONS + takeover.FIRST
    assert never(shown) is None, never(shown)
    assert "task_description" in text and "## Plan" in text and "first packet" in text
    for word in ("remaining_steps", "max_episode_steps", "step limit", "steps remaining"):
        assert word not in shown, word
    assert "limited number of control steps" in text  # one sentence, no number, the same for every task
    assert "episode only" in text  # the plan holds for this episode and is written by the model


def test_home_goes_to_the_recorded_start_and_asks_nothing_of_the_grippers(config, observation):
    config = {**config, "mode": "review", "review": validate_review(copy.deepcopy(VALID))}
    method = ReviewMethod(config)
    assert "home_open_threshold" not in method.limits
    method.seed(observation["state"])
    start = {arm: observation["state"][arm + "_ee_pose"].copy() for arm in ("left", "right")}
    moved = copy.deepcopy(observation["state"])
    moved["right_ee_pose"][:3] += np.array([0.03, 0.0, 0.02], np.float32)
    method.gripper_commands = {"left": 0.0, "right": 0.3}  # both closed: the frozen levels refuse home here
    rows = method.rows({"observation_id": "o", "candidate_id": "c", "mode": "home", "steps": 8, "reason": "back"}, None, moved)
    assert np.allclose(rows[-1]["right_ee_pose"][:3], start["right"][:3], atol=1e-6)  # the start pose itself
    assert all(float(row["right_ee_joint_state"][0]) == pytest.approx(0.3) for row in rows)  # the commands as they were
    frozen = ReviewMethod({**config, "review": validate_review(copy.deepcopy(REFERENCE))})
    frozen.seed(observation["state"])
    frozen.gripper_commands = {"left": 0.0, "right": 0.3}
    with pytest.raises(ValueError, match="open both grippers"):
        frozen.rows({"observation_id": "o", "candidate_id": "c", "mode": "home", "steps": 8, "reason": "back"}, None, moved)


def test_the_guard_names_the_base_policy_and_states_no_return_check():
    review = validate_review(copy.deepcopy(VALID))
    bounds = {arm: [[-1, 1]] * 3 for arm in ("left", "right")}
    guard = ReviewGuard(review["guard"], 32, bounds, baseline_text=True, base=profile.BASE)
    text = " ".join(guard.sentences.values())
    assert "OpenWAM" not in text and profile.BASE in text
    assert never(text) is None, never(text)
    for word in ("home_offset", "grip_note", "release_check"):
        assert word not in text, word
    frozen = ReviewGuard(validate_review(copy.deepcopy(REFERENCE))["guard"], 32, bounds, baseline_text=True)
    assert "OpenWAM" in " ".join(frozen.sentences.values())  # the frozen levels' sentences are untouched


def test_the_description_comes_from_the_observation_first_and_never_from_the_short_instruction():
    cfg = {"review": {"task_text": task_text.validate(GENERAL["task_text"])}}
    shim = task_text.resolve(cfg, None)
    assert (shim["text"], shim["origin"]) == (DESCRIPTION, "shim")
    observed = task_text.resolve(cfg, {"extra_info": {"detailed_instruction": "## Description\n\nOther."}})
    assert observed["origin"] == "observation" and observed["differs_from_shim"] is True
    with pytest.raises(ValueError, match="needs the official detailed description"):
        task_text.resolve({"review": {"task_text": {"source": "observation"}}}, {"instruction": "short"})


def test_the_two_extras_are_copied_apart_and_nothing_else(observation):
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION, "layout": "SECRET"}
    observation["vision"]["cam_head"].update(intrinsic_matrix=np.eye(3), extrinsic_matrix=np.eye(4), depth="SECRET")
    extra = extras(observation)
    assert extra["extra_info"] == {"detailed_instruction": DESCRIPTION}
    assert set(extra["vision"]["cam_head"]) == {"intrinsic_matrix", "extrinsic_matrix"} and extra["vision"]["cam_left_wrist"] == {}
    assert "SECRET" not in json.dumps(extra)
    pinned = {"vision": {cam: {"color": view["color"]} for cam, view in observation["vision"].items()}, "state": {}}
    merged = with_cameras(pinned, extra)
    assert set(merged["vision"]["cam_head"]) == {"color", "intrinsic_matrix", "extrinsic_matrix"}
    assert set(pinned["vision"]["cam_head"]) == {"color"}  # the base policy's observation is not touched
    assert "joint_state" not in extra and "joint_state" not in merged  # this observation carries no joint angles
    observation["state"].update(left_arm_joint_state=np.arange(6, dtype=np.float32), right_arm_joint_state=[0.0] * 6)
    joints = extras(observation)["joint_state"]
    assert joints == {"left_arm_joint_state": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "right_arm_joint_state": [0.0] * 6}
    assert with_cameras(pinned, extras(observation))["joint_state"] == joints and "joint_state" not in pinned
    assert extras({"vision": {}, "joint_state": joints})["joint_state"] == joints  # already projected by the gateway
    with pytest.raises(ValueError, match="finite joint values"):
        extras({**observation, "state": {"left_arm_joint_state": [float("nan")]}})
    with pytest.raises(ValueError, match="3x3"):
        extras({**observation, "vision": {**observation["vision"], "cam_head": {"intrinsic_matrix": np.eye(4)}}})


class Arm:
    """A stand-in for the host: both arms go where a step sends them, unless ``stuck``."""

    def __init__(self, stuck=()):
        self.eef = {arm: {"position": [0.2, y, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper_command": 1.0,
                          "gripper_state": 1.0} for arm, y in (("left", 0.1), ("right", -0.1))}
        self.stuck, self.calls = set(stuck), []

    def __call__(self, method, params):
        self.calls.append((method, copy.deepcopy(params)))
        if method == "state":
            return {"eef": copy.deepcopy(self.eef)}
        if method == "skill_eef":
            self._go(params["arm"], params)
        elif method == "skill_eef2":
            for arm, pose in params["targets"].items():
                self._go(arm, pose)
        elif method == "skill_opening":
            self.eef[params["arm"]]["gripper_command"] = params["command"]
        elif method == "skill_locate":
            return {"views": {}, "position": None, "note": "asked " + params["text"]}
        return {"executed_rows": params.get("steps", 0)}

    def _go(self, arm, pose):
        if arm not in self.stuck:
            self.eef[arm].update(position=list(pose["position"]), quaternion_wxyz=list(pose["quaternion_wxyz"]))


def api_with(arm):
    limits = {key: profile.limits()[key] for key in ("correction_max_translation_m", "correction_max_rotation_rad",
                                                     "row_max_translation_m", "row_max_rotation_rad", "correction_max_steps")}
    api = skills.make_api(None, {"limits": limits})
    api._call = arm
    return api


def test_move_to_chains_bounded_steps_to_a_far_pose_of_the_reported_end_effector():
    arm = Arm()
    api = api_with(arm)
    target = {"position": [0.5, -0.3, 0.7], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    out = api.move_to("right", target, gripper="closed", path=[[0.2, -0.1, 0.7]])
    assert out["reached"] and not out["blocked"] and out["refused"] is None and out["error"]["position_m"] < 0.01
    assert np.allclose(arm.eef["right"]["position"], target["position"], atol=0.01)  # the pose itself: no offset added
    steps = [params for method, params in arm.calls if method == "skill_eef"]
    assert all(1 <= step["steps"] <= 5 and step["gripper"] == "closed" for step in steps)
    assert max(np.linalg.norm(np.subtract(b["position"], a["position"])) for a, b in zip(steps, steps[1:])) <= 0.05 + 1e-9
    assert out["rows"] == sum(step["steps"] for step in steps)


def test_a_blocked_arm_is_reported_and_the_chain_stops():
    arm = Arm(stuck={"right"})
    out = api_with(arm).move_to("right", {"position": [0.5, -0.1, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]})
    assert out["blocked"] and not out["reached"]
    assert sum(1 for method, _ in arm.calls if method == "skill_eef") <= skills.BLOCKED_AFTER + skills.NO_GAIN_AFTER


def test_move_both_set_opening_and_locate():
    arm = Arm()
    api = api_with(arm)
    out = api.move_both({"left": {"position": [0.3, 0.2, 0.6], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
                         "right": {"position": [0.25, -0.1, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}})
    assert out["left"]["reached"] and out["right"]["reached"]
    assert api.set_opening("left", 0.35) == {"rows": 1, "refused": None} and arm.eef["left"]["gripper_command"] == 0.35
    assert api.locate("the thing")["note"] == "asked the thing"
    assert ("skill_locate", {"text": "the thing", "cameras": None}) in arm.calls


def test_under_the_profile_the_gateway_passes_on_the_official_calls_only():
    from oeh_policy.deploy import NativeGateway

    class Env:
        step_lim, take_action_cnt = 123, [7]

        def is_episode_end(self):
            return False

    frozen = NativeGateway(Env(), None, None)
    assert frozen.step_lim == 123  # every earlier configuration: the pass-through as it was
    general = NativeGateway(Env(), None, None, general_observation={"extra_info"})
    assert general.is_episode_end() is False
    for name in ("step_lim", "take_action_cnt", "eval_cfg", "task_name"):
        with pytest.raises(AttributeError, match="official|only"):
            getattr(general, name)


def test_the_takeover_budget_does_not_depend_on_the_steps_left():
    class Stand:
        cfg = {"native_step_limit": 5, "review": {"takeover_program": {"budget_steps": 400, "max_programs": 6, "cooldown": 1}}}
        gate = type("gate", (), {"step": 4})

        def __init__(self, output):
            self.output = output
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        assert takeover.GeneralTakeover(Stand(pathlib.Path(tmp))).budget_now() == 400
    assert profile.policy_overrides()["native_step_limit"] == profile.EPISODE_STEP_CEILING


def test_where_no_program_may_start_there_is_one_reason(tmp_path):
    class Stand:
        cfg = {"review": {"takeover_program": {"budget_steps": 400, "max_programs": 2, "cooldown": 1}}}
        output = tmp_path
        emit = staticmethod(lambda kind, payload: None)
    policy = takeover.GeneralTakeover(Stand())
    packet = {"decision": 5, "request_id": "r"}
    assert policy.unavailable(packet) is None and policy.view(None, packet, True)["available"] is True
    policy.quiet_until = 6
    assert "just ended" in policy.unavailable(packet) and "OpenWAM" not in policy.unavailable(packet)
    assert policy.view(None, packet, True)["available"] is False
    policy.quiet_until = 5
    policy.programs = [{"summary": {}}, {"summary": {}}]
    assert policy.unavailable(packet) == "every program this episode may run has been used"
    view = policy.view(None, packet, True)
    assert view["available"] is False and view["programs_left"] == 0 and "instructions" not in view
    policy.programs, policy.active = [], {"id": "takeover-001", "cell_id": "rescue-0005", "started_decision": 5}
    assert "not ended" in policy.unavailable(packet)


def test_the_generator_and_the_profile_name_the_same_version():
    import re
    from pathlib import Path
    generator = Path(__file__).resolve().parents[2] / "oeh-eval/ops/campaigns/general-trunk/make_general_spec.py"
    [version] = re.findall(r'(?m)^VERSION = "([^"]+)"$', generator.read_text(encoding="utf-8"))
    assert version == profile.VERSION


def test_a_gripper_command_is_exact():
    ledger = {"left": 0.42, "right": 1.0}
    assert GeneralCell.grip_command({"method": "skill_eef", "params": {"arm": "right", "gripper": "keep"}}, ledger) == ledger
    assert GeneralCell.grip_command({"method": "skill_eef", "params": {"arm": "left", "gripper": "closed"}}, ledger) == {"left": 0.0, "right": 1.0}
    assert GeneralCell.grip_command({"method": "skill_eef", "params": {"arm": "left", "gripper": "open"}}, ledger) == {"left": 1.0, "right": 1.0}
    assert GeneralCell.grip_command({"method": "skill_opening", "params": {"arm": "right", "command": 0.2}}, ledger) == {"left": 0.42, "right": 0.2}
    assert GeneralCell.grip_command({"method": "hold", "params": {"steps": 2}}, ledger) == ledger
    assert GeneralCell.grip_command({"method": "skill_eef2", "params": {"targets": {
        "left": {"gripper": "keep"}, "right": {"gripper": "closed"}}}}, ledger) == {"left": 0.42, "right": 0.0}


def test_the_frozen_cells_grip_value_is_the_skill_modules():
    from oeh_policy import rescue_skills, review_rescue_cell
    assert review_rescue_cell.HOLD_MAX == rescue_skills.HOLD_MAX


def test_the_profile_loads_no_per_task_module():
    """A fresh interpreter validates the block, builds the prompt, the tool, the method, the guard and the worker's
    api, and imports the cell and the takeover: none of profile.FORBIDDEN_MODULES is loaded, and no forbidden file read."""
    code = textwrap.dedent(f"""
        import builtins, copy, io, json, sys
        opened = []
        real_open = builtins.open
        def spy(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)
        builtins.open = spy
        import pathlib
        real_read = pathlib.Path.read_text
        real_bytes = pathlib.Path.read_bytes
        pathlib.Path.read_text = lambda self, *a, **k: (opened.append(str(self)), real_read(self, *a, **k))[1]
        pathlib.Path.read_bytes = lambda self, *a, **k: (opened.append(str(self)), real_bytes(self, *a, **k))[1]
        from oeh_policy.contracts import validate_review
        from oeh_policy.general import profile, prompt, skills, takeover, task_text, observation
        from oeh_policy.general.cell import GeneralCell
        from oeh_policy.review import ReviewMethod, tool_spec
        from oeh_policy.review_guard import ReviewGuard
        from oeh_policy import review_judgement, review_rescue_cell
        from oeh_policy.code_execution import planner_cells
        review = validate_review(json.loads({json.dumps(json.dumps(VALID))}))
        cfg = {{"mode": "review", "review": review, "action_limits": {{"left_xyz_bounds": [[-1, 1]] * 3, "right_xyz_bounds": [[-1, 1]] * 3}}}}
        text = prompt.text()
        tool = review_rescue_cell.decorate_tool(review_judgement.decorate_tool(tool_spec()), cfg)
        method = ReviewMethod(cfg)
        guard = ReviewGuard(review["guard"], 32, {{arm: [[-1, 1]] * 3 for arm in ("left", "right")}}, baseline_text=True, base=profile.BASE)
        worker = skills.worker_config(cfg, True, method.limits)
        api = skills.make_api(None, worker)
        review_rescue_cell.validate_config(cfg)
        assert review_rescue_cell._cell_class(cfg) is GeneralCell
        loaded = [name for name in profile.FORBIDDEN_MODULES if name in sys.modules]
        files = [path for path in opened for name in profile.FORBIDDEN_FILES if path.endswith(name)]
        print(json.dumps({{"loaded": loaded, "files": files, "tool": json.dumps(tool), "prompt": len(text)}}))
        """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["loaded"] == [] and report["files"] == []
    assert never(report["tool"]) is None, never(report["tool"])
    assert "api.move_to" in report["tool"] and "api.locate" in report["tool"]


PROGRAM = """
def rescue(api):
    s = api.state()
    p = s['eef']['right']
    x, y, z = p['position']
    moved = api.move_to('right', {'position': [x, y, z + 0.06], 'quaternion_wxyz': p['quaternion_wxyz']})
    grip = api.set_opening('right', 0.4)
    after = api.state()
    seen = api.locate('the thing')
    return {'reached': moved['reached'], 'rows': moved['rows'] + grip['rows'], 'command': after['eef']['right']['gripper_command'],
            'start_z': s['start_eef']['right']['position'][2], 'keys': sorted(s), 'found': seen.get('position')}
"""


@KERNEL
async def test_an_episode_under_the_profile(config, observation, tmp_path):
    """The first packet carries the official description and not the short instruction; the model's own program moves
    with move_to and set_opening through the Kernel; nothing reads the simulator; the base policy's input is untouched."""
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION, "other": "SECRET"}
    asked = []

    def answer(packet, body):
        view = packet.get('takeover') or {}
        if view.get('available') and not asked:
            asked.append(packet['decision'])
            return rescue(packet, PROGRAM, steps=40)
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **GENERAL)
    cfgd['review'].pop('task')
    cfgd['native_step_limit'] = 400
    backend = ChunkBackend()
    runtime = Runtime(cfgd, backend)
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 14, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    assert not payloads(events, 'sim_truth') and asked == [0]
    [text_event] = payloads(events, 'general_task_text')
    assert text_event["origin"] == "observation" and text_event["differs_from_shim"] is False
    packets = seen_packets(teacher)
    first = packets[0]
    assert first["task_description"] == DESCRIPTION and "instruction" not in first and "task_context" not in first
    # the model is never told how many steps the environment allows; the harness's own count stays
    assert all("remaining_steps" not in packet and "max_episode_steps" not in packet and "native_step" in packet
               for packet in packets)
    assert all((packet.get("takeover") or {}).get("budget_steps", 400) == 400 for packet in packets)
    assert text_event["text"] == DESCRIPTION  # the record holds the text this episode's model was given
    assert all("task_description" not in packet and "instruction" not in packet for packet in packets[1:])
    shown = json.dumps(packets)
    assert never(shown) is None, never(shown)
    for word in ("SECRET", "Put the objects away"):
        assert word not in shown, word
    assert "OpenWAM" not in json.dumps([packet.get("review_guard") for packet in packets])
    assert "OpenWAM" not in json.dumps([packet.get("rescue_cell") for packet in packets])
    assert "OpenWAM" not in json.dumps(teacher.requests[0].get("tools"))  # the tool as this episode's model got it
    [result] = payloads(events, 'takeover_result')
    assert result['status'] == 'completed', result
    value = result['value']
    assert value['reached'] is True and value['command'] == pytest.approx(0.4, abs=1e-3) and value['found'] is None
    assert value['keys'] == ['cell_start_eef', 'eef', 'native_step', 'remaining_rows', 'scope', 'start_eef']
    [located] = payloads(events, 'general_locate')
    assert located['provider'] == 'general' and located['error']  # no service in this test: a failed measurement, no failed episode
    # the base policy was given the environment's own observation: the short instruction, no description
    assert backend.updates and all("extra_info" not in update and "joint_state" not in update for update in backend.updates)
    assert all(update["instruction"] == "Put the objects away and return the arms." for update in backend.updates)
    identity = json.loads((tmp_path / "attempt" / "identity.json").read_text()) if (tmp_path / "attempt" / "identity.json").exists() else None
    if identity is not None:
        assert identity["review"]["profile"]["name"] == "general"
    [recorded] = payloads(events, 'policy_identity')  # each run's own record names the profile's version
    assert recorded["review"]["profile"]["name"] == "general" and recorded["review"]["profile"]["version"] == profile.VERSION


@KERNEL
async def test_when_the_programs_are_used_the_model_answers_with_its_judgement(config, observation, tmp_path):
    """The first online run's two refused answers: after the episode's last program, a packet said a cell was
    available and a takeover program was not, and ``intervene: true`` had no valid answer. Both fields say the same
    on every packet; where no program may start, ``intervene: true`` goes with another mode and mode rescue is refused
    with the reason."""
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION}
    used = []

    def answer(packet, body):
        view, cell = packet.get("takeover") or {}, packet["rescue_cell"]
        if view.get("available"):
            return rescue(packet, PROGRAM, steps=40)
        if cell.get("unavailable_reason", "").startswith("every program"):
            used.append(packet["decision"])
            if len(used) == 1:  # an honest intervene true, answered with a move of the model's own
                return {**student(packet, judgement=GOOD), "mode": "eef", "steps": 1, "reason": "hold here",
                        "assessment": assessment(status="failed", intent="misaligned")}
            if len(used) == 2:  # a program that is not there
                return rescue(packet, PROGRAM, steps=40)
            return student(packet, judgement=GOOD)
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **GENERAL)
    cfgd['review'].pop('task')
    cfgd['review']['takeover_program'] = {**cfgd['review']['takeover_program'], "max_programs": 1}
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 18, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events, packets = events_of(cfgd), seen_packets(teacher)
    assert len(used) >= 4
    assert all(packet["rescue_cell"]["available"] is packet["takeover"]["available"] for packet in packets)
    after = [packet for packet in packets if packet["decision"] in used]
    assert all(packet["takeover"]["programs_left"] == 0 and packet["rescue_cell"]["available"] is False
               and "instructions" not in packet["takeover"] for packet in after)
    [refused] = payloads(events, 'teacher_invalid')
    assert "every program this episode may run has been used" in refused["error"]
    choices = {row["decision"]: row for row in payloads(events, 'takeover_choice')}
    assert choices[used[0]]["mode"] == "eef" and choices[used[0]]["available"] is False
    judged = [row["judgement"]["intervene"] for row in payloads(events, 'review_judgement')]
    assert judged.count(True) >= 3  # the program's, the eef's and the answers after it: none had to be given as false
    assert len(payloads(events, 'takeover_result')) == 1



NOTHING = 'def rescue(api):\n    return {"did": "nothing"}\n'


@KERNEL
async def test_a_program_that_moved_nothing_is_counted_on_its_own_packet(config, observation, tmp_path):
    """A program that ends without a row is asked about on the same packet. That packet was shown with a program
    available, and none may start on it now: the correction says so, an honest ``intervene: true`` goes with another
    mode, the choice is recorded as made without a program, and the cooldown runs from this decision, so the packet
    after the base policy's chunk has a program again."""
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION}
    asked = []

    def answer(packet, body):
        asked.append(packet["decision"])
        if packet["decision"] == 1 and asked.count(1) == 1:
            return rescue(packet, NOTHING, steps=40)
        if packet["decision"] == 1:  # the same packet again: the judgement stands, the mode is another
            return student(packet, judgement=GOOD)
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **GENERAL)
    cfgd['review'].pop('task')
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 14, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events, packets = events_of(cfgd), seen_packets(teacher)
    assert asked[:4] == [0, 1, 1, 2] and not payloads(events, 'teacher_invalid')
    assert all(packet["rescue_cell"]["available"] is packet["takeover"]["available"] for packet in packets)
    [result] = payloads(events, 'takeover_result')
    assert result["started_decision"] == result["ended_decision"] == 1 and result["rows"] == 0
    assert result["status"] == "completed" and result["value"] == {"did": "nothing"}
    first, again = [row for row in payloads(events, 'takeover_choice') if row["decision"] == 1]
    assert (first["mode"], first["available"]) == ("rescue", True)
    assert (again["mode"], again["available"]) == ("student", False)
    assert "No program may start on this packet now" in json.dumps(teacher.requests[2])
    assert "without a cell" not in json.dumps(teacher.requests[2])
    judged = [row["judgement"]["intervene"] for row in payloads(events, 'review_judgement')]
    assert judged.count(True) == 2  # the program's and the answer after it: neither had to be given as false
    after = next(packet for packet in packets if packet["decision"] == 2)
    assert after["takeover"]["available"] is True and after["takeover"]["programs_left"] == 5
    assert after["takeover"]["last_result"]["status"] == "completed" and after["takeover"]["last_result"]["rows"] == 0
    assert not any("just ended" in (packet["rescue_cell"].get("unavailable_reason") or "") for packet in packets)


THREE = """
def rescue(api):
    p = api.state()['eef']['right']
    x, y, z = p['position']
    for i in range(3):
        z += 0.01
        api.eef_target('right', {'position': [x, y, z], 'quaternion_wxyz': p['quaternion_wxyz']})
    return {'moves': 3}
"""


@KERNEL
async def test_after_a_program_the_hand_back_rule_may_ask_for_the_whole_proposal(config, observation, tmp_path):
    """A program's rows are not stopped by the hand-back rule and count toward it once the program has ended, as the
    prompt says: after a program of three moves made on an execution judged failed, the next packet has no program
    and asks for the base policy's whole proposal. A move of the model's own is refused there with that rule's reason;
    the whole proposal goes with ``intervene`` as judged."""
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION}
    bound = []

    def answer(packet, body):
        if packet["decision"] == 1:
            return rescue(packet, THREE, steps=40)
        if (packet.get("review_guard") or {}).get("handback_required") and (not bound or bound[0] == packet["decision"]):
            bound.append(packet["decision"])
            if len(bound) == 1:
                return {**student(packet, judgement=GOOD), "mode": "eef", "steps": 1, "reason": "hold here",
                        "assessment": assessment(status="failed", intent="misaligned")}
            return student(packet, judgement=GOOD)
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **GENERAL)
    cfgd['review'].pop('task')
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 14, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events, packets = events_of(cfgd), seen_packets(teacher)
    [result] = payloads(events, 'takeover_result')
    assert result["rows"] == 3 and result["status"] == "completed"
    assert bound == [result["ended_decision"]] * 2 and not payloads(events, 'teacher_invalid')
    shown = next(packet for packet in packets if packet["decision"] == bound[0])
    guard = shown["review_guard"]
    assert guard["handback_required"] is True and guard["handback_why"] == ["failed"] and guard["failed_run"] == 3
    assert shown["rescue_cell"]["available"] is False and shown["takeover"]["available"] is False
    [refused] = payloads(events, 'review_guard')
    assert refused["rule"] == "handback" and refused["mode"] == "eef" and "the base policy" in refused["reason"]
    judged = [row["judgement"]["intervene"] for row in payloads(events, 'review_judgement')]
    assert judged.count(True) == 3  # the program's, the refused move's and the whole proposal's
    after = next(packet for packet in packets if packet["decision"] == bound[0] + 1)
    assert after["takeover"]["available"] is True and after["review_guard"]["handback_required"] is False


@KERNEL
async def test_after_a_program_of_unknown_delivery_the_base_policy_runs_before_another(config, observation, tmp_path,
                                                                                      monkeypatch):
    """A program whose first motion's delivery is not known ends on its own packet, which closes with nothing
    executed. The next packet the model sees still carries the base chunk from before the program; that chunk does not
    count as the base policy having run after it. A move of the model's own there is followed by no program either;
    only after a base chunk has run is one available again."""
    from oeh_policy.teacher import TeacherBrain
    observation["extra_info"] = {"detailed_instruction": DESCRIPTION}
    original, proposals = TeacherBrain._propose, []

    async def lost(self, ctx, packet, decision, assessment):
        proposals.append(decision["mode"])
        if len(proposals) == 2:  # the program's first motion: whether it was delivered is not known
            raise RuntimeError("lost the proposal")
        return await original(self, ctx, packet, decision, assessment)
    monkeypatch.setattr(TeacherBrain, "_propose", lost)
    seen = []

    def answer(packet, body):
        seen.append(packet["decision"])
        if packet["decision"] == 1:
            return rescue(packet, PROGRAM, steps=40)
        if "last_result" in packet["rescue_cell"] and len([d for d in seen if d > 1]) == 1:
            return {**student(packet), "mode": "eef", "steps": 1, "reason": "hold here",
                    "assessment": assessment(status="failed", intent="misaligned")}
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **GENERAL)
    cfgd['review'].pop('task')
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 16, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events, packets = events_of(cfgd), seen_packets(teacher)
    [result] = payloads(events, 'takeover_result')
    assert result["status"] == "unknown"
    later = [packet for packet in packets if packet["decision"] > 1]
    first, second = later[0], later[1]
    assert first["rescue_cell"]["last_result"]["status"] == "unknown"
    assert first["previous_result"]["mode"] == "student" and first["previous_result"]["decision"] < 1
    assert first["rescue_cell"]["available"] is False and first["takeover"]["available"] is False
    assert second["previous_result"]["mode"] == "eef"
    assert second["rescue_cell"]["available"] is False and second["takeover"]["available"] is False
    assert second["rescue_cell"]["unavailable_reason"].startswith("a cell just ended")  # not the cooldown's reason
    third = later[2]
    assert third["previous_result"]["mode"] == "student" and third["previous_result"]["decision"] == second["decision"]
    assert third["rescue_cell"]["available"] is True and third["takeover"]["available"] is True
    assert all(packet["rescue_cell"]["available"] is packet["takeover"]["available"] for packet in packets)
