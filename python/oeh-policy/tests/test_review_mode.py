"""Review mode on the real kernel: a fake Responses API teacher, a synthetic OpenWAM, the official call order."""
import copy
import json
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from oeh_policy.contracts import encoded, validate_config
from oeh_policy.runtime import Runtime
from oeh_policy.evidence import validate_attempt

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

KEY = "sk-test-FIXTUREKEY-0123456789"


class ChunkBackend:
    """OpenWAM stand-in: four rows moving the left arm +5 mm in x each, gripper unchanged."""

    def __init__(self, rows=4):
        self.updates, self.resets, self.calls, self.rows = [], 0, 0, rows

    def reset(self):
        self.resets += 1

    def update_obs(self, obs):
        self.updates.append(copy.deepcopy(obs))

    def get_action(self):
        self.calls += 1
        state = copy.deepcopy(self.updates[-1]["state"])
        chunk = []
        for _ in range(self.rows):
            state["left_ee_pose"] = np.asarray(state["left_ee_pose"], np.float32).copy()
            state["left_ee_pose"][0] += .005
            chunk.append({k: np.asarray(v, np.float32).copy() for k, v in state.items()})
        return chunk


def assessment(status="progressing", intent="aligned", first=False):
    return {"task_progress": {"verified_completed": [], "currently_attempting": "reach", "remaining": ["place"]},
            "current_subgoal": "reach the object", "execution_status": "not_started" if first else status,
            "execution_evidence": "views", "expected_next_intent": "approach", "predicted_next_intent": "approach",
            "intent_status": intent, "intent_evidence": "trajectory"}


def empty_fields(packet):
    arm = {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}
    target = {arm_name: {"position": packet["current_eef"][arm_name]["position"],
                         "quaternion_wxyz": packet["current_eef"][arm_name]["quaternion_wxyz"],
                         "gripper_closed": False} for arm_name in ("left", "right")}
    return {"edit": {"left": copy.deepcopy(arm), "right": copy.deepcopy(arm)}, "target": target}


class FakeTeacher:
    """A Responses API endpoint answering each packet with the next scripted decision (a function of the packet)."""

    def __init__(self, script, delay=0.0, status=200, model_status=200, error_code=None, error_type="fixture"):
        self.script, self.delay, self.status = script, delay, status
        self.model_status, self.error_code, self.error_type = model_status, error_code, error_type
        self.requests, self.headers, self.gets = [], [], []
        teacher = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):  # the runtime's preflight: GET /v1/models/<model>
                teacher.gets.append(self.path)
                status = teacher.model_status
                data = json.dumps({"id": self.path.rsplit("/", 1)[-1], "object": "model"} if status == 200 else
                                  {"error": {"type": "invalid_request_error", "code": "model_not_found",
                                             "message": "The model does not exist"}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                teacher.requests.append(body)
                teacher.headers.append(dict(self.headers))
                if teacher.delay:
                    time.sleep(teacher.delay)
                if teacher.status != 200:
                    self.send_response(teacher.status)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {"type": teacher.error_type, "code": teacher.error_code,
                                                           "message": f"Incorrect API key provided: {KEY[:8]}***"}}
                                                ).encode())
                    return
                packet = teacher.latest_packet(body)
                arguments = teacher.script[min(len(teacher.requests) - 1, len(teacher.script) - 1)](packet, body)
                reply = {"id": f"resp_{len(teacher.requests)}", "status": "completed", "output": [
                    {"type": "reasoning", "id": f"rs_{len(teacher.requests)}", "encrypted_content": "opaque",
                     "summary": []},
                    {"type": "function_call", "id": f"fc_{len(teacher.requests)}", "call_id": f"call_{len(teacher.requests)}",
                     "name": "robodojo_execute", "arguments": json.dumps(arguments), "status": "completed"}],
                    "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600},
                              "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20},
                              "total_tokens": 1050}}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    @staticmethod
    def latest_packet(body):
        for item in reversed(body["input"]):
            content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") == "input_text" and part["text"].startswith('{"'):
                    data = json.loads(part["text"])
                    if "student_proposal" in data:
                        return data
        raise AssertionError("no packet in request")

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def review_config(config, tmp_path, url, **review):
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir()
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200, "task": "classify_objects",
        "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                    "base_url": url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                    "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
        **review})
    return config


async def run_decisions(runtime, observation, calls):
    """The official loop's order: update_obs, get_action, then per row before/after (+ update_obs between rows)."""
    got = []
    await runtime.update_obs(observation)
    for index in range(calls):
        rows = await runtime.get_action()
        got.append(rows)
        for row in rows:
            ticket = await runtime.before_action(row)
            observation["state"].update(copy.deepcopy(row))
            await runtime.after_action(ticket, row, observation["state"], False)
            await runtime.update_obs(observation)
    return got


def secret_free(root: Path):
    for path in root.rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path


async def test_review_decisions_go_through_admission(config, observation, tmp_path):
    def student(packet, body):
        first = packet["decision"] == 0
        return {"request_id": packet["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **empty_fields(packet), "assessment": assessment(first=first)}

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
    backend = ChunkBackend()
    runtime = Runtime(review_config(config, tmp_path, teacher.url), backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 3)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [3, 2, 2]
    # Student rows are OpenWAM's own, unchanged.
    first_left = [float(r["left_ee_pose"][0]) for r in got[0]]
    assert np.allclose(np.diff(first_left), .005, atol=1e-6)
    # The eef rows track a 3 cm target at 2 cm per row and close the gripper.
    right_z = [float(r["right_ee_pose"][2]) for r in got[2]]
    assert right_z[0] == pytest.approx(.52, abs=1e-5) and right_z[1] == pytest.approx(.53, abs=1e-5)
    assert all(float(r["right_ee_joint_state"][0]) == 0.0 for r in got[2])
    kinds = [e["kind"] for e in runtime.kernel_events]
    assert kinds.count("act/admitted") >= 3
    events = [e["kind"] for e in runtime.events]
    assert events.count("teacher_packet") == 3
    assert events.count("usage") == 3 and events.count("action_executed") == 7
    assert backend.calls == 3
    # The second request answers the first call with the next packet, and carries the model's reasoning back.
    second = teacher.requests[1]["input"]
    assert any(item.get("type") == "function_call_output" and item["call_id"] == "call_1" for item in second)
    assert any(item.get("type") == "reasoning" and item.get("encrypted_content") == "opaque" for item in second)
    first_user = teacher.requests[0]["input"][1]["content"]
    assert len([c for c in first_user if c["type"] == "input_image"]) == 3
    packet0 = FakeTeacher.latest_packet(teacher.requests[0])
    assert packet0["task_context"]["task"] == "classify_objects" and packet0["student_proposal"]["rows"] == 4
    assert "SECRET" not in json.dumps(teacher.requests)
    assert all(h.get("Authorization") == "Bearer " + KEY for h in teacher.headers)
    secret_free(Path(config["output"]))
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_review_holds_while_the_teacher_is_late(config, observation, tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    backend = ChunkBackend()
    runtime = Runtime(review_config(config, tmp_path, teacher.url), backend)
    try:
        await runtime.start()
        start_pose = copy.deepcopy(observation["state"]["left_ee_pose"])
        got = await run_decisions(runtime, observation, 3)
    finally:
        await runtime.close()
        teacher.close()
    lengths = [len(rows) for rows in got]
    assert lengths[0] == 1 and 2 in lengths  # a hold row first, then the teacher's decision
    np.testing.assert_allclose(got[0][0]["left_ee_pose"], start_pose, atol=1e-6)
    holds = [e for e in runtime.events if e["kind"] == "review_harness_action"]
    assert holds and holds[0]["payload"]["kind"] == "hold"
    assert len(teacher.requests) >= 1 and backend.calls >= 1


def test_a_hold_outside_the_workspace_is_held_at_its_edge_not_refused(config, tmp_path):
    from oeh_policy.actions import validate_action
    from oeh_policy.review import ReviewMethod
    cfg = validate_config(review_config(config, tmp_path, "http://127.0.0.1:9/v1"))
    cfg["action_limits"]["left_xyz_bounds"] = [[-1, 1], [-1, 1], [.1, .45]]
    method = ReviewMethod(cfg)
    state = {"left_ee_pose": np.array([.2, .1, .5, 1, 0, 0, 0], np.float32),  # 5 cm above the frozen ceiling
             "right_ee_pose": np.array([.2, -.1, .3, 1, 0, 0, 0], np.float32),
             "left_ee_joint_state": np.array([0.], np.float32), "right_ee_joint_state": np.array([1.], np.float32)}
    method.seed(state)
    with pytest.raises(ValueError, match="outside frozen workspace bounds"):
        validate_action({k: np.asarray(v).copy() for k, v in state.items()}, cfg["action_limits"])
    hold = {"observation_id": "o", "candidate_id": "c", "mode": "hold", "steps": 1, "reason": "harness hold"}
    (row,) = method.rows(hold, None, state)
    assert float(row["left_ee_pose"][2]) <= .45 and float(row["left_ee_pose"][2]) == pytest.approx(.45, abs=1e-6)
    np.testing.assert_array_equal(row["left_ee_pose"][:2], state["left_ee_pose"][:2])
    np.testing.assert_array_equal(row["right_ee_pose"], state["right_ee_pose"])
    assert float(row["left_ee_joint_state"][0]) == 0.  # the ledger's gripper command, unchanged
    assert method.clip["mode"] == "hold" and set(method.clip["arms"]) == {"left"}
    assert method.clip["arms"]["left"]["held"][2] == pytest.approx(.45)
    method.rows(hold, None, {**state, "left_ee_pose": np.array([.2, .1, .4, 1, 0, 0, 0], np.float32)})
    assert method.clip is None
    # A target outside the workspace is still refused: only where the rows start is moved, never where they go.
    target = {arm: {"position": [float(v) for v in state[arm + "_ee_pose"][:3]], "quaternion_wxyz": [1, 0, 0, 0],
                    "gripper_closed": False} for arm in ("left", "right")}
    with pytest.raises(ValueError, match="outside frozen workspace bounds"):
        method.rows({**hold, "mode": "eef", "steps": 1, "target": target}, None, state)
    # A teacher's recovery to an in-bounds target from outside the workspace (replication pack_objects random l1:
    # target z 0.735 refused because the tracked rows began outside): its rows track from the workspace edge.
    near = {**state, "left_ee_pose": np.array([.2, .1, .48, 1, 0, 0, 0], np.float32)}  # 3 cm above the ceiling
    target["left"]["position"], target["right"]["position"] = [.2, .1, .44], [.2, -.1, .3]
    rows = method.rows({**hold, "mode": "eef", "steps": 3, "target": target}, None, near)
    lefts = [float(r["left_ee_pose"][2]) for r in rows]
    # From the measured 0.48 the first row would be 0.46, outside; from the edge at 0.45 it is the target.
    assert lefts == pytest.approx([.44, .44, .44], abs=1e-6)
    assert method.clip["mode"] == "eef" and set(method.clip["arms"]) == {"left"}


async def test_a_late_teacher_with_the_arm_outside_the_workspace_holds_and_records_it(config, observation,
                                                                                       tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 2, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student], delay=3.5)
    cfg = review_config(config, tmp_path, teacher.url)
    cfg["action_limits"]["left_xyz_bounds"] = [[-1, 1], [-1, 1], [-1, .45]]
    observation["state"]["left_ee_pose"] = np.array([.2, .1, .5, 1, 0, 0, 0], np.float32)
    runtime = Runtime(cfg, ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 1)
    finally:
        await runtime.close()
        teacher.close()
    assert len(got[0]) == 1 and float(got[0][0]["left_ee_pose"][2]) == pytest.approx(.45, abs=1e-6)
    actions = [e["payload"] for e in runtime.events if e["kind"] == "review_harness_action"]
    assert [a["kind"] for a in actions] == ["hold", "hold_clipped"]
    assert actions[1]["arms"]["left"] == {"measured": [.2, .1, .5], "held": [.2, .1, .45]}


async def test_review_invalid_answer_is_returned_without_motion(config, observation, tmp_path):
    def bad_takeover(packet, body):
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 1, "reason": "unsure",
                **empty_fields(packet), "assessment": assessment(first=True)}

    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=True)}

    teacher = FakeTeacher([bad_takeover, student])
    backend = ChunkBackend()
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 1)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [4]
    second = json.dumps(teacher.requests[1]["input"][-1])
    assert "takeover requires" in second and "no_execution" in second
    assert [e["kind"] for e in runtime.events].count("teacher_invalid") == 1


async def test_review_falls_back_to_the_student_when_the_teacher_is_down(config, observation, tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    backend = ChunkBackend()
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 1)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [4]
    actions = [e["payload"] for e in runtime.events if e["kind"] == "review_harness_action"]
    assert actions[-1]["kind"] == "fallback"
    secret_free(Path(config["output"]))


def test_review_config_names_the_key_file_and_never_a_key(config, tmp_path):
    cfg = review_config(config, tmp_path, "http://127.0.0.1:9/v1")
    assert validate_config(cfg)["review"]["teacher"]["api_key_file"].endswith("openai.env")
    leaked = copy.deepcopy(cfg)
    leaked["review"]["teacher"]["api_key_file"] = KEY
    with pytest.raises(ValueError, match="never contain a key"):
        validate_config(leaked)
    assert KEY.encode() not in encoded(validate_config(cfg))


async def test_a_refused_key_stops_the_attempt_instead_of_falling_back(config, observation, tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=401, error_code="invalid_api_key")
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), ChunkBackend())
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        with pytest.raises(RuntimeError, match="review teacher refused"):
            await runtime.get_action()
    finally:
        await runtime.close()
        teacher.close()
    kinds = [e["kind"] for e in runtime.events]
    assert "teacher_fatal" in kinds and "review_harness_action" not in kinds and "action_executed" not in kinds
    errors = [e["payload"] for e in runtime.events if e["kind"] == "teacher_call_error"]
    assert errors and errors[0]["status"] == 401 and "message" not in errors[0]  # no echoed key fragment
    assert "sk-test" not in (Path(config["output"]) / "events.jsonl").read_text()
    secret_free(Path(config["output"]))


async def test_the_preflight_refuses_a_model_the_key_cannot_read(config, tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], model_status=404)
    runtime = Runtime(review_config(config, tmp_path, teacher.url), ChunkBackend())
    try:
        with pytest.raises(RuntimeError, match="teacher preflight failed"):
            await runtime.start()
    finally:
        await runtime.close()
        teacher.close()
    assert teacher.gets == ["/v1/models/synthetic-teacher"] and not teacher.requests


async def test_the_fallback_stays_within_the_student_cap(config, observation, tmp_path):
    teacher = FakeTeacher([lambda packet, body: {}], status=500)
    cfg = review_config(config, tmp_path, teacher.url, call_seconds=8, limits={"student_max_steps": 2})
    runtime = Runtime(cfg, ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [2, 2]  # a 4-row candidate, two admitted fallback rows each call


async def test_nothing_is_recorded_after_the_seal(config, observation, tmp_path):
    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 1, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}
    teacher = FakeTeacher([student])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 1)
    finally:
        await runtime.close()
        teacher.close()
    events = Path(config["output"], "events.jsonl").read_bytes()
    runtime.emit("teacher_call_error", {"late": True})  # a worker finishing after the seal
    assert Path(config["output"], "events.jsonl").read_bytes() == events
    assert validate_attempt(Path(config["output"]))["integrity_ok"]
    summary = [e["payload"] for e in runtime.events if e["kind"] == "teacher_summary"]
    assert summary and summary[0]["calls"] == 1 and summary[0]["counters"]["student_steps"] == 1


def test_rounded_targets_are_clipped_onto_the_limit_not_refused(config, tmp_path):
    from oeh_policy.review import ReviewMethod, eef_view, validate_teacher_response
    cfg = validate_config(review_config(config, tmp_path, "http://127.0.0.1:9/v1"))
    method = ReviewMethod(cfg)
    state = {"left_ee_pose": np.array([.2, .1, .49996, 1, 0, 0, 0], np.float32),
             "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32),
             "left_ee_joint_state": np.array([1.], np.float32), "right_ee_joint_state": np.array([1.], np.float32)}
    method.seed(state)
    packet = {"request_id": "r", "decision": 3, "student_proposal": {"rows": 4},
              "current_eef": eef_view(state, method.gripper_commands)}
    target = empty_fields(packet)["target"]
    target["left"]["position"] = [.2, .1, packet["current_eef"]["left"]["position"][2] + .05]  # 5 cm on the rounded z
    decision = validate_teacher_response({"request_id": "r", "mode": "eef", "steps": 3, "reason": "raise",
                                          "edit": empty_fields(packet)["edit"], "target": target,
                                          "assessment": assessment("failed")}, packet, method.limits)
    rows = method.rows({"observation_id": "o", "candidate_id": "c", "mode": "eef", "steps": 3, "reason": "raise",
                        "target": decision["target"]}, None, state)
    lift = [float(r["left_ee_pose"][2]) - float(np.float32(.49996)) for r in rows]
    assert lift == pytest.approx([.02, .04, .05], abs=2e-6)  # tracked at 2 cm per row, ending exactly at the limit
    # Existing Context normalization clamps to the actual admissible prefix and records the request.
    clipped = validate_teacher_response({"request_id": "r", "mode": "edit", "steps": 3, "reason": "nudge",
                                        **empty_fields(packet), "assessment": assessment("failed")},
                                       {**packet, "student_proposal": {"rows": 2}}, method.limits)
    assert clipped["steps"] == 2 and clipped["requested_steps"] == 3


async def test_an_exhausted_budget_stops_the_attempt(config, observation, tmp_path, monkeypatch):
    """429 insufficient_quota / project_spend_limit_exceeded is a spent budget, not a rate limit (2026-09-28)."""
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "attempt-evidence" / "events.jsonl"))
    teacher = FakeTeacher([lambda packet, body: {}], status=429, error_code="project_spend_limit_exceeded",
                          error_type="insufficient_quota")
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), ChunkBackend())
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        with pytest.raises(RuntimeError, match="review teacher refused"):
            await runtime.get_action()
    finally:
        await runtime.close()
        teacher.close()
    assert len(teacher.requests) == 1  # no retries against a spent budget
    kinds = [e["kind"] for e in runtime.events]
    assert "teacher_fatal" in kinds and "review_harness_action" not in kinds
    report = json.loads((tmp_path / "attempt-evidence" / "policy-fatal.json").read_text())
    assert report["provider_error"] == {"status": 429, "type": "insufficient_quota",
                                        "code": "project_spend_limit_exceeded"}
    from oeh_eval.runtime_config import provider_refusal
    assert provider_refusal(report)  # the evaluator counts it as infrastructure, by its own list


async def test_a_refused_preflight_reports_the_provider_answer_first(config, tmp_path, monkeypatch):
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "attempt-evidence" / "events.jsonl"))
    teacher = FakeTeacher([lambda packet, body: {}], model_status=404)
    runtime = Runtime(review_config(config, tmp_path, teacher.url), ChunkBackend())
    try:
        with pytest.raises(RuntimeError, match="teacher preflight failed"):
            await runtime.start()
    finally:
        await runtime.close()
        teacher.close()
    report = json.loads((tmp_path / "attempt-evidence" / "policy-fatal.json").read_text())
    assert report["provider_error"]["status"] == 404 and report["provider_error"]["code"] == "model_not_found"


async def test_an_unreachable_teacher_at_preflight_is_infrastructure(config, tmp_path, monkeypatch):
    """No episode step ran: the attempt is the operator's infrastructure, not a failure of the review arm."""
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "attempt-evidence" / "events.jsonl"))
    teacher = FakeTeacher([lambda packet, body: {}])
    url = teacher.url
    teacher.close()  # nothing listens there any more: the preflight's model lookup cannot connect
    runtime = Runtime(review_config(config, tmp_path, url), ChunkBackend())
    try:
        with pytest.raises(RuntimeError, match="teacher preflight failed"):
            await runtime.start()
    finally:
        await runtime.close()
    report = json.loads((tmp_path / "attempt-evidence" / "policy-fatal.json").read_text())
    assert report["provider_error"] == {"status": None, "type": "teacher_unavailable",
                                        "code": "unreachable_before_episode"}
    from oeh_eval.runtime_config import provider_refusal
    assert provider_refusal(report) == "unreachable at the policy's preflight, before the episode (teacher_unavailable)"


def test_what_stops_an_attempt_is_what_the_evaluator_excuses():
    from oeh_eval import runtime_config
    from oeh_policy import teacher
    assert teacher.FATAL_STATUS <= runtime_config.PROVIDER_REFUSAL_STATUS
    assert teacher.FATAL_TYPES <= runtime_config.PROVIDER_REFUSAL_TYPES
    assert teacher.FATAL_CODES <= runtime_config.PROVIDER_REFUSAL_CODES
    assert teacher.PREFLIGHT_UNREACHABLE == runtime_config.PREFLIGHT_UNREACHABLE


def test_a_per_token_teacher_names_its_prices():
    """The review queue's API caps add up the usage rows' list-price estimates: without prices a cap reads $0."""
    from oeh_policy.contracts import validate_review
    teacher = {"model": "m", "reasoning_effort": "high", "api_key_file": "/root/key.env"}
    with pytest.raises(ValueError, match="prices_usd_per_million is required for openai_responses"):
        validate_review({"teacher": teacher})
    prices = {"input": 10, "cached_input": 1, "output": 50}
    assert validate_review({"teacher": {**teacher, "prices_usd_per_million": prices}})["teacher"][
        "prices_usd_per_million"] == prices
    codex = {"api": "codex_app_server", "model": "m", "reasoning_effort": "high",
             "codex_accounts_file": "/workspace/accounts.txt"}
    assert validate_review({"teacher": codex})["teacher"]["prices_usd_per_million"] is None  # subscription quota


class StallingBackend(ChunkBackend):
    """OpenWAM stand-in that moves for its first `moving` chunks, then proposes rows that stay where the arm is."""

    def __init__(self, moving, rows=4):
        super().__init__(rows)
        self.moving = moving

    def get_action(self):
        chunk = super().get_action()
        if self.calls > self.moving:
            still = copy.deepcopy(self.updates[-1]["state"])
            chunk = [{k: np.asarray(v, np.float32).copy() for k, v in still.items()} for _ in chunk]
        return chunk


ON_STALL = {"stall_window_s": 0.2, "stall_min_travel_m": 0.01, "stall_gripper_reversals": 3,
            "gripper_reversal_delta": 0.25, "handback_cooldown_s": 0.4, "max_teacher_decisions": 6,
            "look_after_gripper": True}


async def test_on_stall_the_teacher_is_called_only_when_openwam_stalls_and_hands_back(config, observation, tmp_path):
    """OEH hybrid v4: OpenWAM's chunks run unreviewed while it moves; once it stands still for the stall window the
    teacher gets a packet saying why, and accepting a full aligned chunk hands control back."""
    def accept_all(packet, body):
        assert packet["takeover"]["reason"] == "stall_no_motion" and packet["native_step"] > 0
        return {"request_id": packet["request_id"], "mode": "student", "steps": packet["student_proposal"]["rows"],
                "reason": "the arm is where it should be; OpenWAM can go on", **empty_fields(packet),
                "assessment": assessment("progressing")}

    teacher = FakeTeacher([accept_all])
    backend = StallingBackend(moving=2)
    cfg = review_config(config, tmp_path, teacher.url, call_seconds=8, schedule="on_stall", on_stall=dict(ON_STALL))
    runtime = Runtime(cfg, backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 5)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [4] * 5
    # Two moving chunks and one still chunk ran without the teacher; the still window (5 steps) then called it once.
    assert len(teacher.requests) == 1 and backend.calls == 5
    events = runtime.events
    takeovers = [e["payload"] for e in events if e["kind"] == "teacher_takeover"]
    assert [t["reason"] for t in takeovers] == ["stall_no_motion"] and takeovers[0]["native_step"] == 12
    handbacks = [e["payload"] for e in events if e["kind"] == "teacher_handback"]
    assert [h["why"] for h in handbacks] == ["teacher_accepted_full_chunk"]
    auto = [e["payload"] for e in events if e["kind"] == "review_harness_action" and e["payload"]["kind"] == "auto"]
    assert len(auto) == 4  # chunks 1-3 before the stall, chunk 5 after the hand-back (inside the cooldown)
    packet = FakeTeacher.latest_packet(teacher.requests[0])
    assert packet["decision"] == 0 and packet["task_context"]["task"] == "classify_objects"
    assert packet["takeover"]["openwam_alone_since_last_packet"] == {"chunks": 3, "steps": 12}
    assert packet["takeover"]["teacher_decisions_left"] == 5
    assert packet["previous_result"]["source"] == "auto"
    assert "OEH hybrid v4" in teacher.requests[0]["input"][0]["content"]
    summary = [e["payload"] for e in events if e["kind"] == "teacher_summary"][-1]
    assert summary["counters"]["auto_steps"] == 16 and summary["counters"]["student_steps"] == 4
    assert summary["takeover"]["teacher_decisions"] == 1
    identity = json.loads((Path(config["output"]) / "identity.json").read_text())
    assert identity["review"]["schedule"] == "on_stall"
    assert "on_stall.md" in identity["review"]["teacher_prompt"]["files"]
    secret_free(Path(config["output"]))
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_every_chunk_review_has_no_takeover_state(config, observation, tmp_path):
    """The 9c5bbac review mode is unchanged: no takeover block in its packets, no auto counter, no schedule."""
    def student(packet, body):
        assert "takeover" not in packet and "auto_steps" not in packet["counters"]
        return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "go",
                **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher = FakeTeacher([student])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    assert runtime.takeover is None and len(teacher.requests) == 2
    assert "OEH hybrid v4" not in teacher.requests[0]["input"][0]["content"]
    identity = json.loads((Path(config["output"]) / "identity.json").read_text())
    assert "schedule" not in identity["review"] and "on_stall.md" not in identity["review"]["teacher_prompt"]["files"]


async def test_public_finish_budget_and_subgoal_reach_teacher_and_student(config, observation, tmp_path):
    def student(packet, body):
        return {'request_id': packet['request_id'], 'mode': 'student', 'steps': 2,
                'reason': 'observe the approach', **empty_fields(packet),
                'assessment': assessment(first=packet['decision'] == 0)}
    teacher, backend = FakeTeacher([student, student]), ChunkBackend()
    runtime = Runtime(review_config(config, tmp_path, teacher.url, student_subgoal=True,
        finish_reserve={'tracking_margin_steps': 3, 'verification_steps': 2}), backend)
    original = observation['instruction']
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    first, second = [FakeTeacher.latest_packet(body) for body in teacher.requests]
    assert first['finish_budget']['opening_command_steps'] == 1
    assert first['finish_budget']['finish_reserve_steps'] == 6
    assert first['finish_budget']['budget_slack'] == config['native_step_limit'] - 6
    assert first['student_instruction']['current_subgoal'] is None
    assert second['student_instruction']['source_decision'] == 0
    assert any(item['instruction'] == original + '\ncurrent subgoal: reach the object' for item in backend.updates)
    assert first['instruction'] == second['instruction'] == observation['instruction'] == original
    records = [e['payload'] for e in runtime.events if e['kind'] == 'finish_budget_decision']
    assert len(records) == 2 and all(e['mode'] == 'student' and not e['selected_home'] for e in records)
    assert all(e['non_home_rows_exceed_slack'] is False for e in records)
    assert runtime.cfg['native_step_limit'] == config['native_step_limit']
