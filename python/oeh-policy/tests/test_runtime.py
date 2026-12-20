import copy
import json
import os
from pathlib import Path
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from oeh_policy.contracts import encoded, project_observation
from oeh_policy.runtime import Runtime
from oeh_policy.evidence import validate_attempt

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


async def execute(runtime, rows, observation, terminal=False):
    for index, row in enumerate(rows):
        ticket = await runtime.before_action(row)
        observation["state"].update(copy.deepcopy(row))
        await runtime.after_action(ticket, row, observation["state"], terminal and index == len(rows) - 1)
        if not terminal:
            await runtime.update_obs(observation)


async def test_real_kernel_fast_path_preserves_actions_and_records_admission(config, observation, backend):
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        expected = copy.deepcopy(project_observation(observation)["state"])
        expected["left_ee_pose"][0] += .005
        for row in rows:
            for key in expected:
                np.testing.assert_array_equal(row[key], expected[key])
        assert b"SECRET" not in encoded(backend.updates)
        await execute(runtime, rows, observation, terminal=True)
        assert runtime.gate.step == 2
    finally:
        await runtime.close()
    kinds = [e["kind"] for e in runtime.kernel_events]
    for kind in ("act/proposed", "act/admitted", "act/started", "act/result"):
        assert kind in kinds
    assert "brain/request" not in kinds
    assert backend.calls == 1
    assert Path(config["output"], "seal.json").is_file()
    assert validate_attempt(Path(config["output"]))["integrity_ok"]
    # A syntactically valid edit to a sealed record must still be detected.
    Path(config["output"], "identity.json").write_text("{}")
    assert not validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_real_native_brain_selects_vla_then_analytic_carry_without_judge_input(config, observation, backend):
    requests = []
    decisions = [("vla", "grasp", {"subgoal": "Grasp the object"}),
                 ("wait", "verify_grasp", {}),
                 ("move_relative", "carry", {"arm": "left", "delta_xyz": [0, 0, .01]}),
                 ("gripper", "place", {"arm": "left", "opening": 1}),
                 ("wait", "verify_place", {}),
                 ("move_relative", "retreat", {"arm": "left", "delta_xyz": [0, 0, .01]})]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            mode, phase, extra = decisions[len(requests)]
            requests.append(request)
            text = request["input"][0]["content"][0]["text"]
            observation_id = re.search(r'"observation_id":"([a-f0-9]+)"', text)[1]
            params = {"observation_id": observation_id, "mode": mode, "phase": phase,
                      "target": "fixture object", "execute_steps": 1, **extra}
            events = [{"type": "response.output_item.done", "item": {"type": "function_call",
                "call_id": "fixture", "name": "robot_oeh_manipulate", "arguments": json.dumps(params)}},
                {"type": "response.completed", "response": {"usage": {"input_tokens": 77,
                 "output_tokens": 11, "input_tokens_details": {"cached_tokens": 22}}}}]
            body = "".join("data: " + json.dumps(e) + "\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    providers = Path(config["output"]).parent / "providers.json"
    providers.write_text(json.dumps({"providers": {"fixture": {"api_mode": "responses",
                          "base_url": f"http://127.0.0.1:{server.server_port}", "env": "OEH_POLICY_TEST_KEY"}}}))
    config.update(mode="slow", brain={"provider": "fixture", "model": "synthetic-brain",
                                     "providers": str(providers), "max_calls": 6})
    os.environ["OEH_POLICY_TEST_KEY"] = "synthetic-fixture"
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        for index in range(6):
            await runtime.update_obs(observation)
            # Poison a real kernel state register, in addition to the nested
            # evaluator fields already present in the raw observation fixture.
            await runtime.client.call("event/emit", {"kind": "obs/arx_x5_ledger", "payload": {
                "episode_id": "poison", "seq": index, "registration": 2,
                "native_success": True, "native_step_limit": 987654321}})
            rows = await runtime.get_action()
            await execute(runtime, rows, observation, terminal=index == 5)
    finally:
        await runtime.close()
        server.shutdown()
        server.server_close()
        os.environ.pop("OEH_POLICY_TEST_KEY", None)
    assert len(requests) == 6
    assert backend.calls == 1  # remaining actions came from admitted primitives
    for request in requests:
        text = json.dumps(request)
        assert "SECRET" not in text and "987654321" not in text and "native_success" not in text
        assert [t["name"] for t in request["tools"]] == ["robot_oeh_manipulate"]
        assert len([p for p in request["input"][0]["content"] if p["type"] == "input_image"]) == 3
    assert backend.updates[1]["instruction"] == "Grasp the object"
    assert len([e for e in runtime.events if e["kind"] == "usage"]) == 6
    assert len([e for e in runtime.events if e["kind"] == "action_executed"]) == 6
    proposed = [e for e in runtime.kernel_events if e["kind"] == "act/proposed"]
    assert len(proposed) == 6 and all(not e.get("source", "").startswith("rpc:") for e in proposed)
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_kernel_loss_between_steps_revokes_the_remaining_prefix(config, observation, backend):
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        await execute(runtime, rows[:1], observation)
        runtime.kernel.kill()
        await runtime.kernel.wait()
        with pytest.raises(RuntimeError, match="authority"):
            await runtime.before_action(rows[1])
        assert runtime.gate.step == 1
    finally:
        await runtime.close("kernel_lost")
    assert len([e for e in runtime.events if e["kind"] == "action_executed"]) == 1


async def test_ambiguous_submission_is_retained_without_a_receipt(config, observation, backend):
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        await runtime.before_action(rows[0])
        # The native transport disconnects after authorization. Do not retry.
    finally:
        await runtime.close("native_transport_lost")
    report = validate_attempt(Path(config["output"]))
    assert not report["integrity_ok"] and len(report["unacknowledged"]) == 1
    assert report["executed_steps"] == 0


FAKE_CODEX = r'''#!/usr/bin/env python3
import json, os, re, sys
if sys.argv[1:] == ["--version"]:
    sys.exit(print("codex-cli 0.155.1"))
prompt = sys.stdin.read()
log = os.path.join(os.environ["CODEX_HOME"], "calls.jsonl")
with open(log, "a") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt}) + "\n")
observation_id = re.search(r'"observation_id":"([a-f0-9]+)"', prompt)[1]
answer = {"tool": "robot_oeh_manipulate", "arguments": {"observation_id": observation_id, "mode": "wait",
          "phase": "grasp", "target": "fixture object", "execute_steps": 1}}
for event in ({"type": "thread.started", "thread_id": "fixture-thread"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": json.dumps(answer)}},
              {"type": "turn.completed", "usage": {"input_tokens": 900, "cached_input_tokens": 300,
               "output_tokens": 40, "reasoning_output_tokens": 25}}):
    print(json.dumps(event))
'''


def hybrid(config, tmp_path, monkeypatch, max_calls=4):
    program = tmp_path / "codex"
    program.write_text(FAKE_CODEX)
    program.chmod(0o755)
    home = tmp_path / "codex_home"
    home.mkdir()
    providers = tmp_path / "providers.json"
    providers.write_text(json.dumps({"providers": {"codex": {"api_mode": "codex_exec", "env": "OEH_CODEX_HOME",
                                                          "program": str(program), "reasoning_effort": "high"}}}))
    monkeypatch.setenv("OEH_CODEX_HOME", str(home))
    config.update(mode="hybrid", brain={"provider": "codex", "model": "gpt-6-sol", "providers": str(providers),
                                       "max_calls": max_calls},
                  escalation={"control_hz": 1, "review_period_s": 3, "cooldown_s": 1, "stall_window_s": 3,
                              "stall_min_travel_m": 1e-6, "stall_gripper_reversals": 3})
    return home


async def run_decisions(runtime, observation, count):
    await runtime.start()
    for index in range(count):
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        await execute(runtime, rows, observation, terminal=index == count - 1)


async def test_hybrid_runs_fast_and_escalates_to_codex_on_schedule(config, observation, backend, tmp_path, monkeypatch):
    home = hybrid(config, tmp_path, monkeypatch)
    runtime = Runtime(config, backend)
    try:
        await run_decisions(runtime, observation, 5)
    finally:
        await runtime.close()
    escalations = [e["payload"] for e in runtime.events if e["kind"] == "escalation"]
    assert [e["reason"] for e in escalations] == ["periodic_review", "periodic_review"]
    calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == len(escalations) == runtime.slow_calls
    assert backend.calls == 3  # the other two decisions were Codex primitives
    for call in calls:
        assert "SECRET" not in call["prompt"] and '"escalation"' in call["prompt"]
        assert "gpt-6-sol" in call["argv"] and 'model_reasoning_effort="high"' in call["argv"]
        assert call["argv"].count("--image") == 3
    usage = [e["payload"] for e in runtime.events if e["kind"] == "usage"]
    assert [u["input_tokens"] for u in usage] == [900, 900] and usage[0]["source"] == "provider_reported"
    assert runtime.method.phase == "grasp"
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


class RejectingBackend:
    """The second fast chunk leaves the workspace; OEH must refuse it and escalate."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_action(self):
        rows = self.inner.get_action()
        if self.inner.calls == 2:
            rows[0]["left_ee_pose"][0] = 5.0
        return rows


async def test_hybrid_refused_fast_chunk_escalates_instead_of_ending(config, observation, backend, tmp_path,
                                                                     monkeypatch):
    hybrid(config, tmp_path, monkeypatch)
    runtime = Runtime(config, RejectingBackend(backend))
    try:
        await run_decisions(runtime, observation, 3)
    finally:
        await runtime.close()
    kinds = [e["kind"] for e in runtime.events]
    assert "fast_chunk_rejected" in kinds
    reasons = [e["payload"]["reason"] for e in runtime.events if e["kind"] == "escalation"]
    assert reasons[0] == "gate_rejection"
    assert not any(e["payload"]["reason"] == "decision_failed" for e in runtime.events
                   if e["kind"] == "execution_stopped")
    executed = [e["payload"]["action"] for e in runtime.events if e["kind"] == "action_executed"]
    assert all(row["left_ee_pose"][0] < 1 for row in executed)
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_hybrid_budget_exhaustion_denies_review_but_keeps_fast(config, observation, backend, tmp_path,
                                                                     monkeypatch):
    hybrid(config, tmp_path, monkeypatch, max_calls=1)
    runtime = Runtime(config, backend)
    try:
        await run_decisions(runtime, observation, 5)
    finally:
        await runtime.close()
    assert runtime.slow_calls == 1
    denied = [e["payload"] for e in runtime.events if e["kind"] == "escalation_denied"]
    assert denied and denied[0]["cause"] == "model_call_budget"
    assert validate_attempt(Path(config["output"]))["integrity_ok"]
