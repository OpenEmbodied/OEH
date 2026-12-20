"""Hybrid slow decisions that fail fall back to the fast path on the same observation (reviewer M1, M2, M3,
M5, M7, m3, m6), through the real kernel and the real Codex wire with a scripted fake `codex`."""
import asyncio
import copy
import json
import os
from pathlib import Path

import pytest

from oeh_policy.evidence import validate_attempt
from oeh_policy.runtime import Runtime

from test_runtime import execute, hybrid

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

# One behaviour per call from $CODEX_HOME/plan.json (the last one repeats): events before the answer, the
# answer (OBSERVATION_ID is replaced), whether the turn completes, events after, exit code, sleep.
PLAN_CODEX = r'''#!/usr/bin/env python3
import json, os, re, sys, time
if sys.argv[1:] == ["--version"]:
    sys.exit(print("codex-cli 0.155.1"))
prompt = sys.stdin.read()
home = os.environ["CODEX_HOME"]
log = os.path.join(home, "calls.jsonl")
calls = open(log).read().count("\n") if os.path.exists(log) else 0
with open(log, "a") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt}) + "\n")
plan = json.load(open(os.path.join(home, "plan.json")))
step = plan[min(calls, len(plan) - 1)]
observation_id = re.search(r'"observation_id":"([a-f0-9]+)"', prompt)[1]
time.sleep(step.get("sleep", 0))
for event in [{"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"}] + step.get("before", []):
    print(json.dumps(event))
if "answer" in step:
    answer = step["answer"] if isinstance(step["answer"], str) else json.dumps(step["answer"])
    print(json.dumps({"type": "item.completed", "item": {"id": "m", "type": "agent_message",
                      "text": answer.replace("OBSERVATION_ID", observation_id)}}))
if step.get("complete", True):
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 900, "cached_input_tokens": 300,
                      "output_tokens": step.get("output_tokens", 40), "reasoning_output_tokens": 25}}))
for event in step.get("after", []):
    print(json.dumps(event))
sys.stdout.flush()
sys.exit(step.get("exit", 0))
'''


def intent(mode="wait", phase="grasp", execute_steps=1, **extra):
    return {"tool": "robot_oeh_manipulate", "arguments": {"observation_id": "OBSERVATION_ID", "mode": mode,
            "phase": phase, "target": "fixture object", "execute_steps": execute_steps, **extra}}


def scripted(config, tmp_path, monkeypatch, steps, max_calls=4):
    """Hybrid config (review every 3 simulated s at 1 Hz) whose Codex answers follow `steps`."""
    home = hybrid(config, tmp_path, monkeypatch, max_calls=max_calls)
    (tmp_path / "codex").write_text(PLAN_CODEX)
    (home / "plan.json").write_text(json.dumps(steps))
    return home


def kinds(runtime, kind):
    return [e["payload"] for e in runtime.events if e["kind"] == kind]


def stops(runtime):
    return [p["reason"] for p in kinds(runtime, "execution_stopped")]


async def decisions(runtime, observation, count=3):
    """Run `count` native decisions; the first escalation (periodic review) is the third, at native step 4."""
    await runtime.start()
    for index in range(count):
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        await execute(runtime, rows, observation, terminal=index == count - 1)


async def test_no_intervention_answer_continues_fast_on_the_same_observation(config, observation, backend,
                                                                              tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": {"tool": None}}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    assert [e["reason"] for e in kinds(runtime, "escalation")] == ["periodic_review"]
    assert kinds(runtime, "slow_decision_no_action")[0]["native_step"] == 4
    assert not kinds(runtime, "slow_decision_failed")
    assert kinds(runtime, "return_to_fast") == [{"native_step": 4, "after": "no_action"}]
    slow, fast = [d for d in kinds(runtime, "decision_observation") if d["native_step"] == 4]
    assert (slow["brain"], fast["brain"]) == ("slow", "fast") and slow["sha256"] == fast["sha256"]
    assert backend.calls == 3 and runtime.slow_calls == 1  # the failed call still counts against max_calls
    assert stops(runtime) == ["episode_closed"]
    usage = kinds(runtime, "usage")
    assert usage[0]["reasoning_output_tokens"] == 25 and usage[0]["call_complete"] is True
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_escalation_may_set_any_phase_and_logs_the_transition(config, observation, backend, tmp_path,
                                                                     monkeypatch):
    scripted(config, tmp_path, monkeypatch,
             [{"answer": intent("move_relative", "carry", arm="left", delta_xyz=[0, 0, 0.01])}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation, 4)
    finally:
        await runtime.close()
    assert not kinds(runtime, "slow_decision_failed")  # grasp -> carry skips verify_grasp in the slow graph
    assert kinds(runtime, "phase_transition") == [{"from": "grasp", "to": "carry", "native_step": 5}]
    assert runtime.method.phase == "carry"
    assert kinds(runtime, "return_to_fast") == [{"native_step": 5, "after": "executed"}]
    assert [i["brain"] for i in kinds(runtime, "policy_intent")] == ["fast", "fast", "slow", "fast"]


@pytest.mark.parametrize("step, expected", [
    ({"complete": False, "exit": 1, "after": [{"type": "turn.failed", "error": {"message": "usage limit reached"}}]},
     "usage limit reached"),
    ({"answer": "I would grasp the cup first."}, "neither a declared tool call"),
    ({"before": [{"type": "item.started", "item": {"id": "c", "type": "command_execution", "command": "ls",
                  "aggregated_output": "", "exit_code": None, "status": "in_progress"}}],
      "answer": intent()}, "command_execution"),
])
async def test_a_failed_codex_call_falls_back_to_fast(config, observation, backend, tmp_path, monkeypatch,
                                                      step, expected):
    scripted(config, tmp_path, monkeypatch, [step])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    failed = kinds(runtime, "slow_decision_failed")
    assert len(failed) == 1 and expected in failed[0]["reason"] and failed[0]["native_step"] == 4
    assert expected in kinds(runtime, "model_failure")[0]["reason"]
    assert kinds(runtime, "return_to_fast") == [{"native_step": 4, "after": "failed"}]
    assert stops(runtime) == ["episode_closed"] and backend.calls == 3
    if "turn.failed" not in json.dumps(step):
        # The call failed after turn.completed: its usage is still recorded, marked incomplete.
        assert [u["call_complete"] for u in kinds(runtime, "usage")] == [False]
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_a_codex_warning_item_is_recorded_and_the_decision_kept(config, observation, backend, tmp_path,
                                                                      monkeypatch):
    warning = "Model metadata for `gpt-6-sol` not found. Defaulting to fallback metadata; this can degrade performance."
    scripted(config, tmp_path, monkeypatch, [{"before": [{"type": "item.completed", "item": {
        "id": "w", "type": "error", "message": warning}}], "answer": intent()}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    warnings = kinds(runtime, "codex_warning")
    assert len(warnings) == 1 and warnings[0]["message"] == warning and warnings[0]["model_id"] == "gpt-6-sol"
    assert warnings[0]["request_id"] == kinds(runtime, "usage")[0]["request_id"]
    assert not kinds(runtime, "slow_decision_failed") and not kinds(runtime, "model_failure")
    assert [i["brain"] for i in kinds(runtime, "policy_intent")].count("slow") == 1


async def test_a_reconnect_notice_does_not_fail_the_decision(config, observation, backend, tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"before": [{"type": "error", "message": "Reconnecting... 1/5"}],
                                              "answer": intent()}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    assert not kinds(runtime, "slow_decision_failed") and not kinds(runtime, "model_failure")
    assert [i["brain"] for i in kinds(runtime, "policy_intent")].count("slow") == 1


async def test_a_schema_refusal_is_a_slow_intent_refusal_not_a_safety_event(config, observation, backend,
                                                                            tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": intent(bogus=1)}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    refused = kinds(runtime, "slow_intent_refused")
    assert len(refused) == 1 and refused[0]["source"] == "kernel_admission"
    assert not kinds(runtime, "safety_event")
    assert "intent refused by kernel admission" in kinds(runtime, "slow_decision_failed")[0]["reason"]
    assert stops(runtime) == ["episode_closed"]


async def test_a_method_refusal_falls_back(config, observation, backend, tmp_path, monkeypatch):
    # The left gripper is commanded closed (0.1): `home` is refused before anything is offered.
    scripted(config, tmp_path, monkeypatch, [{"answer": intent("home", "home")}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    refused = kinds(runtime, "slow_intent_refused")
    assert len(refused) == 1 and refused[0]["source"] == "oeh_method" and "open grippers" in refused[0]["reason"]
    assert "intent refused" in kinds(runtime, "slow_decision_failed")[0]["reason"]
    assert runtime.method.phase == "grasp" and stops(runtime) == ["episode_closed"]


@pytest.mark.slow  # waits out the 3 s decision deadline on a Codex that sleeps 6 s
async def test_a_codex_timeout_falls_back(config, observation, backend, tmp_path, monkeypatch):
    config["decision_seconds"] = 3
    scripted(config, tmp_path, monkeypatch, [{"sleep": 6, "answer": intent()}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    assert len(kinds(runtime, "slow_decision_failed")) == 1
    assert stops(runtime) == ["episode_closed"] and backend.calls == 3


async def test_output_over_max_tokens_is_recorded_not_enforced(config, observation, backend, tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": intent(), "output_tokens": 5000}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    exceeded = kinds(runtime, "budget_exceeded")
    assert len(exceeded) == 1 and exceeded[0] == {**exceeded[0], "kind": "max_tokens", "output_tokens": 5000,
                                                  "reasoning_tokens": 25, "limit": 2048, "enforced": False}
    assert not kinds(runtime, "slow_decision_failed")  # a measured budget: the decision still executes


class ScheduledBackend:
    """The conftest backend, with chosen calls leaving the workspace (the gate refuses those chunks)."""

    def __init__(self, inner, refuse):
        self.inner, self.refuse = inner, set(refuse)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_action(self):
        rows = self.inner.get_action()
        if self.inner.calls in self.refuse:
            rows[0]["left_ee_pose"][0] = 5.0
        return rows


async def test_a_refused_fast_chunk_after_a_failed_escalation_ends_the_episode(config, observation, backend,
                                                                                tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": {"tool": None}}])
    runtime = Runtime(config, ScheduledBackend(backend, refuse={3}))
    try:
        with pytest.raises(RuntimeError, match="after a failed escalation"):
            await decisions(runtime, observation)
    finally:
        await runtime.close()
    assert stops(runtime)[0] == "fast_rejected_after_failed_escalation"
    assert runtime.slow_calls == 1  # one escalation per native decision


async def test_a_failed_slow_vla_subgoal_is_not_left_in_the_backend(config, observation, backend, tmp_path,
                                                                    monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": intent("vla", subgoal="Lift the red cup")}])
    runtime = Runtime(config, ScheduledBackend(backend, refuse={3}))
    try:
        await decisions(runtime, observation)
    finally:
        await runtime.close()
    assert "native action outside" in kinds(runtime, "slow_decision_failed")[0]["reason"]
    # Call 3 used the subgoal; the fast decision that followed (call 4) saw the task instruction again.
    instructions = [update["instruction"] for update in backend.updates]
    assert "Lift the red cup" in instructions
    assert instructions[instructions.index("Lift the red cup") + 1] == observation["instruction"]
    assert stops(runtime) == ["episode_closed"] and backend.calls == 4


class StillBackend:
    """The conftest backend without motion: every window is a no-motion stall."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_action(self):
        self.inner.calls += 1
        state = copy.deepcopy(self.inner.updates[-1]["state"])
        return [copy.deepcopy(state), copy.deepcopy(state)]


async def test_a_persisting_stall_is_denied_once(config, observation, backend, tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": intent()}], max_calls=1)
    runtime = Runtime(config, StillBackend(backend))
    try:
        await decisions(runtime, observation, 8)
    finally:
        await runtime.close()
    assert [e["reason"] for e in kinds(runtime, "escalation")] == ["stall_no_motion"]
    # One review denied, then one stall that persists for four decisions: denied once, not once per decision.
    assert [d["reason"] for d in kinds(runtime, "escalation_denied")] == ["periodic_review", "stall_no_motion"]
    assert stops(runtime) == ["episode_closed"]


@pytest.mark.slow  # 1.5 s Codex turn plus a 2.5 s pause so the rows outlive the 3 s deadline
async def test_slow_rows_run_past_the_decision_deadline(config, observation, backend, tmp_path, monkeypatch):
    config["decision_seconds"] = 3
    scripted(config, tmp_path, monkeypatch, [{"sleep": 1.5, "answer": intent(execute_steps=2)}])
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        for index in range(3):
            await runtime.update_obs(observation)
            rows = await runtime.get_action()
            if index == 2:  # the slow decision: its rows finish after the 3 s decision deadline
                assert kinds(runtime, "escalation") and len(rows) == 2
                await execute(runtime, rows[:1], observation)
                await asyncio.sleep(2.5)
                rows = rows[1:]
            await execute(runtime, rows, observation, terminal=index == 2)
    finally:
        await runtime.close()
    assert runtime.gate.step == 6 and "cancelled_or_expired" not in stops(runtime)
    assert not kinds(runtime, "model_failure")  # the brain's step timer ran out during the rows, not the model


async def test_a_stale_intent_is_refused_without_touching_the_current_decision(config, observation, backend,
                                                                              tmp_path, monkeypatch):
    scripted(config, tmp_path, monkeypatch, [{"answer": intent()}])
    runtime = Runtime(config, backend)

    class LateTurn:  # a slow turn whose decision already went to the fast path
        trace_id, exec_id = "late-slow-turn", "late-exec"

    try:
        await runtime.start()
        await runtime.update_obs(observation)
        rows = await runtime.get_action()
        with pytest.raises(ValueError, match="stale"):
            await runtime.plugin.act({"observation_id": "an-earlier-decision", "mode": "wait", "phase": "grasp",
                                      "target": "fixture object", "execute_steps": 1}, LateTurn())
        await execute(runtime, rows, observation, terminal=True)
    finally:
        await runtime.close()
    assert kinds(runtime, "stale_intent_refused")[0]["trace_id"] == "late-slow-turn"
    assert stops(runtime) == ["episode_closed"] and runtime.gate.step == 2
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


class Recorder:
    """What oeh_eval.campaign._import_sidecar needs from the sealed episode recorder."""

    def __init__(self):
        self.manifest = {"scenario": {"permitted_observations": ["vision", "state", "instruction"]},
                         "condition": {"model": {"gpt_model_id": "gpt-6-sol"}}}
        self.rows, self.path = [], None

    def append(self, kind, payload):
        self.rows.append(kind)

    def attach(self, name, path):
        pass


async def test_the_campaign_imports_every_new_hybrid_evidence_kind(config, observation, backend, tmp_path,
                                                                   monkeypatch):
    from oeh_eval.campaign import _import_sidecar
    scripted(config, tmp_path, monkeypatch, [{"answer": {"tool": None}}, {"answer": intent(), "output_tokens": 5000}])
    runtime = Runtime(config, backend)
    try:
        await decisions(runtime, observation, 5)
    finally:
        await runtime.close()
    sidecar = tmp_path / "policy-events.jsonl"
    sidecar.write_text("".join(json.dumps({"kind": e["kind"], "payload": e["payload"]}) + "\n"
                               for e in runtime.events))
    recorder = Recorder()
    summary = _import_sidecar(recorder, sidecar)
    assert summary["events"] == len(runtime.events)
    for kind in ("brain_preflight", "escalation", "slow_decision_no_action", "return_to_fast", "budget_exceeded",
                 "usage", "model_call", "decision_observation", "policy_intent"):
        assert kind in recorder.rows, kind
