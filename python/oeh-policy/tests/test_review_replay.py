"""review.replay_prefix on the real kernel: a recorded attempt's prefix replays as harness actions, then the fake
teacher takes over with the bookkeeping the original packet carried (oeh_policy.review_replay)."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from oeh_policy.contracts import digest, validate_config
from oeh_policy.evidence import validate_attempt
from oeh_policy.review_replay import ReplayPrefix, build_prefix, validate_replay_prefix
from oeh_policy.runtime import Runtime

from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

GUARD = {"enforce": True, "handback_failed": 3, "handback_still": 2, "release_check": 2, "show_bounds": True, "grip_note": True,
         "hold_grip": True, "even_eef": True}
# The validated review block of REFERENCE below at 247ca4ca (before review.replay_prefix existed): the key, absent,
# adds nothing to a frozen configuration.
REFERENCE_DIGEST = "966f34ecb5748f061c41bec459c726bb8ebd0c9db39a87f9bc490db972116f65"
REFERENCE = {"call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
             "task": "classify_objects", "guard": {"enforce": True, "release_check": 2, "handback_failed": 3},
             "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": "/bin/sh",
                         "base_url": "http://127.0.0.1:1/v1", "request_timeout_s": 10, "max_attempts": 1,
                         "retry_delays_s": [0], "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}}}


def script():
    """Four scripted decisions: student 3, eef 2 (judged failed), student 3, student 2."""
    def student(steps, status="progressing"):
        def decide(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": steps, "reason": "aligned",
                    **empty_fields(packet), "assessment": assessment(status, first=packet["decision"] == 0)}
        return decide

    def eef(packet, body):
        fields = empty_fields(packet)
        fields["target"]["right"]["position"] = [p + d for p, d in zip(packet["current_eef"]["right"]["position"],
                                                                      [0, 0, .03])]
        fields["target"]["right"]["gripper_closed"] = True
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "raise the right arm",
                **fields, "assessment": assessment("failed", intent="misaligned")}
    return [student(3), eef, student(3, "recovered"), student(2)]


async def attempt(config, observation, tmp_path, name, teacher, calls, **review):
    backend = ChunkBackend()
    (tmp_path / name).mkdir(exist_ok=True)
    cfg = review_config(copy.deepcopy(config), tmp_path / name, teacher.url, guard=GUARD, **review)
    cfg["output"] = str(tmp_path / name / "attempt")
    runtime = Runtime(cfg, backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, copy.deepcopy(observation), calls)
    finally:
        await runtime.close()
    return runtime, backend, got


def packet(runtime, decision):
    return json.loads((runtime.output / "teacher" / "packets" / f"{decision:04d}.json").read_text())


async def test_the_prefix_hands_over_with_the_original_packet_state(config, observation, tmp_path):
    original = FakeTeacher(script())
    try:
        source, backend_a, rows_a = await attempt(config, observation, tmp_path, "original", original, 4)
    finally:
        original.close()
    assert [len(rows) for rows in rows_a] == [3, 2, 3, 2]
    boundary = packet(source, 2)
    assert boundary["native_step"] == 5 and boundary["counters"]["decisions"] == 2
    prefix = build_prefix(source.events, source.output / "teacher" / "packets", 5, {"attempt": "test"})
    assert prefix["handover_decision"] == 2 and [len(e["segments"]) for e in prefix["packets"]] == [1, 1]
    assert prefix["packets"][1]["segments"][0]["intent"]["mode"] == "eef"
    assert prefix["packets"][1]["segments"][0]["assessment"]["execution_status"] == "failed"
    file = tmp_path / "prefix.json"
    file.write_text(json.dumps(prefix))
    with pytest.raises(ValueError, match="not the step of exactly one teacher packet"):
        build_prefix(source.events, source.output / "teacher" / "packets", 4)

    # The retry: the two recorded decisions replay, then the teacher decides twice from the boundary.
    retry = FakeTeacher(script()[2:])
    try:
        runtime, backend, rows_b = await attempt(config, observation, tmp_path, "retry", retry, 4,
                                                 replay_prefix={"file": str(file), "native_steps": 5})
    finally:
        retry.close()
    assert [len(rows) for rows in rows_b] == [3, 2, 3, 2]
    for a, b in zip(rows_a[:2], rows_b[:2]):  # the recorded rows, unchanged
        assert digest(a) == digest(b)
    # Nothing asked OpenWAM or the teacher before the boundary.
    assert backend.calls == 2 and len(retry.requests) == 2
    assert len(backend.updates) == len(backend_a.updates) - 5
    # A backend with per-step memory (WallX's record_frame) still gets the step-0 observation during the prefix.
    class FrameBackend(ChunkBackend):
        def record_frame(self, image, state=None):
            pass
    retry = FakeTeacher(script()[2:])
    (tmp_path / "frame").mkdir()  # review_config makes its secrets directory under an existing one, once (as attempt() above)
    try:
        runtime_f = Runtime(review_config(copy.deepcopy(config), tmp_path / "frame", retry.url, guard=GUARD,
                                          replay_prefix={"file": str(file), "native_steps": 5}) | {"output": str(tmp_path / "frame-attempt")},
                            frame_backend := FrameBackend())
        try:
            await runtime_f.start()
            await run_decisions(runtime_f, copy.deepcopy(observation), 4)
        finally:
            await runtime_f.close()
    finally:
        retry.close()
    assert len(frame_backend.updates) == len(backend.updates) + 1 and frame_backend.calls == 2
    kinds = [e["kind"] for e in runtime.events]
    assert kinds.count("review_replay") == 2 and kinds.count("review_replay_packet") == 2
    assert kinds.count("review_replay_handover") == 1 and kinds.count("teacher_packet") == 2
    steps = [e["payload"]["native_step"] for e in runtime.events if e["kind"] == "teacher_packet"]
    assert steps == [5, 8]
    brains = [e["payload"]["brain"] for e in runtime.events if e["kind"] == "policy_intent"]
    assert brains == ["replay", "replay", "teacher", "teacher"]
    # The first live packet carries what the original packet 2 carried (H1b's acceptance fields).
    live = packet(runtime, 2)
    for field in ("native_step", "counters", "current_eef", "home_offset", "episode_start_eef", "previous_result",
                  "student_proposal", "review_guard", "remaining_steps", "task_started", "instruction"):
        assert live[field] == boundary[field], field
    assert live["decision"] == 2 and "task_context" in live and "task_context" not in boundary
    assert live["previous_result"]["assessment"]["execution_status"] == "failed"
    # The guard saw the original packets: packet 3 is accounted for as in the original.
    assert packet(runtime, 3)["review_guard"] == packet(source, 3)["review_guard"]
    summary = next(e["payload"] for e in runtime.events if e["kind"] == "teacher_summary")
    assert summary["counters"] == next(e["payload"] for e in source.events if e["kind"] == "teacher_summary")["counters"]
    assert summary["replay_prefix"] == {"native_steps": 5, "handover_decision": 2, "units": 2, "executed_units": 2,
                                        "handed_over": True}
    assert validate_attempt(Path(runtime.cfg["output"]))["integrity_ok"]


def test_without_the_key_the_review_block_and_its_hash_are_unchanged():
    validated = validate_config({**_base(), "review": copy.deepcopy(REFERENCE)})
    assert "replay_prefix" not in validated["review"]
    assert digest(validated["review"]) == REFERENCE_DIGEST
    with_key = validate_config({**_base(), "review": {**copy.deepcopy(REFERENCE),
                                                      "replay_prefix": {"file": "/tmp/p.json", "native_steps": 5}}})
    assert with_key["review"]["replay_prefix"] == {"file": "/tmp/p.json", "native_steps": 5}
    for bad in ({"file": "p.json", "native_steps": 5}, {"file": "/tmp/p.json"}, {"file": "/tmp/p.json", "native_steps": 0},
                {"file": "/tmp/p.json", "native_steps": 5, "extra": 1}):
        with pytest.raises(ValueError):
            validate_replay_prefix(bad)


def test_a_prefix_file_must_match_its_configuration(tmp_path):
    prefix = {"schema": "oeh.review.replay_prefix.v1", "native_steps": 3, "handover_decision": 1, "packets_dir": None,
              "packets": [{"decision": 0, "request_id": "r", "native_step": 0, "packet": {},
                           "segments": [{"kind": "decision", "source": "teacher", "native_step": 0,
                                         "intent": {"mode": "student", "steps": 3}, "rows": [{}, {}, {}]}]}]}
    loaded = ReplayPrefix(prefix, 3)
    assert loaded.pending(0) and not loaded.done
    with pytest.raises(RuntimeError, match="expects native step 0"):
        loaded.pending(1)
    with pytest.raises(ValueError, match="differs from the file"):
        ReplayPrefix(prefix, 4)
    broken = copy.deepcopy(prefix)
    broken["packets"][0]["segments"][0]["rows"] = [{}]
    with pytest.raises(ValueError, match="rows end at native step 1"):
        ReplayPrefix(broken, 3)


def _base():
    from oeh_policy.contracts import file_digest
    return {"schema": "oeh.policy.v1", "mode": "review", "embodiment": "dual_arm_ee16", "repository": "/tmp",
            "kernel": "/bin/sh", "output": "/tmp/x", "model_id": "synthetic-vla", "checkpoint_sha256": "a" * 64,
            "normalization_sha256": "b" * 64, "identity_files": {"/bin/sh": file_digest(Path("/bin/sh"))},
            "max_chunk_steps": 4, "native_step_limit": 50, "wall_seconds": 30, "decision_seconds": 5,
            "gripper_state_semantics": "previous_command", "data_kind": "synthetic",
            "action_limits": {"frame": "env_relative_world", "quaternion": "wxyz", "left_xyz_bounds": [[-1, 1]] * 3,
                              "right_xyz_bounds": [[-1, 1]] * 3}}
