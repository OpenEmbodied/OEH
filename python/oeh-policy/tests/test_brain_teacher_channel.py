"""review.teacher.channel: the same review episode through the real kernel with the teacher's model loop in this
process (python, oeh_policy.teacher.TeacherBrain) and in the kernel's slow-brain module (brain, oeh-brain's
`brain-teacher` lane), against the same stand-in Codex app-server (fake_codex_app_server.py) answering the same script.

The acceptance gate of the brain channel: everything the evaluator and the app-server can see must be the same.
  - the wire: every app-server start (argv, environment) and every JSON-RPC message the client sent, in order;
  - the decisions: the rows each official call received, every intent the teacher proposed (policy_intent) and the
    proposals kernel admission saw from brain `teacher` (act/proposed, act/admitted, act/result);
  - the records: every events.jsonl row in order (teacher_preflight, model_call, usage, teacher_call_error,
    model_failure, model_timing, teacher_invalid, teacher_decision, teacher_fatal, teacher_summary, ...), the call
    artifacts teacher/call-NNNN.json and -output.json, the prompt and tool files, the policy-fatal report, and the
    attempt's own integrity check.
Only what differs between any two runs is normalized: timestamps and durations, the kernel's trace/exec/proposal ids,
the run's directories (attempt, fake state, the client's temp dir), the fake's pid in its turn ids, and the
configuration hash (the switch itself is part of the configuration). Request, observation and candidate ids are made
deterministic (uuid4 is replaced by a counter in both runs) so that packets, and therefore the wire, are comparable.
"""
import copy
import json
import os
import re
import stat
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

from oeh_policy.contracts import digest, validate_review
from oeh_policy.evidence import validate_attempt
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import TEACHER_METHODS

from test_review_mode import ChunkBackend

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

FAKE = Path(__file__).with_name("fake_codex_app_server.py")
# One entry per model turn, across app-server processes.
PLAN = [
    {"mode": "student", "steps": 3},                     # packet 0: a valid student decision
    {"text": "this is not a robodojo_execute call"},     # packet 1: invalid, re-asked with the refusal text ...
    {"mode": "edit", "steps": 2, "delta": [0, 0, .01]},  # ... answered with an edit (lift the left arm 1 cm)
    {"error": "usageLimitExceeded"},                     # packet 2: login a at its limit: login b resumes the thread
    {"mode": "student", "steps": 2},                     # ... and answers
    {"error": "unauthorized"},                           # packet 3: login b refused, no login left: fatal
]
CALLS = 4  # official calls; the fourth ends the attempt on the teacher's refusal
VOLATILE = {"mono_ns", "duration_ms", "seconds", "requests_seconds", "wall_seconds", "start_seconds", "at", "trace_id", "exec_id",
            "proposal_id", "verdict_trace", "configuration_sha256", "t_kernel", "seq", "ts_ns", "kernel_trace_id",
            "kernel_exec_id", "started_monotonic_ns", "started_utc", "completed_monotonic_ns", "completed_utc"}


class Ids:
    """uuid4 for the runtime, as a counter: both runs get the same request, observation and candidate ids."""

    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return uuid.UUID(int=self.n)


@pytest.fixture
def codex(tmp_path):
    """The fake's program and two logins, shared by both runs (they are part of the configuration)."""
    program = tmp_path / "codex"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    homes = tmp_path / "homes.txt"
    homes.write_text(f"{tmp_path / 'login-a'}\n{tmp_path / 'login-b'}\n")
    return program, homes


def review(config, output, program, homes, channel, guard=None):
    cfg = copy.deepcopy(config)
    cfg.update(mode="review", max_chunk_steps=4, decision_seconds=5, output=str(output), review={
        # A wide call budget: every answer here arrives within its call, so neither run holds.
        "call_seconds": 20, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects",
        "teacher": {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
                    "codex_accounts_file": str(homes), "codex_program": str(program), "request_timeout_s": 10,
                    "max_attempts": 2, "retry_delays_s": [0], "channel": channel}})
    if guard is not None:
        cfg["review"]["guard"] = guard
    return cfg


async def episode(channel, config, observation, tmp_path, codex, monkeypatch, prestarted=False, guard=None):
    """One review attempt; what the evaluator and the app-server saw of it. ``prestarted``: the app-server is started
    and preflighted with the policy server (model.py, TIME-1), as on the pod, and the runtime takes it at its start."""
    import oeh_eval.runtime_config as runtime_config
    program, homes = codex
    root = tmp_path / channel
    state = root / "fake"
    state.mkdir(parents=True)
    monkeypatch.setenv("FAKE_CODEX_STATE", str(state))
    monkeypatch.setenv("FAKE_CODEX_PLAN", json.dumps(PLAN))
    monkeypatch.setenv("FAKE_CODEX_LIMITED", "")
    monkeypatch.setenv("FAKE_CODEX_WIRE", "1")
    monkeypatch.setattr(uuid, "uuid4", Ids())
    fatal = []
    monkeypatch.setattr(runtime_config, "report_policy_fatal",
                        lambda reason, provider_error=None: fatal.append({"reason": reason,
                                                                          "provider_error": provider_error}))
    runtime = Runtime(review(config, root / "attempt", program, homes, channel, guard), ChunkBackend())
    if prestarted:
        from oeh_policy.codex_teacher import prestart
        from oeh_policy.teacher import prompt_text
        runtime.teacher_start = prestart(runtime.cfg["review"]["teacher"],
                                         prompt_text(runtime.cfg["review"].get("schedule")))
    got, error = [], None
    observation = copy.deepcopy(observation)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        for _ in range(CALLS):
            rows = await runtime.get_action()
            got.append(rows)
            for row in rows:
                ticket = await runtime.before_action(row)
                observation["state"].update(copy.deepcopy(row))
                await runtime.after_action(ticket, row, observation["state"], False)
                await runtime.update_obs(observation)
    except RuntimeError as exc:
        error = str(exc)
    finally:
        await runtime.close()
    output = runtime.output
    teacher = output / "teacher"
    return {"rows": [[{k: [float(x) for x in v] for k, v in row.items()} for row in rows] for rows in got],
            "error": error, "fatal": fatal, "events": copy.deepcopy(runtime.events),
            "kernel": runtime.kernel_events,
            "artifacts": {p.name: json.loads(p.read_text()) for p in sorted(teacher.glob("call-*.json"))},
            "files": {name: (teacher / name).read_text() for name in ("prompt.md", "tool.json")},
            "wire": [json.loads(line) for line in (state / "wire.jsonl").read_text().splitlines()],
            "integrity": validate_attempt(output)["integrity_ok"],
            "app_server_logs": sorted(p.name for p in (output / "codex-app-server").glob("*")),
            "root": root}


def normalizer(root, artifacts):
    input_hashes = {}
    local = re.compile(re.escape(tempfile.gettempdir().rstrip("/")) + r"/oeh-codex-[A-Za-z0-9_]+")
    pid = re.compile(r"turn-\d+-(\d+)")

    def text(value):
        value = local.sub("<local>", value.replace(str(root), "<root>"))
        return pid.sub(r"turn-<pid>-\1", value)

    def walk(value):
        if isinstance(value, dict):
            # VLA calls hash the observation; internal brain calls hash their own payload.
            # Only teacher artifacts contain the audit clocks normalized below.
            if value.get("method") in {*TEACHER_METHODS.values(), "teacher_responses"}:
                path = value.get("input_artifact")
                assert path in input_hashes, "teacher model_call has no matching input artifact"
                raw_hash, normalized_hash = input_hashes[path]
                assert value.get("input_sha256") == raw_hash, "model_call digest does not match its raw artifact"
                value = {**value, "input_sha256": normalized_hash}
            return {text(k): ("<volatile>" if k in VOLATILE else walk(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return text(value) if isinstance(value, str) else value
    for name, artifact in artifacts.items():
        phase = "completed" if name.endswith("-output.json") else "started"
        assert type(artifact[phase + "_monotonic_ns"]) is int and artifact[phase + "_monotonic_ns"] > 0
        assert isinstance(artifact[phase + "_utc"], (int, float)) and artifact[phase + "_utc"] > 0
        if phase == "started":
            input_hashes["teacher/" + name] = (digest(artifact), digest(walk(artifact)))
        else:
            started = artifacts[name.replace("-output.json", ".json")]
            assert artifact["completed_monotonic_ns"] >= started["started_monotonic_ns"]
    return walk


def admitted(kernel_events):
    """What kernel admission saw from the teacher brain."""
    return [(e["kind"], e["payload"].get("capability"), e["payload"].get("params"), e["payload"].get("outcome"))
            for e in kernel_events if e["kind"].startswith("act/") and e["payload"].get("brain_id") == "teacher"]


def test_the_channel_switch_leaves_the_frozen_configuration_alone():
    base = {"teacher": {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
                        "codex_accounts_file": "/acct.txt"}}
    assert "channel" not in validate_review(base)["teacher"]
    assert validate_review({"teacher": {**base["teacher"], "channel": "brain"}})["teacher"]["channel"] == "brain"
    with pytest.raises(ValueError, match="channel must be one of"):
        validate_review({"teacher": {**base["teacher"], "channel": "kernel"}})
    paid = {"api": "openai_responses", "model": "gpt-5", "reasoning_effort": "high", "api_key_file": "/k",
            "prices_usd_per_million": {"input": 1, "cached_input": 0.1, "output": 8}}
    validate_review({"teacher": {**paid, "channel": "python"}})
    with pytest.raises(ValueError, match="channel brain runs only"):
        validate_review({"teacher": {**paid, "channel": "brain"}})


# The frozen Python Codex teacher records failed-call diagnostics (turn_delivery, input_*: 9433ccba7) and restarts the
# app-server after an interrupted turn; the Rust lane does neither. Same defect as test_codex_teacher_parity[turns].
TEACHER_PARITY = pytest.mark.xfail(strict=True, reason="Inherited defect, awaiting decision (frozen commits fail the "
                                   "same way): Python teacher records turn_delivery/input_* diagnostics the Rust lane does not")


@TEACHER_PARITY
@pytest.mark.parametrize("prestarted", [False, True], ids=["started-at-reset", "prestarted"])
async def test_python_and_brain_channels_run_the_same_episode(config, observation, tmp_path, codex, monkeypatch,
                                                              prestarted):
    """Prestarted: the brain lane adopts the app-server the policy server started (a relay onto its stdio), so the
    wire is the python channel's to the message: one start, one handshake, one preflight, then the episode."""
    runs = {}
    for channel in ("python", "brain"):
        runs[channel] = episode_result = await episode(channel, config, observation, tmp_path, codex, monkeypatch,
                                                       prestarted)
        walk = normalizer(episode_result["root"], episode_result["artifacts"])
        for key in ("events", "artifacts", "files", "wire", "error", "fatal"):
            episode_result[key] = walk(episode_result[key])
        episode_result["admitted"] = walk(admitted(episode_result["kernel"]))
    python, brain = runs["python"], runs["brain"]

    # The script ran as written, on the python channel (which the brain channel then has to equal).
    kinds = [e["kind"] for e in python["events"]]
    assert [len(rows) for rows in python["rows"]] == [3, 2, 2]
    assert python["error"].startswith("review teacher refused: every codex account refused: unauthorized")
    assert kinds.count("teacher_packet") == 4 and kinds.count("teacher_invalid") == 1
    assert kinds.count("teacher_decision") == 3 and kinds.count("teacher_fatal") == 1
    intents = [e["payload"]["params"]["mode"] for e in python["events"] if e["kind"] == "policy_intent"]
    assert intents == ["student", "edit", "student"]
    summary = next(e["payload"] for e in python["events"] if e["kind"] == "teacher_summary")
    assert summary["calls"] == 5 and summary["failed_calls"] == 1 and summary["invalid_or_refused"] == 1
    assert python["fatal"][0]["provider_error"] == {
        "status": 401, "type": "authentication_error", "code": "codex_unauthorized", "message": "fixture unauthorized",
        "attempt": 1, "seconds": "<volatile>", "account": 1, "retry": False, "fatal": True}
    starts = [m["process"] for m in python["wire"] if "process" in m]
    assert [s["env"]["CODEX_HOME"] for s in starts] == [str(tmp_path / "login-a"), str(tmp_path / "login-b")]
    methods = [m["recv"].get("method") for m in python["wire"] if "recv" in m]
    assert {"thread/start", "thread/resume", "model/list", "account/rateLimits/read"} <= set(methods)
    reask = [m["recv"]["params"]["input"] for m in python["wire"] if m.get("recv", {}).get("method") == "turn/start"][2]
    assert json.loads(reask[0]["text"])["error_type"] == "recoverable_tool_input"
    assert len(python["artifacts"]) == 9 and python["integrity"]  # four answered calls with output, five inputs

    # Each channel ran its own teacher: only the brain run went through the kernel lane.
    bridged = {c: [e for e in runs[c]["kernel"] if e["kind"] in ("brain/teacher_bridge", "obs/teacher_bridge")]
               for c in runs}
    assert not bridged["python"] and bridged["brain"]

    # The point: the brain channel equals it.
    assert brain["rows"] == python["rows"]
    assert brain["error"] == python["error"]
    assert brain["fatal"] == python["fatal"]
    assert brain["admitted"] == python["admitted"] and python["admitted"]
    assert len(brain["wire"]) == len(python["wire"])
    for index, (want, got) in enumerate(zip(python["wire"], brain["wire"])):
        assert got == want, f"wire message {index} differs"
    assert brain["files"] == python["files"]
    # Each app-server start's stderr is kept in the attempt (diagnosis only), under the same names on both channels.
    assert brain["app_server_logs"] == python["app_server_logs"] == ["app-server-1.stderr", "app-server-2.stderr"]
    assert sorted(brain["artifacts"]) == sorted(python["artifacts"])
    for name, want in python["artifacts"].items():
        assert brain["artifacts"][name] == want, f"{name} differs"
    assert [e["kind"] for e in brain["events"]] == kinds
    for index, (want, got) in enumerate(zip(python["events"], brain["events"])):
        assert got == want, f"event {index} ({want['kind']}) differs:\n{json.dumps(want)}\n{json.dumps(got)}"
    assert brain["integrity"]


def lock_of(tmp_path, arm, run_output, case="classify_objects__standard__g0__l5"):
    """A one-attempt lock laid out as the evaluator leaves it, around one runtime's output."""
    import shutil
    lock = tmp_path / f"lock-{arm}"
    output = tmp_path / f"runtime-{arm}"
    shutil.copytree(run_output, output / "run-1" / "review")
    frozen = lock / "policy" / "robodojo" / case / "review.frozen.json"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(json.dumps({"output": str(output)}))
    attempt = lock / "robodojo" / case / "attempts" / "0001-openwam_oeh_review"
    attempt.mkdir(parents=True)
    (attempt / "events.jsonl").write_text(json.dumps({"kind": "execution", "payload": {"run_id": "run-1"}}) + "\n")
    (attempt / "seal.json").write_text(json.dumps({"status": "sealed", "failure_class": "policy"}))
    return lock


async def test_the_brain_check_comparator_passes_the_two_channels(config, observation, tmp_path, codex, monkeypatch,
                                                                  capsys):
    """experiments/openwam-gpt-hybrid/brain-check/brain_check.py over one prestarted episode per channel: every
    criterion it can judge here passes, and it sees each arm's channel (the lane spoke and adopted the prestart)."""
    import importlib.util
    path = Path(__file__).resolve().parents[3] / "experiments/openwam-gpt-hybrid/brain-check/brain_check.py"
    spec = importlib.util.spec_from_file_location("brain_check", path)
    brain_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brain_check)
    locks = {}
    for channel, arm in (("python", "pyref"), ("brain", "brain")):
        result = await episode(channel, config, observation, tmp_path, codex, monkeypatch, prestarted=True)
        locks[arm] = lock_of(tmp_path, arm, result["root"] / "attempt")
    code = brain_check.main(["--brain", str(locks["brain"]), "--pyref", str(locks["pyref"]),
                             "--json", str(tmp_path / "check.json")])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "channels: each arm ran its own channel" in printed
    verdicts = json.loads((tmp_path / "check.json").read_text())["verdicts"]
    assert verdicts == {"channels": "PASS", "a": "PASS", "b": "PASS", "c": "PASS", "d": "PASS"}
    assert "brain: 3 executed teacher intents, 3 match" in printed and "pyref: 3 executed teacher intents" in printed
    assert "cases with identical packet 0: 1" in printed


def test_the_comparator_reads_an_intent_moved_by_its_last_bit_as_the_same_decision():
    """Criterion (d) on dev30 round 1 flagged 40 of 305 eef intents on the python reference itself: the executed
    intent crosses the kernel, whose JSON parser can move a float by its last bit (a normalized quaternion). The
    comparator treats that as the same decision; any real difference still counts."""
    import importlib.util
    path = Path(__file__).resolve().parents[3] / "experiments/openwam-gpt-hybrid/brain-check/brain_check.py"
    spec = importlib.util.spec_from_file_location("brain_check", path)
    brain_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brain_check)
    import math
    w = 0.4319414398633386
    intent = {"mode": "eef", "steps": 3, "target": {"left": {"position": [0.1, -0.2, 0.3],
                                                             "quaternion_wxyz": [w, 0.5, -0.5, 0.55],
                                                             "gripper_closed": True}}}
    drifted = copy.deepcopy(intent)
    drifted["target"]["left"]["quaternion_wxyz"][0] = math.nextafter(w, 1.0)
    assert drifted != intent and brain_check.among(drifted, [intent])
    moved = copy.deepcopy(intent)
    moved["target"]["left"]["position"][2] = 0.300001
    assert not brain_check.among(moved, [intent])
    flipped = copy.deepcopy(intent)
    flipped["target"]["left"]["gripper_closed"] = 1
    assert not brain_check.among(flipped, [intent])
    assert not brain_check.among({**intent, "steps": 4}, [intent]) and not brain_check.among(intent, [])


@TEACHER_PARITY
async def test_a_review_guard_refusal_reaches_the_teacher_the_same_way_on_both_channels(config, observation, tmp_path,
                                                                                        codex, monkeypatch):
    """review.guard (oeh_policy.review_guard) refuses before admission on both channels: the brain lane hands the
    refusal back to the model with the guard's error_type (review_guard), as TeacherBrain._decide does, so the wire,
    the records and the rows stay the python channel's. Here min_student_steps 4 refuses the script's 3-step student
    answers."""
    guard = {"enforce": True, "min_student_steps": 4}
    runs = {}
    for channel in ("python", "brain"):
        runs[channel] = result = await episode(channel, config, observation, tmp_path / "guard", codex, monkeypatch,
                                               guard=guard)
        walk = normalizer(result["root"], result["artifacts"])
        for key in ("events", "artifacts", "wire", "error", "fatal"):
            result[key] = walk(result[key])
    python, brain = runs["python"], runs["brain"]
    refusals = [m for m in python["wire"] if m.get("recv", {}).get("method") == "turn/start"
                and '"error_type":"review_guard"' in json.dumps(m["recv"]["params"]["input"]).replace("\\", "")
                .replace(" ", "")]
    assert refusals, "the guard refused nothing: the test no longer exercises the refusal path"
    assert any(e["kind"] == "review_guard" for e in python["events"])
    assert brain["rows"] == python["rows"] and brain["error"] == python["error"]
    for index, (want, got) in enumerate(zip(python["wire"], brain["wire"])):
        assert got == want, f"wire message {index} differs"
    assert len(brain["wire"]) == len(python["wire"])
    assert [e["kind"] for e in brain["events"]] == [e["kind"] for e in python["events"]]
    for index, (want, got) in enumerate(zip(python["events"], brain["events"])):
        assert got == want, f"event {index} ({want['kind']}) differs"
    assert brain["artifacts"] == python["artifacts"]
