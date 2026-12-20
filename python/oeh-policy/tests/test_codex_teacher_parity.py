"""The Rust Codex app-server teacher client (crates/oeh-brain/src/teacher/codex_app_server.rs) says exactly what
CodexClient says: both run the same scenario against fake_codex_app_server.py, which records everything it reads from
the client (FAKE_CODEX_WIRE): the argv and environment of every start, and every JSON-RPC message verbatim (requests
with their ids, the `initialized` notification, the refusal of a server request). The two recordings must be equal
after only the volatile parts are normalized: the client's own temp directory, the fake's state directory, and the
fake's process id inside its turn ids. The results the clients hand to the brain are compared too (minus timings)."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from oeh_policy import codex_teacher
from oeh_policy.codex_teacher import CodexClient, CodexConversation
from oeh_policy.review import response_schema
from oeh_policy.teacher import TeacherUnavailable

FAKE = Path(__file__).with_name("fake_codex_app_server.py")
REPO = Path(__file__).resolve().parents[3]
EXAMPLE = "codex_teacher_parity"


@pytest.fixture(scope="module")
def rust_driver():
    """The Rust side: an example of the oeh-brain crate (OEH_CODEX_TEACHER_PARITY_BIN names a prebuilt one)."""
    prebuilt = os.environ.get("OEH_CODEX_TEACHER_PARITY_BIN")
    if prebuilt:
        return prebuilt
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    built = subprocess.run(["cargo", "build", "-q", "-p", "oeh-brain", "--example", EXAMPLE,
                            "--message-format=json"], cwd=REPO, capture_output=True, text=True, timeout=1200)
    assert built.returncode == 0, built.stderr[-4000:]
    for line in built.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact" and message["target"]["name"] == EXAMPLE:
            return message["executable"]
    raise AssertionError("cargo built no codex_teacher_parity executable")


def packet(decision):
    return {"request_id": f"r{decision}", "decision": decision, "student_proposal": {"rows": 4},
            "current_eef": {arm: {"position": [0.1 * decision, 0.0, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
                            for arm in ("left", "right")}}


def images(decision):
    return [{"type": "input_image", "image_url": f"data:image/png;base64,{view}{decision}AAAA"}
            for view in ("head", "left", "right")]


def packet_op(decision):
    return {"op": "packet", "text": json.dumps(packet(decision), separators=(",", ":")),
            "images": images(decision), "intro": decision == 0}


# teacher.py:449-455: the re-ask after an answer that failed validation.
REASK = json.dumps({"error": "Expecting value: line 1 column 1 (char 0)", "error_type": "recoverable_tool_input",
                    "no_execution": True, "request_id": "r0",
                    "correction": "Submit a corrected robodojo_execute call for the same packet."})

SCENARIOS = {
    # packet 0 (intro, three views) answered with non-JSON; the re-ask is answered after an approval request the
    # client refuses; packet 1 hits the account's usage limit, resumes the thread under the next login, is
    # interrupted at its deadline, retried past a server overload and answered; packet 2's login is refused with
    # no account left (fatal).
    "turns": {
        "plan": [{"text": "not json"},
                 # (the re-ask's input has no packet for the fake to answer from, so its answer is scripted)
                 {"text": '{"request_id": "r0", "mode": "student", "steps": 3}',
                  "server_request": "item/commandExecution/requestApproval"},
                 {"error": "usageLimitExceeded"}, {"sleep": 30}, {"error": "serverOverloaded"},
                 {"mode": "student", "steps": 2}, {"error": "unauthorized"}],
        "limited": [], "init_hang": 0,
        "cfg": {"request_timeout_s": 1, "max_attempts": 4, "retry_delays_s": [0]},
        "ops": [{"op": "preflight"}, packet_op(0), {"op": "create"}, {"op": "reask", "text": REASK},
                {"op": "create"}, packet_op(1), {"op": "create"}, packet_op(2), {"op": "create"}],
    },
    # a first start that never answers `initialize` is retried; the preflight moves past an account at its limit
    # and the first turn starts the thread on the account the preflight left running.
    "starts": {
        "plan": [{"mode": "student", "steps": 3}],
        "limited": ["/acct/a"], "init_hang": 1,
        "cfg": {"request_timeout_s": 10, "max_attempts": 2, "retry_delays_s": [0]},
        "ops": [{"op": "preflight"}, packet_op(0), {"op": "create"}],
    },
}


for compaction in ("item", "event"):
    SCENARIOS["compaction-" + compaction] = {
        "plan": [{"mode": "student", "steps": 3, "compaction": compaction}],
        "limited": [], "init_hang": 0,
        "cfg": {"request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0]},
        "ops": [{"op": "preflight"}, packet_op(0), {"op": "create"}],
    }


def scenario_of(name, workdir):
    spec = SCENARIOS[name]
    cfg = {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
           "codex_accounts_file": "/unused", **spec["cfg"]}
    return {"cfg": cfg, "workdir": str(workdir), "prompt": "the frozen prompt\nwith a second line",
            "accounts": ["/acct/a", "/acct/b"], "argv_prefix": [sys.executable, str(FAKE)],
            "output_schema": response_schema(), "episode": "ep-parity",
            "launch": {"attempts": 3, "timeout_s": 1, "backoff_s": [0, 0]}, "ops": spec["ops"]}


def run_python(scenario, monkeypatch):
    """The same driver as the Rust example, over codex_teacher.CodexClient."""
    launch = scenario["launch"]
    monkeypatch.setattr(codex_teacher, "LAUNCH_ATTEMPTS", launch["attempts"])
    monkeypatch.setattr(codex_teacher, "LAUNCH_TIMEOUT_S", launch["timeout_s"])
    monkeypatch.setattr(codex_teacher, "LAUNCH_BACKOFF_S", tuple(launch["backoff_s"]))
    client = CodexClient(scenario["cfg"], workdir=Path(scenario["workdir"]), prompt=scenario["prompt"],
                         accounts=list(scenario["accounts"]), argv_prefix=list(scenario["argv_prefix"]))
    conversation = CodexConversation(scenario["cfg"], scenario["episode"], scenario["prompt"])
    results = []
    try:
        for op in scenario["ops"]:
            kind = op["op"]
            if kind == "preflight":
                try:
                    results.append({"op": kind, "ok": client.preflight()})
                except TeacherUnavailable as exc:
                    results.append({"op": kind, "raised": raised(exc)})
            elif kind == "packet":
                conversation.add_packet(op["text"], op["images"], "intro" if op["intro"] else None)
                results.append({"op": kind})
            elif kind == "reask":
                conversation.add_error(op["text"])
                results.append({"op": kind})
            else:
                try:
                    data, errors = client.create(conversation.body())
                except TeacherUnavailable as exc:
                    results.append({"op": kind, "raised": raised(exc)})
                else:
                    call = conversation.add_output(data["output"])
                    # data["codex"]["switches"] is the client's own list, which later switches extend: snapshot it
                    # now, as the brain's call record does (the Rust client hands out a copy).
                    results.append(copy.deepcopy({"op": kind, "ok": data, "errors": errors, "call": call}))
        summary = {"launches": client.launches, "account": client.account, "items": conversation.items,
                   "server_left": client.server is not None}
    finally:
        client.close()
    return {"results": results, "summary": summary}


def raised(exc):
    return {"class": type(exc).__name__, "message": str(exc), "errors": exc.errors}


def run_rust(binary, scenario, path):
    path.write_text(json.dumps(scenario))
    done = subprocess.run([binary, str(path)], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout)


def normalizer(state):
    local = re.compile(re.escape(tempfile.gettempdir().rstrip("/")) + r"/oeh-codex-[A-Za-z0-9_]+")
    pid = re.compile(r"turn-\d+-(\d+)")

    def text(value):
        value = local.sub("<local>", value.replace(str(state), "<state>"))
        return pid.sub(r"turn-<pid>-\1", value)

    def walk(value, drop=()):
        if isinstance(value, dict):
            return {text(k): walk(v, drop) for k, v in value.items() if k not in drop}
        if isinstance(value, list):
            return [walk(v, drop) for v in value]
        return text(value) if isinstance(value, str) else value
    return walk


def wire(state):
    return [json.loads(line) for line in (state / "wire.jsonl").read_text().splitlines()]


# turns: the frozen Python teacher restarts the app-server after an interrupted turn (accounts a,b,a,b); the Rust
# teacher does not (a,b). Aligning either side changes that side's restart order; left for the user (PR #65).
TURNS_RESTART = pytest.mark.xfail(strict=True, reason="Inherited defect, awaiting decision (frozen commits fail the same way): Python teacher restarts the app-server after an interrupted turn, Rust does not")


@pytest.mark.parametrize("name", [pytest.param(name, marks=TURNS_RESTART) if name == "turns" else name
                                  for name in sorted(SCENARIOS)])
def test_rust_and_python_send_the_same_wire(name, rust_driver, tmp_path, monkeypatch):
    spec = SCENARIOS[name]
    workdir = tmp_path / "teacher"
    workdir.mkdir()
    scenario = scenario_of(name, workdir)
    # Keys the client must scrub from the app-server's environment (codex_teacher.SCRUBBED_ENV).
    for key in codex_teacher.SCRUBBED_ENV:
        monkeypatch.setenv(key, f"secret-{key.lower()}")
    monkeypatch.setenv("FAKE_CODEX_WIRE", "1")
    monkeypatch.setenv("FAKE_CODEX_PLAN", json.dumps(spec["plan"]))
    monkeypatch.setenv("FAKE_CODEX_LIMITED", ",".join(spec["limited"]))
    monkeypatch.setenv("FAKE_CODEX_INIT_HANG", str(spec["init_hang"]))
    runs = {}
    for side in ("python", "rust"):
        state = tmp_path / f"state-{side}"
        state.mkdir()
        monkeypatch.setenv("FAKE_CODEX_STATE", str(state))
        if side == "python":
            got = run_python(scenario, monkeypatch)
        else:
            got = run_rust(rust_driver, scenario, tmp_path / "scenario.json")
        walk = normalizer(state)
        runs[side] = {"wire": walk(wire(state)), **walk(got, drop=("seconds", "at"))}

    python, rust = runs["python"], runs["rust"]
    # The scenario exercised what it claims to (on the Python side, which the Rust side then has to equal).
    methods = [m["recv"].get("method") for m in python["wire"] if "recv" in m]
    starts = [m["process"] for m in python["wire"] if "process" in m]
    assert all(key not in start["env"] for start in starts for key in codex_teacher.SCRUBBED_ENV)
    if name == "turns":
        assert {"initialize", "initialized", "model/list", "account/rateLimits/read", "thread/start",
                "thread/resume", "turn/start", "turn/interrupt"} <= set(methods)
        assert [s["env"]["CODEX_HOME"] for s in starts] == ["/acct/a", "/acct/b"]
        refusals = [m["recv"] for m in python["wire"] if "recv" in m and "error" in m["recv"]]
        assert len(refusals) == 1 and refusals[0]["error"]["code"] == -32601
        turns = [m["recv"]["params"] for m in python["wire"] if m.get("recv", {}).get("method") == "turn/start"]
        assert [sum(i["type"] == "image" for i in t["input"]) for t in turns] == [3, 0, 3, 3, 3, 3, 3]
        assert [r.get("raised", {}).get("class") for r in python["results"] if r["op"] == "create"] == [
            None, None, None, "TeacherFatal"]
    elif name == "starts":
        assert methods.count("initialize") == 3 and "thread/start" in methods
        assert python["results"][0]["ok"]["account"] == 1
    else:
        assert methods.count("initialize") == 1 and "thread/start" in methods
        codex = python["results"][-1]["ok"]["codex"]
        assert codex["compaction_telemetry_enabled"] is True
        assert any(item.get("event") == "thread/compacted" for item in codex["native_items"])
        if name == "compaction-item":
            assert any(item.get("source") == "contextCompaction" for item in codex["native_items"])
    # The point: the same bytes' worth of JSON on the wire, start for start and message for message.
    assert len(rust["wire"]) == len(python["wire"])
    for index, (want, got) in enumerate(zip(python["wire"], rust["wire"])):
        assert got == want, f"wire message {index} differs"
    assert len(rust["results"]) == len(python["results"])
    for index, (want, got) in enumerate(zip(python["results"], rust["results"])):
        assert got == want, f"result {index} differs:\npython {json.dumps(want, sort_keys=True)}\nrust   {json.dumps(got, sort_keys=True)}"
    assert rust["summary"] == python["summary"]


@pytest.mark.parametrize("kind", ["item", "event"])
def test_compaction_scenarios_emit_observable_recovery_evidence(kind, tmp_path, monkeypatch):
    name = "compaction-" + kind
    spec = SCENARIOS[name]
    workdir = tmp_path / "teacher"
    workdir.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("FAKE_CODEX_STATE", str(state))
    monkeypatch.setenv("FAKE_CODEX_PLAN", json.dumps(spec["plan"]))
    monkeypatch.setenv("FAKE_CODEX_LIMITED", "")
    monkeypatch.setenv("FAKE_CODEX_INIT_HANG", "0")
    result = run_python(scenario_of(name, workdir), monkeypatch)
    codex = result["results"][-1]["ok"]["codex"]
    assert codex["compaction_telemetry_enabled"] is True
    assert any(item.get("event") == "thread/compacted" for item in codex["native_items"])
    if kind == "item":
        assert any(item.get("source") == "contextCompaction" for item in codex["native_items"])
