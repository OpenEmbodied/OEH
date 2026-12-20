"""The review teacher over Claude Code logins: a stand-in CLI (fake_claude_code.py) plays ``claude -p``."""
import json
import os
import sys
from pathlib import Path

import pytest

from oeh_policy.claude_code_teacher import CC_FIRST_INTRO, ClaudeCodeClient, ClaudeCodeConversation, read_accounts
from oeh_policy.contracts import validate_review
from oeh_policy.review import response_schema
from oeh_policy.teacher import TeacherFatal, TeacherUnavailable

FAKE = Path(__file__).with_name("fake_claude_code.py")
PACKET = {"request_id": "r1", "decision": 0, "student_proposal": {"rows": 4},
          "current_eef": {arm: {"position": [0.0, 0.0, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
                          for arm in ("left", "right")}}
IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}


def teacher_cfg(**overrides):
    cfg = {"api": "claude_code", "model": "claude-opus-5-5", "reasoning_effort": "xhigh", "request_timeout_s": 10,
           "max_attempts": 2, "retry_delays_s": [0], "claude_accounts_file": "/unused"}
    cfg.update(overrides)
    return cfg


@pytest.fixture
def state(tmp_path):
    directory = tmp_path / "fake-state"
    directory.mkdir()
    return directory


def plan(state, *turns, limited=(), signed_out=()):
    (state / "plan.json").write_text(json.dumps(list(turns)))
    (state / "limited").write_text("\n".join(limited))
    (state / "signed_out").write_text("\n".join(signed_out))


def client(tmp_path, state, accounts=None, **overrides):
    accounts = accounts or [str(tmp_path / "login-a")]
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return ClaudeCodeClient(teacher_cfg(**overrides), workdir=work, prompt="the frozen prompt", accounts=accounts,
                            argv_prefix=[sys.executable, str(FAKE), str(state)])


def first_body(conversation):
    conversation.add_packet(json.dumps(PACKET), [IMAGE], intro="first")
    return conversation.body()


def requests(state):
    return [json.loads(line) for line in (state / "requests.jsonl").read_text().splitlines()]


def test_config_names_the_login_list_and_takes_claude_efforts(tmp_path):
    checked = validate_review({"teacher": teacher_cfg(claude_accounts_file="/a/claude-accounts.txt",
                                                      reasoning_effort="max")})["teacher"]
    assert checked["api"] == "claude_code" and checked["reasoning_effort"] == "max"
    with pytest.raises(ValueError, match="claude_accounts_file must be an absolute path"):
        validate_review({"teacher": teacher_cfg(claude_accounts_file="accounts.txt")})
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_review({"teacher": teacher_cfg(claude_accounts_file="/a", reasoning_effort="none")})
    accounts = tmp_path / "accounts.txt"
    accounts.write_text("# logins\n/home/a/.claude-1\n/home/a/.claude-2  # spare\n")
    assert read_accounts(str(accounts)) == ["/home/a/.claude-1", "/home/a/.claude-2"]


def test_a_turn_returns_the_structured_output_as_the_tool_call(tmp_path, state, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-leak")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "must-not-leak")
    plan(state, {"mode": "student", "steps": 3})
    teacher = client(tmp_path, state)
    try:
        checked = teacher.preflight()
        conversation = ClaudeCodeConversation(teacher_cfg(), "episode", "the frozen prompt")
        data, errors = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert checked["transport"] == "claude_code" and checked["auth_method"] == "claude.ai" and not errors
    call = conversation.add_output(data["output"])
    arguments = json.loads(call["arguments"])
    assert call["name"] == "robodojo_execute" and arguments["request_id"] == "r1" and arguments["steps"] == 3
    assert data["usage"]["input_tokens"] == 1200 and data["usage"]["input_tokens_details"]["cached_tokens"] == 600
    assert data["claude_code"]["model"] == "claude-opus-5-5" and data["claude_code"]["rate_limit"]["status"] == "allowed"
    sent = requests(state)[0]
    argv = sent["argv"]
    assert argv[argv.index("--system-prompt") + 1] == "the frozen prompt"
    assert json.loads(argv[argv.index("--json-schema") + 1]) == response_schema()
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--effort") + 1] == "xhigh"
    assert "--strict-mcp-config" in argv and "--session-id" in argv
    assert "ANTHROPIC_API_KEY" not in sent["env"] and "CLAUDE_CODE_OAUTH_TOKEN" not in sent["env"]
    assert sent["home"] == str(tmp_path / "login-a")
    assert [b["type"] for b in sent["content"]] == ["text", "text", "image"]
    assert sent["content"][0]["text"] == CC_FIRST_INTRO and json.loads(sent["content"][1]["text"]) == PACKET


def test_an_exhausted_login_hands_the_same_session_to_the_next(tmp_path, state):
    a, b = str(tmp_path / "login-a"), str(tmp_path / "login-b")
    plan(state, {"mode": "student", "steps": 3}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, state, accounts=[a, b])
    try:
        conversation = ClaudeCodeConversation(teacher_cfg(), "ep", "p")
        teacher.create(first_body(conversation))
        conversation.add_output([])
        (state / "limited").write_text(a)  # login a reaches its limit before the second packet
        conversation.add_packet(json.dumps({**PACKET, "request_id": "r2", "decision": 1}), [IMAGE])
        data, errors = teacher.create(conversation.body())
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["request_id"] == "r2"
    assert data["claude_code"]["account"] == 1 and errors[0]["code"] == "usage_limit"
    switch = data["claude_code"]["switches"][0]
    assert switch["session_carried"] is True and switch["code"] == "usage_limit"
    last = requests(state)[-1]
    assert last["home"] == b and "--resume" in last["argv"]
    assert last["argv"][last["argv"].index("--resume") + 1] == teacher.session_id


def test_every_login_exhausted_is_a_refusal_the_evaluator_excuses(tmp_path, state):
    a, b = str(tmp_path / "login-a"), str(tmp_path / "login-b")
    plan(state, {"limit": True})
    teacher = client(tmp_path, state, accounts=[a, b])
    with pytest.raises(TeacherFatal) as caught:
        try:
            teacher.create(first_body(ClaudeCodeConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    error = caught.value.errors[-1]
    assert error["type"] == "insufficient_quota" and error["status"] == 429
    from oeh_eval import runtime_config
    assert runtime_config.provider_refusal({"provider_error": error})


def test_only_structured_fields_make_a_refusal(tmp_path, state):
    """A failed turn whose text merely mentions a limit, after an earlier turn's rejected rate-limit event, is a retry:
    no status, no rejected event in this turn, and the login still signed in."""
    a, b = str(tmp_path / "login-a"), str(tmp_path / "login-b")
    plan(state, {"limit": True}, {"error_text": "API Error: rate limit while streaming"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, state, accounts=[a, b], max_attempts=3)
    try:
        conversation = ClaudeCodeConversation(teacher_cfg(), "ep", "p")
        data, errors = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert [e["code"] for e in errors] == ["usage_limit", None]  # login a's 429, then login b's text-only failure
    assert errors[1]["retry"] is True and data["claude_code"]["account"] == 1
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    plan(state, {"error_text": "Invalid API key"}, signed_out=[a])
    (state / "turns").unlink()
    teacher = client(tmp_path, state, accounts=[a])
    with pytest.raises(TeacherFatal) as caught:  # no status, and auth status says signed out: a refusal
        try:
            teacher.create(first_body(ClaudeCodeConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    assert caught.value.errors[-1]["type"] == "authentication_error"


def test_a_crashed_process_is_resumed_and_a_wrong_model_is_not_accepted(tmp_path, state):
    plan(state, {"crash": True}, {"mode": "student", "steps": 4})
    teacher = client(tmp_path, state)
    try:
        conversation = ClaudeCodeConversation(teacher_cfg(), "ep", "p")
        data, errors = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 4 and teacher.launches == 2
    assert errors and errors[0]["retry"] is True
    plan(state, {"model": "claude-haiku-4-5"})
    (state / "turns").unlink()
    teacher = client(tmp_path, state)
    with pytest.raises(TeacherUnavailable, match="not the frozen claude-opus-5-5"):
        try:
            teacher.create(first_body(ClaudeCodeConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()


def test_a_signed_out_login_hands_over_at_preflight_and_none_left_is_fatal(tmp_path, state):
    a, b = str(tmp_path / "login-a"), str(tmp_path / "login-b")
    plan(state, {"mode": "student"}, signed_out=[a])
    teacher = client(tmp_path, state, accounts=[a, b])
    try:
        assert teacher.preflight()["account"] == 1
    finally:
        teacher.close()
    plan(state, {"mode": "student"}, signed_out=[a, b])
    teacher = client(tmp_path, state, accounts=[a, b])
    with pytest.raises(TeacherFatal):
        try:
            teacher.preflight()
        finally:
            teacher.close()


def test_a_long_lived_token_in_the_login_directory_reaches_the_child_and_nothing_else(tmp_path, state):
    a, b = tmp_path / "login-a", tmp_path / "login-b"
    b.mkdir()
    token = b / "oauth-token"
    token.write_text("sk-ant-oat01-must-not-leak\n")
    token.chmod(0o600)
    plan(state, {"mode": "student", "steps": 3}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, state, accounts=[str(a), str(b)])
    try:
        teacher.preflight()
        conversation = ClaudeCodeConversation(teacher_cfg(), "ep", "p")
        teacher.create(first_body(conversation))
        conversation.add_output([])
        (state / "limited").write_text(str(a))
        conversation.add_packet(json.dumps({**PACKET, "request_id": "r2", "decision": 1}), [IMAGE])
        teacher.create(conversation.body())
    finally:
        teacher.close()
    sent = requests(state)
    assert sent[0]["home"] == str(a) and "CLAUDE_CODE_OAUTH_TOKEN" not in sent[0]["env"]
    assert sent[-1]["home"] == str(b) and "CLAUDE_CODE_OAUTH_TOKEN" in sent[-1]["env"]
    assert "must-not-leak" not in (state / "requests.jsonl").read_text()

    token.chmod(0o644)  # readable by others: refused before any turn, without echoing the token
    teacher = client(tmp_path, state, accounts=[str(a), str(b)])
    with pytest.raises(TeacherFatal, match="chmod 600") as caught:
        try:
            teacher.preflight()
        finally:
            teacher.close()
    assert "must-not-leak" not in str(caught.value)


def test_an_answer_without_structured_output_is_no_call(tmp_path, state):
    plan(state, {"text": "thinking out loud"})
    teacher = client(tmp_path, state)
    try:
        conversation = ClaudeCodeConversation(teacher_cfg(), "ep", "p")
        data, _ = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert conversation.add_output(data["output"]) is None and conversation.pending == []


kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


@kernel
async def test_a_claude_code_teacher_runs_the_review_episode(config, observation, tmp_path, state, monkeypatch):
    from oeh_policy import teacher as teacher_module
    from oeh_policy.evidence import validate_attempt
    from oeh_policy.runtime import Runtime
    from test_review_mode import ChunkBackend, run_decisions

    plan(state, {"mode": "student", "steps": 3}, {"mode": "student", "steps": 2})
    accounts = tmp_path / "secrets" / "claude-accounts.txt"
    accounts.parent.mkdir()
    accounts.write_text(str(tmp_path / "login-a") + "\n")
    real = teacher_module.make_client

    def make_client(cfg, runtime):  # the stand-in CLI in place of `claude`
        directory = runtime.output / "teacher"
        directory.mkdir(parents=True, exist_ok=True)
        return ClaudeCodeClient(cfg, workdir=directory, prompt=teacher_module.prompt_text(),
                                argv_prefix=[sys.executable, str(FAKE), str(state)])
    monkeypatch.setattr(teacher_module, "make_client", make_client)
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects",
        "teacher": {"api": "claude_code", "model": "claude-opus-5-5", "reasoning_effort": "high",
                    "claude_accounts_file": str(accounts), "request_timeout_s": 10, "max_attempts": 1,
                    "retry_delays_s": [0]}})
    runtime = Runtime(config, ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
    assert real is not make_client and [len(rows) for rows in got] == [3, 2]
    calls = [e["payload"] for e in runtime.events if e["kind"] == "model_call"
             and e["payload"]["model_id"] != "synthetic-vla"]
    assert len(calls) == 2 and all(c["method"] == "teacher_claude_code" for c in calls)
    outputs = sorted((Path(config["output"]) / "teacher").glob("call-*-output.json"))
    assert json.loads(outputs[0].read_text())["claude_code"]["account"] == 0
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


@kernel
async def test_a_claude_code_teacher_runs_the_on_stall_schedule(config, observation, tmp_path, state, monkeypatch):
    """OEH hybrid v4 with Claude: the schedule and the transport are separate settings, so the on_stall teacher is the
    same code whichever model answers; the frozen prompt carries the on_stall addendum to `claude -p` too."""
    from oeh_policy import teacher as teacher_module
    from oeh_policy.runtime import Runtime
    from test_review_mode import ON_STALL, StallingBackend, run_decisions

    plan(state, {"mode": "student", "steps": 4})
    accounts = tmp_path / "secrets" / "claude-accounts.txt"
    accounts.parent.mkdir()
    accounts.write_text(str(tmp_path / "login-a") + "\n")

    def make_client(cfg, runtime):
        directory = runtime.output / "teacher"
        directory.mkdir(parents=True, exist_ok=True)
        return ClaudeCodeClient(cfg, workdir=directory, prompt=teacher_module.prompt_text(runtime.cfg["review"]["schedule"]),
                                argv_prefix=[sys.executable, str(FAKE), str(state)])
    monkeypatch.setattr(teacher_module, "make_client", make_client)
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 8, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects", "schedule": "on_stall", "on_stall": dict(ON_STALL),
        "teacher": {"api": "claude_code", "model": "claude-opus-5-5", "reasoning_effort": "high",
                    "claude_accounts_file": str(accounts), "request_timeout_s": 10, "max_attempts": 1,
                    "retry_delays_s": [0]}})
    backend = StallingBackend(moving=2)
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 5)
    finally:
        await runtime.close()
    assert [len(rows) for rows in got] == [4] * 5
    sent = requests(state)
    packet = next(json.loads(b["text"]) for b in sent[0]["content"] if b["type"] == "text" and b["text"].startswith("{"))
    assert len(sent) == 1 and packet["takeover"]["reason"] == "stall_no_motion" and packet["native_step"] > 0
    argv = sent[0]["argv"]
    assert "OEH hybrid v4" in argv[argv.index("--system-prompt") + 1]
    handbacks = [e["payload"]["why"] for e in runtime.events if e["kind"] == "teacher_handback"]
    assert handbacks == ["teacher_accepted_full_chunk"]
