"""The review teacher over the Codex app-server: a stand-in app-server (fake_codex_app_server.py) plays Codex."""
import copy
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from oeh_policy import codex_teacher
from oeh_policy.codex_teacher import CODEX_FIRST_INTRO, CodexClient, CodexConversation, read_accounts
from oeh_policy.contracts import validate_review
from oeh_policy.review import response_schema
from oeh_policy.teacher import TeacherFatal, TeacherUnavailable

FAKE = Path(__file__).with_name("fake_codex_app_server.py")
PACKET = {"request_id": "r1", "decision": 0, "student_proposal": {"rows": 4},
          "current_eef": {arm: {"position": [0.0, 0.0, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
                          for arm in ("left", "right")}}
IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}


def teacher_cfg(**overrides):
    cfg = {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh", "request_timeout_s": 10,
           "max_attempts": 2, "retry_delays_s": [0], "codex_accounts_file": "/unused"}
    cfg.update(overrides)
    return cfg


@pytest.fixture
def fake(tmp_path, monkeypatch):
    state = tmp_path / "fake-state"
    state.mkdir()
    monkeypatch.setenv("FAKE_CODEX_STATE", str(state))

    def plan(*turns, limited=(), models=None, credits=()):
        monkeypatch.setenv("FAKE_CODEX_PLAN", json.dumps(list(turns) or [{"mode": "student", "steps": 3}]))
        monkeypatch.setenv("FAKE_CODEX_LIMITED", ",".join(limited))
        monkeypatch.setenv("FAKE_CODEX_CREDITS", ",".join(credits))
        if models:
            monkeypatch.setenv("FAKE_CODEX_MODELS", ",".join(models))
    plan()
    return state, plan


def client(tmp_path, accounts=("/acct/a",), **overrides):
    return CodexClient(teacher_cfg(**overrides), workdir=tmp_path, prompt="the frozen prompt",
                       accounts=list(accounts), argv_prefix=[sys.executable, str(FAKE)])


def first_body(conversation):
    conversation.add_packet(json.dumps(PACKET), [IMAGE], intro="first")
    return conversation.body()


def requests(state):
    return [json.loads(line) for line in (state / "requests.jsonl").read_text().splitlines()]


def test_a_turn_returns_the_decision_as_the_tool_call(fake, tmp_path):
    state, _ = fake
    teacher = client(tmp_path)
    try:
        checked = teacher.preflight()
        conversation = CodexConversation(teacher_cfg(), "episode", "the frozen prompt")
        data, errors = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert checked["model"] == "gpt-6-luna" and checked["rate_limits"]["plan"] == "pro" and not errors
    call = conversation.add_output(data["output"])
    arguments = json.loads(call["arguments"])
    assert call["name"] == "robodojo_execute" and arguments["request_id"] == "r1" and arguments["mode"] == "student"
    assert data["usage"]["input_tokens"] == 1000 and data["usage"]["input_tokens_details"]["cached_tokens"] == 600
    assert conversation.pending == [] and data["codex"]["account"] == 0
    sent = {r["method"]: r for r in requests(state)}
    start = sent["thread/start"]["params"]
    assert start["baseInstructions"] == "the frozen prompt" and start["environments"] == []
    assert start["sandbox"] == "read-only" and start["approvalPolicy"] == "never"
    turn = sent["turn/start"]["params"]
    assert turn["outputSchema"] == response_schema() and turn["effort"] == "xhigh"
    assert [item["type"] for item in turn["input"]] == ["text", "text", "image"]
    assert turn["input"][0]["text"] == CODEX_FIRST_INTRO and json.loads(turn["input"][1]["text"]) == PACKET


def test_an_exhausted_account_hands_the_same_thread_to_the_next(fake, tmp_path):
    state, plan = fake
    plan({"error": "usageLimitExceeded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert data["codex"]["account"] == 1 and data["codex"]["switches"][0]["code"] == "usageLimitExceeded"
    assert [e["code"] for e in errors] == ["usageLimitExceeded"]
    resumed = [r for r in requests(state) if r["method"] == "thread/resume"]
    assert resumed and resumed[0]["home"] == "/acct/b" and resumed[0]["params"]["threadId"] == "thread-1"
    assert resumed[0]["params"]["path"].endswith("rollout-thread-1.jsonl")


def test_every_account_exhausted_is_a_refusal_the_evaluator_excuses(fake, tmp_path):
    _, plan = fake
    plan({"error": "usageLimitExceeded"})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    with pytest.raises(TeacherFatal) as caught:
        try:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    error = caught.value.errors[-1]
    assert error["type"] == "insufficient_quota" and error["status"] == 429
    from oeh_eval import runtime_config
    assert runtime_config.provider_refusal({"provider_error": error})


def test_an_app_server_that_exits_is_retried_then_given_up_without_waiting_out_the_handshake(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_teacher, "LAUNCH_BACKOFF_S", (0, 0))
    teacher = CodexClient(teacher_cfg(), workdir=tmp_path, prompt="p", accounts=["/acct/a"],
                          argv_prefix=[sys.executable, "-c", "raise SystemExit(3)"])
    started = time.monotonic()
    with pytest.raises(TeacherUnavailable, match=r"did not start in 3 attempt\(s\).*exited"):
        try:
            teacher.preflight()
        finally:
            teacher.close()
    assert time.monotonic() - started < 15 and teacher.launches == 3


def test_a_start_that_never_answers_is_retried(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(codex_teacher, "LAUNCH_BACKOFF_S", (0, 0))
    monkeypatch.setattr(codex_teacher, "LAUNCH_TIMEOUT_S", 1)
    monkeypatch.setenv("FAKE_CODEX_INIT_HANG", "1")
    teacher = client(tmp_path)
    try:
        assert teacher.preflight()["model"] == "gpt-6-luna" and teacher.launches == 2
    finally:
        teacher.close()


def test_a_refused_login_is_fatal_with_its_status(fake, tmp_path):
    _, plan = fake
    plan({"error": "unauthorized"})
    teacher = client(tmp_path)
    with pytest.raises(TeacherFatal) as caught:
        try:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    assert caught.value.errors[-1]["status"] == 401


def test_the_preflight_moves_past_an_account_at_its_limit(fake, tmp_path):
    _, plan = fake
    plan(limited=("/acct/a",))
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        assert teacher.preflight()["account"] == 1
    finally:
        teacher.close()
    plan(limited=("/acct/a", "/acct/b"))
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    with pytest.raises(TeacherFatal):
        try:
            teacher.preflight()
        finally:
            teacher.close()


def test_at_every_plan_limit_the_login_with_credits_serves_the_episode(fake, tmp_path):
    _, plan = fake
    # The user's order: the plan windows first (b is not at its limit), the Pro login's credits only after them.
    plan(limited=("/acct/a",), credits=("/acct/a",))
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        checked = teacher.preflight()
    finally:
        teacher.close()
    assert checked["account"] == 1 and "on_credits" not in checked and checked["rate_limits"]["credits"] is None
    # Both windows full: back to a, which has credits; its turns run.
    plan(limited=("/acct/a", "/acct/b"), credits=("/acct/a",))
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        checked = teacher.preflight()
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert checked["account"] == 0 and checked["on_credits"] is True and not errors
    assert checked["rate_limits"]["reached"] == "usage_limit"
    assert checked["rate_limits"]["credits"] == {"has_credits": True, "unlimited": False, "balance": "62239.00"}
    assert [(s["from_account"], s["to_account"], s["code"]) for s in teacher.switches] == [
        (0, 1, "usageLimitExceeded"), (1, 0, "credits")]
    assert data["codex"]["account"] == 0
    # A single login at its limit with credits starts without a relaunch.
    plan(limited=("/acct/a",), credits=("/acct/a",))
    teacher = client(tmp_path)
    try:
        checked = teacher.preflight()
    finally:
        teacher.close()
    assert checked["on_credits"] is True and teacher.switches == [] and teacher.launches == 1


def test_at_its_limit_a_login_without_credits_still_hands_over(fake, tmp_path):
    _, plan = fake
    plan(limited=("/acct/a", "/acct/b"), credits=("/acct/c",))  # c has credits but is not one of this pool's logins
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    with pytest.raises(TeacherFatal, match="every codex account is at its usage limit"):
        try:
            teacher.preflight()
        finally:
            teacher.close()
    plan()
    teacher = client(tmp_path)
    try:
        checked = teacher.preflight()
    finally:
        teacher.close()
    assert "on_credits" not in checked and checked["rate_limits"]["reached"] is None  # not reached: unchanged


def test_the_preflight_refuses_a_model_codex_does_not_serve(fake, tmp_path):
    _, plan = fake
    plan(models=["gpt-5.5"])
    teacher = client(tmp_path)
    with pytest.raises(TeacherFatal) as caught:
        try:
            teacher.preflight()
        finally:
            teacher.close()
    assert caught.value.errors[-1]["code"] == "model_not_found"


def test_a_slow_turn_is_interrupted_and_retried_then_given_up(fake, tmp_path):
    state, plan = fake
    plan({"sleep": 30})
    teacher = client(tmp_path, request_timeout_s=0.5)
    with pytest.raises(TeacherUnavailable) as caught:
        try:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    assert not isinstance(caught.value, TeacherFatal)
    assert [r["method"] for r in requests(state)].count("turn/interrupt") == 2


@pytest.mark.parametrize("mode", [{"context_policy": {"policy": "reset-policy"}}, {"request_timeout_s": None}])
def test_exact_replay_drops_a_provider_failed_turn_before_resending_its_packet(fake, tmp_path, mode):
    # Isaac batch 2026-10-30: serverOverloaded after the turn's input was recorded in the thread.
    state, plan = fake
    plan({"error": "serverOverloaded"}, {"error": "serverOverloaded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, max_attempts=4, **mode)
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert [(e["code"], e["replay"], e["retry"]) for e in errors] == [("serverOverloaded", "reverted_failed_turn", True)] * 2
    sent = requests(state)
    starts = [r for r in sent if r["method"] == "turn/start"]
    reverts = [r["params"]["beforeTurnId"] for r in sent if r["method"] == "thread/revert"]
    assert len(starts) == 3 and len(reverts) == 2 and len(set(reverts)) == 2
    assert all(s["params"]["input"] == starts[0]["params"]["input"] for s in starts)


def test_exact_replay_never_resends_a_turn_whose_delivery_is_unknown(fake, tmp_path):
    state, plan = fake
    plan({"sleep": 30})
    teacher = client(tmp_path, max_attempts=4, request_timeout_s=0.5, context_policy={"policy": "reset-policy"})
    with pytest.raises(TeacherUnavailable) as caught:
        try:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
        finally:
            teacher.close()
    assert [(e["replay"], e["retry"]) for e in caught.value.errors] == [("refused_unknown_delivery", False)]
    assert [r["method"] for r in requests(state)].count("turn/start") == 1
    assert "thread/revert" not in [r["method"] for r in requests(state)]


def test_legacy_retries_are_unchanged(fake, tmp_path):
    state, plan = fake
    plan({"error": "serverOverloaded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path)
    try:
        _, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert "replay" not in errors[0] and "thread/revert" not in [r["method"] for r in requests(state)]


@pytest.mark.parametrize("failure", [
    {"error": "rateLimitExceeded"},
    {"error": {"responseTooManyFailedAttempts": {"httpStatusCode": 429}}},
    {"error": "responseTooManyFailedAttempts", "message": "exceeded retry limit, last status: 429 Too Many Requests"}])
def test_a_429_backs_off_then_retries_on_the_next_login(fake, tmp_path, failure):
    state, plan = fake
    plan(failure, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert errors[0]["throttled"] and errors[0]["retry"] and errors[0]["account"] == 0
    assert data["codex"]["account"] == 1 and data["codex"]["switches"][0]["throttled"]
    resumed = [r for r in requests(state) if r["method"] == "thread/resume"]
    assert resumed and resumed[0]["home"] == "/acct/b" and resumed[0]["params"]["threadId"] == "thread-1"


def test_a_429_on_the_only_login_retries_there_and_other_failures_never_rotate(fake, tmp_path):
    state, plan = fake
    plan({"error": "rateLimitExceeded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path)
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert errors[0]["throttled"] and data["codex"]["account"] == 0 and data["codex"]["switches"] == []
    (state / "turns").unlink()
    plan({"error": "internalServerError"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert "throttled" not in errors[0] and data["codex"]["account"] == 0 and data["codex"]["switches"] == []


@pytest.mark.parametrize("failure", [{"error": "serverOverloaded"},
                                     {"error": "other", "message": "The model is currently overloaded. Please try again later."}])
def test_a_model_at_capacity_retries_on_the_next_login(fake, tmp_path, failure):
    # sort round 2 rerun (2026-11-03): 165 calls of 6 episodes all serverOverloaded on one login while the others served
    _, plan = fake
    plan(failure, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert errors[0]["overloaded"] and "throttled" not in errors[0] and errors[0]["account"] == 0
    assert data["codex"]["account"] == 1 and data["codex"]["switches"][0]["overloaded"]


def test_a_turn_timeout_retries_on_the_next_login(fake, tmp_path):
    state, plan = fake
    plan({"sleep": 30}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"), request_timeout_s=0.5, retry_delays_s=[0])
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert errors[0]["timed_out"] and errors[0]["retry"] and errors[0]["account"] == 0
    assert data["codex"]["account"] == 1 and data["codex"]["switches"][0]["timeout"]


def test_a_429_on_the_last_login_wraps_to_the_first(fake, tmp_path):
    _, plan = fake
    plan({"error": "rateLimitExceeded"}, {"error": "rateLimitExceeded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"), max_attempts=3)
    try:
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert [e["account"] for e in errors] == [0, 1]
    assert [(s["from_account"], s["to_account"]) for s in data["codex"]["switches"]] == [(0, 1), (1, 0)]
    assert data["codex"]["account"] == 0


@pytest.mark.parametrize("failure", [
    {"error": "contextWindowExceeded"},
    {"error": "other", "message": "Error running remote compact task: stream disconnected"}])
def test_a_full_thread_is_abandoned_and_the_packet_resent_alone_on_a_new_thread(fake, tmp_path, failure):
    # sort round 2 (2026-11-03): retries piled into one thread until contextWindowExceeded, then every decision failed
    state, plan = fake
    plan(failure, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"), max_attempts=1)
    conversation = CodexConversation(teacher_cfg(), "ep", "p")
    conversation.add_packet(json.dumps(PACKET), [IMAGE], intro="first")  # an earlier packet whose call failed
    conversation.add_packet(json.dumps({**PACKET, "request_id": "r2", "decision": 1}), [IMAGE, IMAGE])
    try:
        data, errors = teacher.create(conversation.body())
    finally:
        teacher.close()
    assert json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert len(errors) == 1 and errors[0]["thread_reset"] and errors[0]["retry"]
    assert data["codex"]["account"] == 0 and data["codex"]["switches"] == []  # the login stays
    assert len(data["codex"]["thread_resets"]) == 1
    methods = [r["method"] for r in requests(state)]
    assert methods.count("thread/start") == 2 and "thread/resume" not in methods
    sent = [r["params"]["input"] for r in requests(state) if r["method"] == "turn/start"][-1]
    texts = [item["text"] for item in sent if item["type"] == "text"]
    assert texts[0].startswith("Act as the autonomous policy agent") and len(texts) == 2
    assert json.loads(texts[1])["request_id"] == "r2" and sum(1 for item in sent if item["type"] == "image") == 2


def test_a_thread_reset_happens_once_per_call_and_never_in_exact_replay_modes(fake, tmp_path):
    state, plan = fake
    plan({"error": "contextWindowExceeded"}, {"error": "contextWindowExceeded"})
    teacher = client(tmp_path, max_attempts=1)
    try:
        with pytest.raises(TeacherUnavailable) as caught:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert [bool(e.get("thread_reset")) for e in caught.value.errors] == [True, False]
    (state / "turns").unlink()
    plan({"error": "contextWindowExceeded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, max_attempts=1, context_policy="reset-policy")
    try:
        with pytest.raises(TeacherUnavailable) as caught:
            teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert "thread_reset" not in caught.value.errors[0] and teacher.thread_resets == []


def test_a_final_message_is_passed_on_as_written_and_an_empty_one_as_no_call(fake, tmp_path):
    _, plan = fake
    plan({"text": "not json"}, {"text": ""})
    teacher = client(tmp_path)
    try:
        conversation = CodexConversation(teacher_cfg(), "ep", "p")
        data, _ = teacher.create(first_body(conversation))
        assert data["output"][0]["arguments"] == "not json"
        conversation.add_output(data["output"])
        conversation.add_error('{"error": "not JSON"}')
        data, _ = teacher.create(conversation.body())
        assert data["output"] == []
    finally:
        teacher.close()


def codex_program(tmp_path):
    program = tmp_path / "codex"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    homes = tmp_path / "homes.txt"
    homes.write_text(str(tmp_path / "login-a") + "\n")
    return {"codex_accounts_file": str(homes), "codex_program": str(program)}


def test_the_app_server_starts_with_the_policy_server_not_inside_its_first_call(fake, tmp_path, monkeypatch):
    # A start that needs its retries (here one stuck initialize) runs while the policy server loads OpenWAM, so the
    # reset that takes it no longer spends RoboDojo's 120 s call on it (TIME-1).
    monkeypatch.setattr(codex_teacher, "LAUNCH_BACKOFF_S", (0, 0))
    monkeypatch.setattr(codex_teacher, "LAUNCH_TIMEOUT_S", 1)
    monkeypatch.setenv("FAKE_CODEX_INIT_HANG", "1")
    future = codex_teacher.prestart(teacher_cfg(**codex_program(tmp_path)), "the frozen prompt")
    assert not future.done()  # the caller (Model's construction) goes on loading
    teacher, checked = future.result(timeout=20)
    try:
        assert teacher.launches == 2 and teacher.server is not None
        assert checked["prestarted"] is True and checked["start_seconds"] >= 1 and checked["model"] == "gpt-6-luna"
        first, second = checked["launches"]  # the slow start is on the record, try by try
        assert first["launch"] == 1 and first["seconds"] >= 1 and "no reply" in first["error"]
        assert second["launch"] == 2 and "error" not in second and checked["requests_seconds"] >= 0
    finally:
        codex_teacher.discard(future)  # a policy server that served no episode closes it
    assert teacher.server is None


def test_a_prestart_that_fails_reports_the_preflight_error_and_leaves_no_server(fake, tmp_path):
    _, plan = fake
    plan(models=["gpt-5"])
    future = codex_teacher.prestart(teacher_cfg(**codex_program(tmp_path)), "the frozen prompt")
    with pytest.raises(TeacherFatal, match="does not serve gpt-6-luna") as raised:
        future.result(timeout=20)
    codex_teacher.discard(future)  # nothing to close; must not raise
    failed = raised.value.codex_client  # stopped, its stderr still there for the runtime to keep
    assert failed.server is None
    failed.logs_dir = tmp_path / "attempt" / "codex-app-server"
    failed.close()
    assert [p.name for p in failed.logs_dir.iterdir()] == ["app-server-1.stderr"] and not failed.local.exists()


def test_accounts_are_paths_in_a_file_and_the_config_names_the_file(tmp_path):
    listing = tmp_path / "accounts.txt"
    listing.write_text("# logins\n/workspace/codex/a\n\n/workspace/codex/b  # second\n")
    assert read_accounts(str(listing)) == ["/workspace/codex/a", "/workspace/codex/b"]
    listing.write_text("relative/home\n")
    with pytest.raises(ValueError):
        read_accounts(str(listing))
    base = {"call_seconds": 90, "hold_reserve_s": 12, "teacher_max_wait_s": 900, "turn_seconds": 1800,
            "teacher": {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
                        "codex_accounts_file": "/workspace/oeh-campaign/codex-accounts.txt"}}
    assert validate_review(base)["teacher"]["api"] == "codex_app_server"
    missing = copy.deepcopy(base)
    del missing["teacher"]["codex_accounts_file"]
    with pytest.raises(ValueError, match="codex_accounts_file"):
        validate_review(missing)
    other = copy.deepcopy(base)
    other["teacher"]["api"] = "somewhere_else"
    with pytest.raises(ValueError, match="api must be one of"):
        validate_review(other)


@pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
async def test_the_runtime_takes_the_prestarted_app_server_and_gives_its_thread_the_attempt_dir(config, observation,
                                                                                                tmp_path, fake):
    from oeh_policy.runtime import Runtime
    from test_review_mode import ChunkBackend, run_decisions
    state, plan = fake
    plan({"mode": "student", "steps": 3})
    teacher = {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
               "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0], **codex_program(tmp_path)}
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects", "teacher": teacher})
    runtime = Runtime(config, ChunkBackend(), teacher_start=codex_teacher.prestart(teacher, "the frozen prompt"))
    try:
        await runtime.start()
        got = await run_decisions(runtime, dict(observation), 1)
    finally:
        await runtime.close()
    assert [len(rows) for rows in got] == [3]
    preflight = next(e["payload"] for e in runtime.events if e["kind"] == "teacher_preflight")
    assert preflight["prestarted"] is True and preflight["transport"] == "codex_app_server"
    (start,) = [r for r in requests(state) if r["method"] == "thread/start"]
    assert start["params"]["cwd"] == str(runtime.output / "teacher")
    assert runtime.teacher_model_client.server is None  # stopped with the episode
    assert [launch["launch"] for launch in preflight["launches"]] == [1]
    assert [p.name for p in (runtime.output / "codex-app-server").iterdir()] == ["app-server-1.stderr"]


@pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
async def test_codex_decisions_go_through_admission(config, observation, tmp_path, fake):
    from oeh_policy.evidence import validate_attempt
    from oeh_policy.runtime import Runtime
    from test_review_mode import ChunkBackend, run_decisions
    state, plan = fake
    plan({"mode": "student", "steps": 3}, {"mode": "student", "steps": 2})
    program = tmp_path / "codex"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    homes = tmp_path / "homes.txt"
    homes.write_text(str(tmp_path / "login-a") + "\n")
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects",
        "teacher": {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
                    "codex_accounts_file": str(homes), "codex_program": str(program), "request_timeout_s": 10,
                    "max_attempts": 1, "retry_delays_s": [0]}})
    runtime = Runtime(config, ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, dict(observation), 2)
    finally:
        await runtime.close()
    assert [len(rows) for rows in got] == [3, 2]
    events = [e["kind"] for e in runtime.events]
    assert events.count("teacher_packet") == 2 and events.count("usage") == 2
    calls = [e["payload"] for e in runtime.events
             if e["kind"] == "model_call" and e["payload"]["request_id"].startswith("teacher:")]
    assert len(calls) == 2 and all(c["method"] == "teacher_codex" for c in calls)
    preflight = next(e["payload"] for e in runtime.events if e["kind"] == "teacher_preflight")
    assert preflight["transport"] == "codex_app_server"
    turns = [r for r in requests(state) if r["method"] == "turn/start"]
    assert len([i for i in turns[0]["params"]["input"] if i["type"] == "image"]) == 3
    assert runtime.teacher_model_client.server is None  # the app-server is stopped with the episode
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


def test_a_handed_over_app_server_is_driven_through_the_relay_and_stops_with_it(fake, tmp_path):
    """The brain channel's adoption (TIME-1): the prestarted, preflighted app-server is served on a socket; the relay
    the lane runs in its place speaks to that same process, from the next request id, and closing the relay stops it."""
    import subprocess
    teacher = client(tmp_path)
    teacher.preflight()
    process = teacher.server.process
    adopt = teacher.hand_over(str(tmp_path / "codex.sock"))
    assert adopt["account"] == 0 and adopt["rate_limits"] == teacher.rate_limits and adopt["next_id"] == 4
    relay = subprocess.Popen(adopt["argv"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    relay.stdin.write(json.dumps({"jsonrpc": "2.0", "id": adopt["next_id"], "method": "model/list", "params": {}})
                      + "\n")
    relay.stdin.flush()
    reply = json.loads(relay.stdout.readline())
    assert reply["id"] == 4 and "gpt-6-luna" in [m.get("id") for m in reply["result"]["data"]]
    assert process.poll() is None
    relay.stdin.close()
    relay.terminate()
    relay.wait(timeout=10)
    process.wait(timeout=15)  # the app-server stops once the relay is gone
    teacher.close()
    with pytest.raises(RuntimeError, match="no idle app-server"):
        teacher.hand_over(str(tmp_path / "again.sock"))


@pytest.mark.asyncio
@pytest.mark.parametrize("compaction", ["item", "event"])
async def test_real_transport_compaction_is_gated_until_controller_recovery(fake, tmp_path, compaction):
    from unittest.mock import AsyncMock
    from oeh_policy.teacher import TeacherBrain
    from oeh_policy.task_tree_runtime import ensure_tree
    from test_task_tree_runtime import make_runtime, packet, envelope
    from test_task_tree import update, prepare
    _, plan = fake
    runtime = make_runtime(tmp_path, api="codex_app_server")
    t = ensure_tree(runtime, packet())
    update(t, prepare())
    motion = json.dumps(envelope(binding={"node_id": t.current_id, "revision": t.revision}))
    discarded = json.loads(motion)
    discarded['semmem_update'] = {'update_id': 'discarded-plan-change', 'expected_revision': t.revision,
                                  'operations': [prepare()]}
    discarded['task_binding']['revision'] += 1
    plan({"text": json.dumps(discarded), "compaction": compaction}, {"text": motion})
    teacher = client(tmp_path)
    runtime.cfg["review"]["teacher"] = teacher.cfg
    brain = TeacherBrain(runtime, client=teacher)
    async def propose(*args): runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    try:
        await brain._decide(None, packet(), [])
    finally:
        teacher.close()
    assert brain.calls == 2 and brain._propose.await_count == 1
    assert len([e for e in runtime.events if e[0] == 'context_recovery_required']) == 1
    assert len([e for e in runtime.events if e[0] == 'context_recovery_delivered']) == 1
    turns = [r for r in requests(fake[0]) if r['method'] == 'turn/start']
    assert len(turns) == 2 and 'TaskQueues' in str(turns[1]) and 'TaskTree' in str(turns[1])
    assert 'action_attempts' not in str(turns[1])
    assert t.revision == 1 and 'discarded-plan-change' not in t.state['updates']


def test_pending_image_packets_keeps_the_text_of_older_undelivered_packets_and_drops_their_images():
    # arrange, 2026-11-02: after failed turns 16-36 pending items (12-27 images) timed out on every attempt
    image = {"image_url": "data:image/png;base64,AAAA"}
    plain = CodexConversation(teacher_cfg(), "ep", "p")
    capped = CodexConversation({**teacher_cfg(), "pending_image_packets": 2}, "ep", "p")
    for conversation in (plain, capped):
        for k in range(4):
            conversation.add_packet(f"packet {k}", [image, image])
    assert plain.body()["input"] == plain.pending  # without the key: every pending input, as before
    sent = capped.body()["input"]
    texts = [item["text"] for item in sent if item["type"] == "text"]
    assert texts[:2] == ["packet 0", "packet 1"] and "4 camera image(s) of 2 earlier" in texts[2] and texts[3:] == ["packet 2", "packet 3"]
    assert sum(item["type"] == "image" for item in sent) == 4
    capped.add_output([])
    capped.add_packet("next", [image])
    assert capped.body()["input"] == capped.pending
    base = {"teacher": {"api": "codex_app_server", "model": "m", "reasoning_effort": "low", "codex_accounts_file": "/a"}}
    with pytest.raises(ValueError, match="pending_image_packets"):
        validate_review({**base, "teacher": {**base["teacher"], "pending_image_packets": 0}})


def test_a_safety_refusal_fails_the_decision_once_resets_the_thread_and_never_resends_or_rotates(fake, tmp_path):
    """misalignmentPolicyViolation (sort line, 2026-11-03): about the packet, not the login."""
    state, plan = fake
    plan({"error": "misalignmentPolicyViolation"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    try:
        conversation = CodexConversation(teacher_cfg(), "ep", "p")
        with pytest.raises(TeacherUnavailable) as caught:
            teacher.create(first_body(conversation))
        assert len(caught.value.errors) == 1
        error = caught.value.errors[0]
        assert error["misalignment"] and error["thread_reset"] and error["dropped_packet"] and not error["retry"]
        assert teacher.account == 0 and teacher.switches == [] and teacher.thread_id is None
        assert teacher.thread_resets[-1]["dropped_packet"] and teacher.thread_resets[-1]["code"] == "misalignmentPolicyViolation"
        # the next packet goes on a new thread of the same login; the refused one is not in it
        data, errors = teacher.create(first_body(conversation))
    finally:
        teacher.close()
    assert errors == [] and json.loads(data["output"][0]["arguments"])["steps"] == 2
    starts = [r for r in requests(state) if r["method"] == "thread/start"]
    assert len(starts) == 2 and all(r["home"] == "/acct/a" for r in starts)
    assert [r["method"] for r in requests(state) if r["method"] == "thread/resume"] == []


def test_the_safety_refusal_is_read_from_the_message_too():
    assert codex_teacher.misaligned({"codexErrorInfo": "misalignmentPolicyViolation"})
    assert codex_teacher.misaligned({"message": "This request was blocked by our safety systems. Reason: x"})
    assert not codex_teacher.misaligned({"codexErrorInfo": "serverOverloaded", "message": "overloaded"})
    assert not codex_teacher.misaligned(None)


def test_the_retry_state_is_set_only_while_a_retry_backs_off_and_attempts_are_accounted(fake, tmp_path):
    """2026-11-03: the runtime marks hold rows emitted during the client's retry phase; the client counts its
    turn timeouts and the longest single attempt per episode."""
    state, plan = fake
    plan({"error": "rateLimitExceeded"}, {"mode": "student", "steps": 2})
    teacher = client(tmp_path, accounts=("/acct/a", "/acct/b"))
    seen = []
    original = teacher.closed.wait
    teacher.closed.wait = lambda timeout=None: (seen.append(dict(teacher.retry_state or {})), original(0.01))[1]
    try:
        assert teacher.retry_state is None
        data, errors = teacher.create(first_body(CodexConversation(teacher_cfg(), "ep", "p")))
    finally:
        teacher.close()
    assert teacher.retry_state is None and json.loads(data["output"][0]["arguments"])["steps"] == 2
    assert len(seen) == 1 and seen[0]["attempt"] == 1 and seen[0]["why"] == "throttled" and "since" in seen[0]
    assert teacher.timeouts == 0 and teacher.max_attempt_seconds > 0
