"""The review teacher over the Anthropic Messages API: a stand-in API (fake_anthropic_api.py) plays Claude.

The unit tests need no kernel; the last ones run a review episode on the real kernel (OEH_TEST_KERNEL) exactly like
test_review_mode.py does with a fake OpenAI teacher, so a Claude teacher and a GPT teacher go through the same path.
"""
import base64
import copy
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("anthropic")  # the transport's SDK (oeh-policy[anthropic])

from fake_anthropic_api import KEY, FakeAnthropic
from oeh_policy.anthropic_teacher import AnthropicClient, AnthropicConversation, anthropic_tool
from oeh_policy.contracts import validate_review
from oeh_policy.review import response_schema
from oeh_policy.teacher import FIRST_INTRO, TeacherFatal, TeacherUnavailable, redact

PNG = base64.b64encode(b"\x89PNG fixture bytes").decode()
IMAGE = {"type": "input_image", "image_url": "data:image/png;base64," + PNG}


def packet(n=0):
    return {"request_id": f"r{n}", "decision": n, "student_proposal": {"rows": 4, "table": [[0.1] * 3] * 4},
            "current_eef": {arm: {"position": [0.0, 0.0, 0.5], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
                            for arm in ("left", "right")}}


def teacher_cfg(**overrides):
    cfg = {"api": "anthropic_messages", "model": "claude-opus-5-5", "reasoning_effort": "xhigh",
           "request_timeout_s": 10, "max_attempts": 2, "retry_delays_s": [0], "api_key_file": "/unused",
           "prune_above_tokens": 180000, "context_images": 2,
           "prices_usd_per_million": {"input": 4, "cached_input": 0.2, "output": 20, "cache_write": 5}}
    cfg.update(overrides)
    return cfg


def decision(p, body=None):
    return {"request_id": p["request_id"], "mode": "student", "steps": 3, "reason": "aligned",
            "edit": {}, "target": {}, "assessment": {}}


def tool_output(n, arguments=None):
    return [{"type": "thinking", "thinking": "summary", "signature": f"sig-{n}"},
            {"type": "tool_use", "id": f"toolu_{n}", "name": "robodojo_execute", "input": arguments or {"n": n}}]


# -- configuration --------------------------------------------------------------------------------------------------

def test_config_takes_the_anthropic_transport_with_its_own_efforts_and_base_url(tmp_path):
    review = {"teacher": teacher_cfg(api_key_file=str(tmp_path / "anthropic.env"), reasoning_effort="max")}
    checked = validate_review(review)["teacher"]
    assert checked["base_url"] == "https://api.anthropic.com" and checked["reasoning_effort"] == "max"
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_review({"teacher": teacher_cfg(api_key_file="/k", reasoning_effort="minimal")})
    with pytest.raises(ValueError, match="api_key_file must be an absolute path"):
        validate_review({"teacher": {k: v for k, v in teacher_cfg().items() if k != "api_key_file"}})
    with pytest.raises(ValueError, match="never contain a key"):
        validate_review({"teacher": teacher_cfg(api_key_file="/k", base_url="sk-ant-123456")})
    with pytest.raises(ValueError, match="prices_usd_per_million is required for anthropic_messages"):
        validate_review({"teacher": teacher_cfg(api_key_file="/k", prices_usd_per_million=None)})


def test_only_the_provider_keys_differ_from_the_gpt_teacher_block():
    """The comparison's premise: the review timing and every shared teacher setting validate to the same values."""
    gpt = validate_review({"teacher": {"api": "codex_app_server", "model": "gpt-6-astra", "reasoning_effort": "xhigh",
                                       "codex_accounts_file": "/a"}})
    claude = validate_review({"teacher": {"api": "anthropic_messages", "model": "claude-opus-5-5",
                                          "reasoning_effort": "xhigh", "api_key_file": "/k",
                                          "prices_usd_per_million": {"input": 4, "cached_input": 0.2, "output": 20}}})
    provider = {"api", "model", "reasoning_effort", "codex_accounts_file", "api_key_file", "base_url",
                "prices_usd_per_million"}
    assert {k: v for k, v in gpt.items() if k != "teacher"} == {k: v for k, v in claude.items() if k != "teacher"}
    assert ({k: v for k, v in gpt["teacher"].items() if k not in provider}
            == {k: v for k, v in claude["teacher"].items() if k not in provider})


# -- the conversation ------------------------------------------------------------------------------------------------

def test_the_tool_is_the_gpt_tool_in_messages_form():
    tool = anthropic_tool()
    assert tool["name"] == "robodojo_execute" and tool["strict"] is True
    assert tool["input_schema"] == response_schema()


def test_packets_answer_the_previous_call_and_turns_alternate():
    c = AnthropicConversation(teacher_cfg(), "ep", "the frozen prompt")
    c.add_packet(json.dumps(packet(0)), [IMAGE] * 3, FIRST_INTRO)
    body = c.body()
    assert body["system"] == "the frozen prompt" and body["tool_choice"] == {"type": "auto",
                                                                            "disable_parallel_tool_use": True}
    first = body["input"][0]
    assert first["role"] == "user" and first["content"][0]["text"] == FIRST_INTRO
    assert [b["type"] for b in first["content"]].count("image") == 3
    assert first["content"][2]["source"] == {"type": "base64", "media_type": "image/png", "data": PNG}
    call = c.add_output(tool_output(1))
    assert json.loads(call["arguments"]) == {"n": 1} and c.pending_call == "toolu_1"
    c.add_packet(json.dumps(packet(1)), [IMAGE])
    answer = c.items[-1]
    assert answer["role"] == "user" and answer["content"][0]["type"] == "tool_result"
    assert answer["content"][0]["tool_use_id"] == "toolu_1" and c.pending_call is None
    # The model's thinking goes back unchanged.
    assert c.items[1]["content"][0] == {"type": "thinking", "thinking": "summary", "signature": "sig-1"}


def test_a_packet_after_a_failed_call_joins_the_trailing_user_turn():
    c = AnthropicConversation(teacher_cfg(), "ep", "p")
    c.add_packet(json.dumps(packet(0)), [IMAGE], FIRST_INTRO)
    c.unrecorded()
    c.add_packet(json.dumps(packet(1)), [IMAGE])  # the call for packet 0 failed: no assistant turn between
    assert [m["role"] for m in c.items] == ["user"]
    assert len(c.unrecorded()) == 1  # the merged turn is recorded again


def test_an_answer_without_the_call_is_corrected_as_a_user_turn_and_a_bad_call_as_an_error_result():
    c = AnthropicConversation(teacher_cfg(), "ep", "p")
    c.add_packet(json.dumps(packet(0)), [], FIRST_INTRO)
    assert c.add_output([{"type": "text", "text": "I think the arm should move."}]) is None
    c.add_error('{"error": "answer with exactly one robodojo_execute call"}')
    assert [m["role"] for m in c.items] == ["user", "assistant", "user"]
    c.add_output(tool_output(2))
    c.add_error('{"error": "steps out of range"}')
    result = c.items[-1]["content"][0]
    assert result["type"] == "tool_result" and result["is_error"] is True and result["tool_use_id"] == "toolu_2"
    # A refusal with no content adds no assistant turn; the correction joins the user turn.
    c.add_packet(json.dumps(packet(1)), [])
    assert c.add_output([]) is None
    c.add_error("again")
    assert [m["role"] for m in c.items][-2:] == ["assistant", "user"]


def test_a_prune_keeps_the_latest_views_and_drops_every_thinking_block_once():
    c = AnthropicConversation(teacher_cfg(context_images=2), "ep", "p")
    c.add_packet(json.dumps(packet(0)), [IMAGE] * 3, FIRST_INTRO)
    for n in range(1, 5):
        c.add_output(tool_output(n))
        c.add_packet(json.dumps(packet(n)), [IMAGE] * 3)
    assert c.prune() is None  # below the threshold
    c.last_input_tokens = 200000
    pruned = c.prune()
    assert pruned["views_removed"] == 9 and pruned["tables_removed"] == 3 and pruned["thinking_blocks_removed"] == 4
    assert pruned["trigger"] == "input_tokens" and c.prunes == 1 and c.recorded == 0
    flat = json.dumps(c.items)
    assert flat.count('"type": "image"') == 6 and '"thinking"' not in flat
    assert all(m["content"] for m in c.items)


def test_a_prune_runs_before_the_api_image_limit():
    c = AnthropicConversation(teacher_cfg(context_images=6), "ep", "p")
    c.add_packet(json.dumps(packet(0)), [IMAGE] * 3, FIRST_INTRO)
    for n in range(1, 200):
        c.add_output(tool_output(n))
        c.add_packet(json.dumps(packet(n)), [IMAGE] * 3)
    pruned = c.prune()
    assert pruned and pruned["trigger"] == "image_count"
    assert json.dumps(c.items).count('"type": "image"') == 18


def test_artifacts_hash_image_bytes_and_signatures():
    c = AnthropicConversation(teacher_cfg(), "ep", "p")
    c.add_packet(json.dumps(packet(0)), [IMAGE], FIRST_INTRO)
    c.add_output(tool_output(1))
    shown = json.dumps(redact(c.items))
    assert PNG not in shown and "sig-1" not in shown and "png_sha256" in shown


# -- the client against the stand-in API -----------------------------------------------------------------------------

def body_for(c):
    c.add_packet(json.dumps(packet(0)), [IMAGE], FIRST_INTRO)
    return c.body()


def test_create_streams_one_call_with_adaptive_thinking_and_the_frozen_effort():
    api = FakeAnthropic([decision])
    try:
        client = AnthropicClient(teacher_cfg(base_url=api.url), key=KEY)
        checked = client.preflight()
        conversation = AnthropicConversation(teacher_cfg(), "ep", "the frozen prompt")
        data, errors = client.create(body_for(conversation))
    finally:
        api.close()
    assert checked["max_tokens"] == 128000 and api.gets == ["/v1/models/claude-opus-5-5"]
    sent = api.requests[0]
    assert sent["stream"] is True and sent["model"] == "claude-opus-5-5" and sent["max_tokens"] == 128000
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": "xhigh"} and sent["system"] == "the frozen prompt"
    assert sent["tool_choice"]["type"] == "auto" and sent["tools"][0]["strict"] is True
    assert "temperature" not in sent and "budget_tokens" not in json.dumps(sent)
    # The SDK sends the key as x-api-key (1.x) or Authorization: Bearer (2.x); either way it must reach the server.
    assert all({k.lower(): v for k, v in h.items()}.get("x-api-key") == KEY or
               {k.lower(): v for k, v in h.items()}.get("authorization") == f"Bearer {KEY}" for h in api.headers)
    assert errors == [] and data["id"] == "msg_1" and data["stop"]["stop_reason"] == "tool_use"
    call = conversation.add_output(data["output"])
    assert json.loads(call["arguments"])["request_id"] == "r0"
    assert data["usage"]["input_tokens"] == 1200 and data["usage"]["input_tokens_details"]["cached_tokens"] == 600
    assert conversation.items[1]["content"][0]["signature"] == "sig-1"


def test_overload_is_retried_and_a_refused_key_or_spent_balance_is_fatal():
    api = FakeAnthropic([lambda p, b: {"_status": 529}, decision])
    try:
        client = AnthropicClient(teacher_cfg(base_url=api.url), key=KEY)
        data, errors = client.create(body_for(AnthropicConversation(teacher_cfg(), "ep", "p")))
    finally:
        api.close()
    assert len(api.requests) == 2 and errors[0]["status"] == 529 and errors[0]["retry"] is True
    for status, kind in ((401, "authentication_error"), (402, "insufficient_quota")):
        api = FakeAnthropic([lambda p, b, s=status: {"_status": s}])
        try:
            client = AnthropicClient(teacher_cfg(base_url=api.url), key=KEY)
            with pytest.raises(TeacherFatal) as caught:
                client.create(body_for(AnthropicConversation(teacher_cfg(), "ep", "p")))
        finally:
            api.close()
        assert len(api.requests) == 1 and caught.value.errors[-1]["type"] == kind
        assert KEY not in json.dumps(caught.value.errors)


def test_a_cut_off_answer_is_retried_then_reported_unavailable():
    api = FakeAnthropic([lambda p, b: {**decision(p), "_stop": "max_tokens"}])
    try:
        client = AnthropicClient(teacher_cfg(base_url=api.url), key=KEY)
        with pytest.raises(TeacherUnavailable) as caught:
            client.create(body_for(AnthropicConversation(teacher_cfg(), "ep", "p")))
    finally:
        api.close()
    assert len(api.requests) == 2 and "max_tokens" in caught.value.errors[-1]["message"]


def test_the_preflight_refuses_a_model_the_key_cannot_read():
    api = FakeAnthropic([decision], model_status=404)
    try:
        with pytest.raises(TeacherFatal) as caught:
            AnthropicClient(teacher_cfg(base_url=api.url), key=KEY).preflight()
    finally:
        api.close()
    assert caught.value.errors[-1]["status"] == 404


# -- a review episode on the real kernel -----------------------------------------------------------------------------

kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")


@kernel
async def test_a_claude_teacher_runs_the_review_episode_through_admission(config, observation, tmp_path):
    from oeh_policy.evidence import validate_attempt
    from oeh_policy.runtime import Runtime
    from test_review_mode import ChunkBackend, assessment, empty_fields, run_decisions

    def student(p, body):
        return {"request_id": p["request_id"], "mode": "student", "steps": 3, "reason": "aligned approach",
                **empty_fields(p), "assessment": assessment(first=p["decision"] == 0)}

    def edit(p, body):
        fields = empty_fields(p)
        fields["edit"]["left"]["delta_position"] = [0, 0, .01]
        return {"request_id": p["request_id"], "mode": "edit", "steps": 2, "reason": "lift a little higher",
                **fields, "assessment": assessment("failed")}

    api = FakeAnthropic([student, lambda p, b: {"_text": "no call"}, edit, student])
    key = tmp_path / "secrets" / "anthropic.env"
    key.parent.mkdir()
    key.write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects",
        "teacher": {"api": "anthropic_messages", "model": "claude-opus-5-5", "reasoning_effort": "high",
                    "api_key_file": str(key), "base_url": api.url, "request_timeout_s": 10, "max_attempts": 1,
                    "retry_delays_s": [0],
                    "prices_usd_per_million": {"input": 4, "cached_input": 0.4, "output": 20, "cache_write": 5}}})
    runtime = Runtime(config, ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 3)
    finally:
        await runtime.close()
        api.close()
    assert [len(rows) for rows in got] == [3, 2, 3]
    events = [e["kind"] for e in runtime.events]
    assert events.count("teacher_packet") == 3 and events.count("teacher_preflight") == 1
    calls = [e["payload"] for e in runtime.events if e["kind"] == "model_call" and e["payload"]["model_id"] != "synthetic-vla"]
    assert len(calls) == 4 and all(c["method"] == "teacher_anthropic" for c in calls)
    usage = [e["payload"] for e in runtime.events if e["kind"] == "usage"]
    # 400 uncached + 200 written + 600 read, 50 out: (400*4 + 200*5 + 600*0.4 + 50*20) / 1e6
    assert usage[0]["cost_usd"] == pytest.approx(3.84e-3)
    # The second request answers the first call with a tool_result and replays the thinking block.
    second = api.requests[1]["messages"]
    assert second[1]["content"][0] == {"type": "thinking", "thinking": "looking at packet 1", "signature": "sig-1"}
    assert second[2]["content"][0]["type"] == "tool_result" and second[2]["content"][0]["tool_use_id"] == "toolu_1"
    # The answer without a call came back as a correction, then the model answered it.
    third = api.requests[2]["messages"]
    assert third[-1]["role"] == "user" and "robodojo_execute" in json.dumps(third[-1]["content"])
    assert "SECRET" not in json.dumps(api.requests)
    for path in Path(config["output"]).rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path
    outputs = sorted((Path(config["output"]) / "teacher").glob("call-*-output.json"))
    assert json.loads(outputs[0].read_text())["stop"]["stop_reason"] == "tool_use"
    assert validate_attempt(Path(config["output"]))["integrity_ok"]
