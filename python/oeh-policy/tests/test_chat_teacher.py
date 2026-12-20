"""The review teacher over an OpenAI-compatible Chat Completions endpoint (other providers): a stand-in server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oeh_policy.chat_teacher import ChatClient, ChatConversation, chat_tool
from oeh_policy.contracts import validate_review
from oeh_policy.review import response_schema
from oeh_policy.teacher import FIRST_INTRO, TeacherFatal

KEY = "sk-chat-FIXTUREKEY-0123456789"
IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}


def packet(n):
    return {"request_id": f"r{n}", "decision": n, "student_proposal": {"rows": 4, "table": [[0.1]] * 4}}


def cfg(**overrides):
    value = {"api": "openai_chat", "model": "gemini-3-pro", "reasoning_effort": "high", "request_timeout_s": 10,
             "max_attempts": 2, "retry_delays_s": [0], "api_key_file": "/unused", "base_url": "http://x/v1",
             "prune_above_tokens": 180000, "context_images": 1,
             "prices_usd_per_million": {"input": 1.25, "cached_input": 0.3, "output": 10}}
    value.update(overrides)
    return value


class FakeChat:
    def __init__(self, replies, models=("models/gemini-3-pro",)):
        self.requests, self.replies = [], list(replies)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _json(self, status, data):
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._json(200, {"object": "list", "data": [{"id": m} for m in models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((body, self.headers.get("Authorization")))
                status, reply = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
                self._json(status, reply)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def completion(arguments, finish="tool_calls"):
    return 200, {"id": "chatcmpl-1", "choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "robodojo_execute", "arguments": json.dumps(arguments)}}]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050,
                  "prompt_tokens_details": {"cached_tokens": 600}, "completion_tokens_details": {"reasoning_tokens": 20}}}


def test_config_requires_the_endpoint():
    with pytest.raises(ValueError, match="base_url required for openai_chat"):
        validate_review({"teacher": {k: v for k, v in cfg(api_key_file="/k").items() if k != "base_url"}})
    assert validate_review({"teacher": cfg(api_key_file="/k")})["teacher"]["base_url"] == "http://x/v1"
    with pytest.raises(ValueError, match="prices_usd_per_million is required for openai_chat"):
        validate_review({"teacher": cfg(api_key_file="/k", prices_usd_per_million=None)})


def test_a_call_is_required_and_a_packet_answers_it_with_text_then_views():
    assert chat_tool()["function"]["parameters"] == response_schema()
    c = ChatConversation(cfg(), "ep", "the frozen prompt")
    c.add_packet(json.dumps(packet(0)), [IMAGE] * 3, FIRST_INTRO)
    body = c.body()
    assert body["input"][0] == {"role": "system", "content": "the frozen prompt"} and body["tool_choice"] == "required"
    assert [p["type"] for p in body["input"][1]["content"]] == ["text", "text", "image_url", "image_url", "image_url"]
    call = c.add_output([{"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "robodojo_execute", "arguments": "{\"a\":1}"}}]}])
    assert json.loads(call["arguments"]) == {"a": 1}
    c.add_packet(json.dumps(packet(1)), [IMAGE] * 3)
    assert c.items[-2]["role"] == "tool" and c.items[-2]["tool_call_id"] == "call_1"
    assert c.items[-1]["role"] == "user" and len(c.items[-1]["content"]) == 4
    c.last_input_tokens = 200000
    pruned = c.prune()
    assert pruned["views_removed"] == 3 and json.dumps(c.items).count('"type": "image_url"') == 3


def test_create_and_preflight_against_the_endpoint(tmp_path):
    api = FakeChat([(503, {"error": {"type": "server_error", "message": "busy"}}), completion({"request_id": "r0"})])
    try:
        client = ChatClient(cfg(base_url=api.url), key=KEY)
        assert client.preflight()["model"] == "gemini-3-pro"
        c = ChatConversation(cfg(), "ep", "p")
        c.add_packet(json.dumps(packet(0)), [IMAGE], FIRST_INTRO)
        data, errors = client.create(c.body())
    finally:
        api.close()
    assert errors[0]["status"] == 503 and data["usage"]["input_tokens_details"]["cached_tokens"] == 600
    sent, auth = api.requests[-1]
    assert auth == "Bearer " + KEY and sent["reasoning_effort"] == "high" and sent["tool_choice"] == "required"
    assert json.loads(c.add_output(data["output"])["arguments"]) == {"request_id": "r0"}


def test_a_refused_key_is_fatal():
    api = FakeChat([(401, {"error": {"type": "authentication_error", "message": f"bad key {KEY}"}})])
    try:
        client = ChatClient(cfg(base_url=api.url), key=KEY)
        c = ChatConversation(cfg(), "ep", "p")
        c.add_packet(json.dumps(packet(0)), [], FIRST_INTRO)
        with pytest.raises(TeacherFatal) as caught:
            client.create(c.body())
    finally:
        api.close()
    assert KEY not in json.dumps(caught.value.errors) and len(api.requests) == 1


def test_error_text_is_masked_for_every_provider_key_shape():
    from oeh_policy.teacher import mask
    for secret in ("sk-ant-api03-ABCDEF123456", "AIzaSyA1234567890abcdefghijklmnop", "Bearer eyJhbGciOiJIUzI1NiJ9.abc",
                   "api_key=0123456789abcdef0123", "hf_abcdefghijklmnopqrstu", "ghp_abcdefghijklmnopqrstuv"):
        assert mask(f"refused: {secret} (401)") == "refused: [masked] (401)"
    assert mask("rate limit for claude-opus-5-5 and gpt-6-astra") == "rate limit for claude-opus-5-5 and gpt-6-astra"
