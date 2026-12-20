"""A stand-in Anthropic Messages API for the teacher tests: GET /v1/models/<id> and streamed POST /v1/messages.

Each POST answers with the next scripted reply (a function of the latest packet and the request body) as one thinking
block plus one ``robodojo_execute`` tool call, streamed as server-sent events the official SDK parses. A script entry
may also return ``{"_status": 529}`` (an error answer), ``{"_text": "..."}`` (a reply without a tool call) or
``{"_stop": "max_tokens"}``.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "sk-ant-test-FIXTUREKEY-0123456789"


def latest_packet(body: dict) -> dict | None:
    for message in reversed(body["messages"]):
        if message["role"] != "user":
            continue
        blocks = []
        for block in message["content"]:
            blocks += block.get("content") or [] if block.get("type") == "tool_result" else [block]
        for block in reversed(blocks):
            if block.get("type") == "text" and block["text"].startswith('{"'):
                data = json.loads(block["text"])
                if "student_proposal" in data:
                    return data
    return None


def _sse(handler, events):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")  # no length: the stream ends when the connection does
    handler.close_connection = True
    handler.end_headers()
    for event in events:
        handler.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
        handler.wfile.flush()


class FakeAnthropic:
    def __init__(self, script, *, delay=0.0, model_status=200, model_max_tokens=128000):
        self.script, self.delay = script, delay
        self.model_status, self.model_max_tokens = model_status, model_max_tokens
        self.requests, self.headers, self.gets = [], [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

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
                fake.gets.append(self.path)
                fake.headers.append(dict(self.headers))
                model = self.path.rsplit("/", 1)[-1]
                if fake.model_status != 200:
                    kind = {401: "authentication_error", 404: "not_found_error"}.get(fake.model_status, "api_error")
                    self._json(fake.model_status, {"type": "error", "error": {"type": kind,
                                                                             "message": f"model: {model}"}})
                    return
                self._json(200, {"id": model, "type": "model", "display_name": "Synthetic Claude",
                                 "created_at": "2026-01-01T00:00:00Z", "max_tokens": fake.model_max_tokens,
                                 "max_input_tokens": 1000000})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                fake.headers.append(dict(self.headers))
                if fake.delay:
                    time.sleep(fake.delay)
                n = len(fake.requests)
                answer = fake.script[min(n - 1, len(fake.script) - 1)](latest_packet(body), body)
                if "_status" in answer:
                    status = answer["_status"]
                    kind = {401: "authentication_error", 402: "billing_error", 429: "rate_limit_error",
                            529: "overloaded_error"}.get(status, "api_error")
                    self._json(status, {"type": "error", "error": {
                        "type": kind, "message": answer.get("_message", f"invalid x-api-key {KEY[:12]}***")}})
                    return
                usage = {"input_tokens": 400, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 600,
                         "output_tokens": 1}
                events = [{"type": "message_start", "message": {
                    "id": f"msg_{n}", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                    "stop_reason": None, "stop_sequence": None, "usage": usage}},
                    {"type": "content_block_start", "index": 0,
                     "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
                    {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "thinking_delta", "thinking": f"looking at packet {n}"}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta",
                                                                           "signature": f"sig-{n}"}},
                    {"type": "content_block_stop", "index": 0}]
                stop = answer.get("_stop", "tool_use")
                if "_text" in answer:
                    stop = answer.get("_stop", "end_turn")
                    events += [{"type": "content_block_start", "index": 1,
                                "content_block": {"type": "text", "text": ""}},
                               {"type": "content_block_delta", "index": 1,
                                "delta": {"type": "text_delta", "text": answer["_text"]}},
                               {"type": "content_block_stop", "index": 1}]
                else:
                    arguments = {k: v for k, v in answer.items() if not k.startswith("_")}
                    events += [{"type": "content_block_start", "index": 1, "content_block": {
                        "type": "tool_use", "id": f"toolu_{n}", "name": "robodojo_execute", "input": {}}},
                               {"type": "content_block_delta", "index": 1,
                                "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments)}},
                               {"type": "content_block_stop", "index": 1}]
                events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                            "usage": {"output_tokens": 50}},
                           {"type": "message_stop"}]
                _sse(self, events)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
