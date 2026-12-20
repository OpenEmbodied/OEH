"""The DSH review transport without DSH: a stand-in `dsh` program plays the MCP host (it starts the bridge the generated
profile names, calls robodojo_start, then robodojo_execute with fixed arguments), so the client, the bridge and the
socket between them run as they do on a node. No model, no network."""
from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from oeh_policy import plugins
from oeh_policy.decision import transport_service
from oeh_policy.dsh_teacher import (DISABLED_ROWS, END_TEXT, DshClient, DshConversation, call_budget_s, intro,
                                    profile_patch, write_credentials)
from oeh_policy.teacher import TeacherFatal, TeacherUnavailable
from oeh_policy.review import tool_spec

DECISIONS = [{"mode": "student", "steps": 8, "reason": "first"}, {"mode": "student", "steps": 4, "reason": "second"}]

FAKE_DSH = textwrap.dedent('''\
    #!PYTHON
    """Stand-in for `dsh`: --dump-config prints the profile patch; a run plays the MCP host over the bridge."""
    import json, os, re, subprocess, sys
    from pathlib import Path
    home = Path(os.environ["DSH_HOME"]); patch = (home / "profiles/oeh-review/cordis.patch.yml").read_text()
    if "--dump-config" in sys.argv:
        sys.stdout.write(patch); sys.exit(0)
    log = open(Path(__file__).with_name("fake-host.jsonl"), "a")
    command = json.loads(re.search(r"command: (\\".*\\")", patch).group(1))
    args = json.loads(re.search(r"args: \\['-I', (\\".*\\")\\]", patch).group(1))
    env = {k: json.loads(v) for k, v in re.findall(r"^          (OEH_DSH_[A-Z_]+): (\\".*\\")$", patch, re.M)}
    server = subprocess.Popen([command, "-I", args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env={**env, "PATH": os.environ.get("PATH", "")})
    def rpc(i, method, params):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\\n")
        server.stdin.flush(); return json.loads(server.stdout.readline())["result"]
    init = rpc(1, "initialize", {"protocolVersion": "2025-06-18"})
    listed = rpc(2, "tools/list", {})
    log.write(json.dumps({"instructions": init["instructions"], "tools": listed["tools"], "task": sys.argv[-1]}) + "\\n")
    result = rpc(3, "tools/call", {"name": "robodojo_start", "arguments": {}})
    log.write(json.dumps({"result": result}) + "\\n")
    mode = Path(__file__).with_name("mode").read_text().strip() if Path(__file__).with_name("mode").exists() else ""
    import time
    if mode == "rate-limited":  # DSH's llm-retry waits out a 429 inside the same session, then the model answers
        time.sleep(1.5)
    elif mode == "silent":  # every attempt times out: no decision ever comes
        time.sleep(600)
    elif mode == "killed":
        os._exit(137)
    for k, decision in enumerate(DECISIONS):
        if os.environ.get("OEH_DSH_CAPTURE"):  # as the capture hook: the response's usage, before the tool dispatch
            with open(os.environ["OEH_DSH_CAPTURE"], "a") as capture:
                capture.write(json.dumps({"kind": "usage", "compaction": False, "stopReason": "toolUse",
                                          "input": 900 + k, "output": 40, "cacheRead": 3000 * k, "cacheWrite": 0,
                                          "totalTokens": 940 + k + 3000 * k}) + "\\n")
        result = rpc(4 + k, "tools/call", {"name": "robodojo_execute", "arguments": decision})
        log.write(json.dumps({"result": result}) + "\\n"); log.flush()
    ''').replace("DECISIONS", json.dumps(DECISIONS))


def _cfg(tmp_path):
    login = tmp_path / "logins" / "review-x"
    login.mkdir(parents=True)
    (login / "auth.json").write_text(json.dumps({"tokens": {"access_token": "a.eyJleHAiOjE3OTUwMDAwMDB9.s",
                                                            "refresh_token": "never-copied", "account_id": "acct"}}))
    accounts = tmp_path / "accounts.txt"
    accounts.write_text(f"{login}\n")
    fake = tmp_path / "dsh"
    fake.write_text(FAKE_DSH.replace("PYTHON", sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return {"api": "dsh", "model": "gpt-6-astra", "reasoning_effort": "xhigh", "codex_accounts_file": str(accounts),
            "dsh_program": str(fake), "request_timeout_s": 30}


def _packet(n):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    return json.dumps({"decision": n}), [{"image_url": f"data:image/png;base64,{png}"}]


def test_one_episode_through_the_bridge(tmp_path):
    cfg = _cfg(tmp_path)
    work = tmp_path / "teacher"
    work.mkdir()
    tool = tool_spec()
    client = DshClient(cfg, workdir=work, prompt="THE FROZEN PROMPT\n", tool=tool)
    conversation = DshConversation(cfg, "ep", "unused", tool)
    try:
        assert client.preflight()["account"] == "review-x"
        answers = []
        for n in range(2):
            conversation.add_packet(*_packet(n))
            response, errors = client.create(conversation.body())
            assert errors == []
            call = conversation.add_output(response["output"])
            answers.append(json.loads(call["arguments"]))
        assert answers == DECISIONS
    finally:
        client.close()
    lines = [json.loads(line) for line in (tmp_path / "fake-host.jsonl").read_text().splitlines()]
    head = lines[0]
    assert head["instructions"] == "THE FROZEN PROMPT\n"  # the prompt reaches DSH byte for byte
    assert [t["name"] for t in head["tools"]] == ["robodojo_start", "robodojo_execute"]
    assert head["tools"][1]["inputSchema"] == tool["parameters"] and head["tools"][1]["description"] == tool["description"]
    assert head["task"] == intro(3)
    first, second, end = (line["result"]["content"] for line in lines[1:4])
    assert first[0]["text"] == json.dumps({"decision": 0}) and first[1]["type"] == "image"
    assert second[0]["text"] == json.dumps({"decision": 1})
    assert end == [{"type": "text", "text": END_TEXT}]
    assert not (work / "dsh-home").exists()  # the episode's DSH home, credentials included, goes with the episode
    assert (work / "dsh-config.yml").read_text().startswith("# Generated by oeh_policy.dsh_teacher")


def test_credentials_never_carry_the_refresh_token(tmp_path):
    cfg = _cfg(tmp_path)
    path = tmp_path / "credentials.yaml"
    write_credentials(Path(Path(cfg["codex_accounts_file"]).read_text().strip()), path)
    record = json.loads(path.read_text())["records"]["llm-pi-ai/openai-codex"]["payload"]
    assert record["refresh"] == "not-copied" and record["access"].startswith("a.") and record["expires"] == 1795000000000
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_profile_turns_off_every_tool_and_cross_session_feature():
    text = profile_patch({"model": "m", "reasoning_effort": "xhigh"}, python="/py",
                         bridge_env={"OEH_DSH_CREDENTIALS": "/c", "OEH_DSH_SOCKET": "/s"})
    for row in DISABLED_ROWS:
        assert f"- id: {row}\n  disabled: true\n" in text
    assert "transport: auto" in text and "toolCallTimeoutMs: 3600000" in text


def test_the_row_is_a_transport():
    assert "dsh" in transport_service.names(plugins.HOST)
    assert transport_service.capabilities(plugins.HOST, "dsh")["credential"] == "codex_accounts_file"


def _first_decision(tmp_path, mode, **cfg_extra):
    cfg = {**_cfg(tmp_path), **cfg_extra}
    (tmp_path / "mode").write_text(mode)
    work = tmp_path / "teacher"
    work.mkdir()
    tool = tool_spec()
    client = DshClient(cfg, workdir=work, prompt="P\n", tool=tool)
    conversation = DshConversation(cfg, "ep", "unused", tool)
    conversation.add_packet(*_packet(0))
    return client, conversation


def test_retries_live_in_one_layer_with_v01_attempts_and_delays():
    text = profile_patch({"model": "m", "reasoning_effort": "xhigh", "max_attempts": 4, "retry_delays_s": [5, 15, 30]},
                         python="/py", bridge_env={"OEH_DSH_CREDENTIALS": "/c", "OEH_DSH_SOCKET": "/s"})
    assert "retryableCodes: [EMPTY_RESPONSE, RATE_LIMIT, SERVER, TIMEOUT, TRANSPORT, PI_AI_ERROR]" in text
    assert "mode: normal\n          maxRetries: 3" in text and "initialDelayMs: 5000" in text and "maxDelayMs: 30000" in text
    # OEH waits for the whole retry budget once and does not retry itself: 4 x 150 s + 5 + 15 + 30
    assert call_budget_s({"request_timeout_s": 150, "max_attempts": 4, "retry_delays_s": [5, 15, 30]}) == 650


def test_a_429_waited_out_inside_dsh_is_not_a_failure(tmp_path):
    client, conversation = _first_decision(tmp_path, "rate-limited")
    try:
        response, errors = client.create(conversation.body())
        assert errors == [] and json.loads(response["output"][0]["arguments"]) == DECISIONS[0]
    finally:
        client.close()


def test_a_call_that_never_answers_fails_as_v01_after_its_last_attempt(tmp_path):
    client, conversation = _first_decision(tmp_path, "silent", request_timeout_s=0.5, max_attempts=2,
                                           retry_delays_s=[0.2])
    try:
        with pytest.raises(TeacherUnavailable) as caught:
            client.create(conversation.body())
        assert not isinstance(caught.value, TeacherFatal) and "TimeoutError" == caught.value.errors[0]["type"]
    finally:
        client.proc.kill()
        client.close()


def test_a_killed_dsh_is_the_episodes_final_model_failure(tmp_path):
    client, conversation = _first_decision(tmp_path, "killed")
    try:
        with pytest.raises(TeacherFatal) as caught:
            client.create(conversation.body())
        assert caught.value.errors[0]["code"] == "dsh_exited" and caught.value.errors[0]["returncode"] == 137
    finally:
        client.close()
    assert not (tmp_path / "teacher" / "dsh-home").exists()


def test_concurrent_episodes_take_separate_home_slots_and_release_them(tmp_path):
    cfg = {**_cfg(tmp_path), "dsh_home": str(tmp_path / "run")}
    a = DshClient(cfg, workdir=tmp_path, prompt="P", tool=tool_spec())
    b = DshClient(cfg, workdir=tmp_path, prompt="P", tool=tool_spec())
    a._take_slot(); b._take_slot()
    assert (a.home.name, b.home.name) == ("0", "1")
    a.close()  # slot 0 is free again: the lane's next episode reuses the same path
    c = DshClient(cfg, workdir=tmp_path, prompt="P", tool=tool_spec())
    c._take_slot()
    assert c.home.name == "0"
    b.close(); c.close()


def test_the_shared_working_directory_is_created_empty_and_read_only(tmp_path):
    cwd = tmp_path / "shared" / "cwd"
    cfg = {**_cfg(tmp_path), "dsh_cwd": str(cwd), "dsh_home": str(tmp_path / "run")}
    work = tmp_path / "teacher"
    work.mkdir()
    client = DshClient(cfg, workdir=work, prompt="P\n", tool=tool_spec())
    conversation = DshConversation(cfg, "ep", "unused", tool_spec())
    try:
        conversation.add_packet(*_packet(0))
        client.create(conversation.body())
    finally:
        client.close()
    assert cwd.is_dir() and list(cwd.iterdir()) == [] and stat.S_IMODE(cwd.stat().st_mode) == 0o555


def test_each_call_carries_the_provider_tokens_of_the_steps_finished_since_the_last(tmp_path):
    # The evidence gate needs every call's usage with a final nonnegative total_tokens (campaign.py); DSH reports a
    # step's tokens (status step_end) only after its tool call is answered, so a call carries the steps before it.
    client = DshClient(_cfg(tmp_path), workdir=tmp_path, prompt="P", tool=tool_spec())
    assert client._usage_since_last()["total_tokens"] == 0  # no events file yet: zero, never None
    def step(n, usage):
        return json.dumps({"type": "status", "phase": "step_end", "turn": 1, "step": n, "usage": usage}) + "\n"
    with client.events.open("a") as handle:
        handle.write(step(1, {"inputTokens": 4530, "outputTokens": 23, "totalTokens": 4553}))
        handle.write('{"type":"tool_call"}\n')
        handle.write(step(2, {"inputTokens": 400, "outputTokens": 50, "totalTokens": 9450, "cacheReadTokens": 9000}))
        handle.write('{"type":"status","phase":"step_end","turn":1,"st')  # a line DSH is still writing
    usage = client._usage_since_last()
    assert usage == {"input_tokens": 4530 + 9400, "input_tokens_details": {"cached_tokens": 9000},
                     "output_tokens": 73, "output_tokens_details": {"reasoning_tokens": None},
                     "total_tokens": 4553 + 9450}
    with client.events.open("a") as handle:
        handle.write('ep":3,"usage":{"inputTokens":7,"outputTokens":1,"totalTokens":8}}\n')
    assert client._usage_since_last()["total_tokens"] == 8  # counted once, when the line is whole
    assert client._usage_since_last()["total_tokens"] == 0


def test_a_call_carries_its_own_requests_tokens_from_the_capture_and_compactions_apart(tmp_path):
    # The capture hook writes one usage line per model response before DSH dispatches the tool call; retried steps
    # (image offload, provider errors) are included, compaction requests are summed apart (strategy line, 11-19).
    client = DshClient(_cfg(tmp_path), workdir=tmp_path, prompt="P", tool=tool_spec())
    def usage(compaction, inp, read, out):
        return json.dumps({"kind": "usage", "compaction": compaction, "stopReason": "toolUse", "input": inp,
                           "output": out, "cacheRead": read, "cacheWrite": 0, "totalTokens": inp + read + out}) + "\n"
    with (tmp_path / "dsh-wire.jsonl").open("a") as handle:
        handle.write('{"kind":"request","compaction":false}\n')
        handle.write(usage(False, 4000, 120000, 500))
        handle.write(usage(True, 300, 120000, 2000))
        handle.write(usage(False, 100, 30000, 400))
    # step_end events are ignored once the capture reports usage (no double counting)
    client.events.write_text(json.dumps({"type": "status", "phase": "step_end", "usage": {"totalTokens": 9}}) + "\n")
    u = client._usage_since_last()
    assert u["total_tokens"] == 124500 + 30500 and u["input_tokens"] == 154100
    assert u["input_tokens_details"]["cached_tokens"] == 150000 and u["output_tokens"] == 900
    assert client.compaction_usage == {"requests": 1, "input_tokens": 120300, "cached_tokens": 120000,
                                       "output_tokens": 2000, "total_tokens": 122300}
    assert client._usage_since_last()["total_tokens"] == 0


def test_the_route_keeps_images_until_compaction_like_v01():
    patch = profile_patch({"model": "m", "reasoning_effort": "xhigh"}, python="/py",
                          bridge_env={"OEH_DSH_CREDENTIALS": "/c", "OEH_DSH_SOCKET": "/s"})
    assert "maxRequestImageBytes: 268435456" in patch


def test_the_capture_loader_rewrites_the_adapter_into_valid_javascript(tmp_path):
    # dsh-smoke-4-gdsh08: a "\n" in the injected code became a raw newline inside a string literal and every DSH
    # exited with "Invalid or unexpected token" before its first request. The hook only loads under Node (the node,
    # not the desktop app), so this checks the rewritten module itself: transform a stub carrying the three anchor
    # lines and let Node parse and run the result.
    import shutil, subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on PATH")
    loader = Path(__file__).resolve().parents[1] / "oeh_policy" / "dsh_capture_loader.mjs"
    stub = textwrap.dedent('''\
        function assertSuccessfulOutput(output) {
            if (output.stopReason === "error") throw new Error("x");
        }
        export function send(body, useCachedContext, entry) {
            const bodyJson = JSON.stringify(body);
            const fullBody = body;
            const requestBody = useCachedContext && entry ? buildCachedWebSocketRequestBody(entry, fullBody) : fullBody;
            assertSuccessfulOutput({ stopReason: "stop", usage: { input: 5, output: 2, cacheRead: 3, totalTokens: 10 } });
            return requestBody;
        }
        function buildCachedWebSocketRequestBody(entry, b) { return { ...b, previous_response_id: "r" }; }
        const websocketSseFallbackSessions = new Set();
        function recordWebSocketFailure(id, e) { websocketSseFallbackSessions.add(id); }
        export function fail(cacheSessionId, websocketStarted) {
            const error = new Error("WebSocket closed 1012 service restart");
            try {
                if (true) {
                    if (true) {
                                recordWebSocketFailure(cacheSessionId, error);
                                if (websocketStarted) {
                                    throw error;
                                }
                    }
                }
            } catch (e) {}
            return websocketSseFallbackSessions.has(cacheSessionId);
        }
        ''').replace("            const bodyJson", "            const bodyJson", 1)
    # the anchors carry the adapter's own indentation
    stub = stub.replace("\n    const bodyJson", "\n            const bodyJson")
    capture = tmp_path / "wire.jsonl"
    script = tmp_path / "check.mjs"
    script.write_text(textwrap.dedent(f'''\
        import {{ load }} from {json.dumps(loader.as_uri())};
        import {{ writeFileSync }} from "node:fs";
        const src = {json.dumps(stub)};
        const url = "file:///x/node_modules/@earendil-works/pi-ai/dist/api/openai-codex-responses.js";
        const r = await load(url, {{}}, async () => ({{ format: "module", source: src }}));
        writeFileSync({json.dumps(str(tmp_path / "out.mjs"))}, r.source);
        const m = await import({json.dumps((tmp_path / "out.mjs").as_uri())});
        m.send({{ input: [] }}, true, {{}});
        // a close after the stream started keeps the session on the WebSocket; one before it keeps the SSE fallback
        if (m.fail("s1", true) !== false || m.fail("s2", false) !== true) throw new Error("fallback patch");
        '''))
    run = subprocess.run([node, str(script)], capture_output=True, text=True,
                         env={"PATH": os.environ.get("PATH", ""), "OEH_DSH_CAPTURE": str(capture)})
    assert run.returncode == 0, run.stderr
    rows = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["request", "ws", "usage", "ws_closed"]
    assert "1012" in rows[3]["message"]
    assert rows[1]["delta"] is True and rows[2]["totalTokens"] == 10
