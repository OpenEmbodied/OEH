"""The review teacher over DeepSeek Harness (DSH): DSH's agent loop holds the conversation; OEH holds the episode.

One headless DSH process per episode, in a fresh DSH home, so nothing of one episode reaches another (the official rule
that in-episode memory is cleared each episode). The process runs a generated profile (``profile_patch``): the model
route and effort of the frozen ``review.teacher`` block, the WebSocket delta transport (``transport: auto``), every DSH
tool and every cross-session feature off, and one stdio MCP server, ``oeh_policy.dsh_bridge_mcp``, whose instructions
are the frozen prompt byte for byte and whose two tools are ``robodojo_start`` and ``robodojo_execute`` (the runtime's
own decision tool). The bridge talks to this client over a Unix socket in the episode's teacher directory.

The client keeps ``teacher.ResponsesClient``'s contract, so ``TeacherBrain``, ``validate_teacher_response``, the retry
and invalid-answer limits and the guard are unchanged: ``create(body)`` hands the pending content (a packet, or the
error text of an invalid answer) to the bridge, which returns it as the result of the model's last tool call, and waits
up to ``request_timeout_s`` for the model's next ``robodojo_execute`` arguments, which it returns as one function call.

Credentials: the review logins are Codex logins (``codex_accounts_file``). For each episode the client writes the
login's current access token into the episode's own DSH credential file (mode 600) with no refresh token, so DSH can
never rotate a login's refresh token under the Codex app-server that shares it; the file goes with the episode's DSH
home. Nothing secret is logged.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .review import rgb_views, tool_spec

API = "dsh"
PROFILE = "oeh-review"
SERVER = "robodojo"
START_TOOL = "robodojo_start"
EXECUTE_TOOL = "robodojo_execute"
MCP_TOOL_TIMEOUT_MS = 3_600_000  # execute returns when the next packet exists: the base policy's chunk runs meanwhile
END_TEXT = ("The environment ended the episode: there are no further observation packets. Do not call "
            "robodojo_execute again; reply with one short sentence and stop.")
# The child's environment: only these are inherited.
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TZ", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy",
             "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "NODE_USE_ENV_PROXY")

# DSH rows the profile turns off, and why. Tools: the model answers with robodojo_execute and nothing else. Cross-session
# features: each episode starts with nothing from another (the rule's fresh in-episode memory).
DISABLED_ROWS = {
    "session-title-llm": "an extra model call per session",
    "agent-instructions": "reads AGENTS.md from the working and home directories into the system prompt",
    "skill": "skill store", "skill-filesystem": "skills from disk", "tool-skill": "the skill tool",
    "goal": "goal tracking", "goal-round-driver": "goal rounds", "tool-goal": "the goal tool", "command-goal": "goal command",
    "plan-mode": "the plan mode section and exit_plan_mode",
    "repeat-tool-reminder": "inserts advice after repeated identical calls; v0.1 inserts nothing",
    "tool-result-pruner": "trims every tool result over 8192 characters once compaction triggers, the current packet included (layer 1, rule 49); compaction-basic alone condenses history",
    "tool-bash": "tool", "tool-pwsh": "tool", "tool-jobs": "tool", "tool-fs": "tool", "tool-fs-search": "tool",
    "tool-todo": "tool", "tool-web": "tool", "web-search-deepseek": "tool", "tool-subagent": "tool",
    "tool-subagent-fork": "tool", "tool-subagent-control": "tool", "tool-subagent-list-agents": "tool",
    "tool-workflow": "tool", "tool-working-directory": "tool",
    "mcp-resources": "three shared resource tools that appear once any MCP server is configured",
}


def intro(views: int = 3) -> str:
    """The one user message of every episode: no task content (the task's text is in the packets)."""
    return (f"Act as the autonomous policy agent for this single simulation rollout. Call mcp__{SERVER}__{START_TOOL} "
            f"once to receive the first observation packet. Answer every packet with exactly one "
            f"mcp__{SERVER}__{EXECUTE_TOOL} call (that is the robodojo_execute call your instructions describe); the "
            f"result of the call is the next packet. Keep deciding until a result says the episode has ended. The user "
            f"authorizes sending this episode's {rgb_views(views)}, end-effector state, the base policy's proposal, the "
            f"task text and same-episode history to the model for online decisions.")


def _yaml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)  # a JSON string is a YAML string


def profile_patch(cfg: dict, *, python: str, bridge_env: dict) -> str:
    """The generated profile's patch list (cordis.patch.yml). Deterministic in its arguments: the frozen teacher block,
    the bridge's interpreter and environment. Paths are the episode's own."""
    lines = [
        "# Generated by oeh_policy.dsh_teacher.profile_patch: the review teacher of one episode. Do not edit.",
        "- id: credentials", "  disabled: false", "  config:",
        f"    path: {_yaml_str(bridge_env['OEH_DSH_CREDENTIALS'])}", "    watch: false",
        "- id: llm-pi-ai", "  config:", "    providers:", "      openai-codex:",
        "        transport: auto  # WebSocket deltas: no step re-sends the history's images",
        # v0.1 kept every image until its token-based compaction: Codex holds the thread's images server-side and has no
        # image byte bound (store_laptop, 80 calls without compaction, needs ~76 MiB). pi-ai's default 20 MiB bound
        # makes DSH drop the oldest image at every later step, rewriting history: the WebSocket delta and the provider
        # cache end there (dsh-smoke-3). 64 MiB still dropped in 3 of 12 layer-1 episodes. Plan v1 rule 52: 256 MiB,
        # i.e. off; only compaction limits the history.
"        maxRequestImageBytes: 268435456  # 256 MiB (rule 52): compaction, not the image bound, limits the history",
        "        retryPolicy:  # v0.1's attempts (review.teacher.max_attempts) and delays, in the one layer that retries",
        "          mode: normal",
        f"          maxRetries: {max(int(cfg.get('max_attempts', 4)) - 1, 0)}",
        # v0.1 retries every non-HTTP failure (connection, timeout, runtime error) and stops only on auth, quota and
        # bad-request answers. DSH files a server-side WebSocket close ("WebSocket closed 1012", restart) under the
        # catch-all PI_AI_ERROR, which its default list leaves out, so the turn died on the first close (smoke gdsh09b).
        # AUTH, QUOTA_EXCEEDED, INVALID_REQUEST and CONTEXT_WINDOW_EXCEEDED stay out, as in v0.1.
        "          retryableCodes: [EMPTY_RESPONSE, RATE_LIMIT, SERVER, TIMEOUT, TRANSPORT, PI_AI_ERROR]",
        "          backoff:",
        f"            initialDelayMs: {int(1000 * (cfg.get('retry_delays_s') or [5])[0])}",
        f"            maxDelayMs: {int(1000 * max(cfg.get('retry_delays_s') or [5]))}", "            jitterRatio: 0",
        "- id: system-prompt", "  config:",  # no DSH identity/persona lines, no runtime-context snapshots
        "    includeHarnessIdentity: false", "    includeRuntimeContext: false", "    personaPrefix: ''",
        "- id: agent-default-model", "  config:", "    provider: openai-codex",
        f"    model: {_yaml_str(cfg['model'])}", f"    reasoningEffort: {_yaml_str(cfg['reasoning_effort'])}",
        "- insert:", f"    - id: mcp-{SERVER}", "      name: '@deepseek-ai/dsh-mcp-client'", "      config:",
        f"        serverName: {SERVER}", "        transport: stdio", f"        command: {_yaml_str(python)}",
        f"        args: ['-I', {_yaml_str(str(Path(__file__).with_name('dsh_bridge_mcp.py')))}]", "        env:",
        *[f"          {key}: {_yaml_str(value)}" for key, value in sorted(bridge_env.items())],
        f"        toolCallTimeoutMs: {MCP_TOOL_TIMEOUT_MS}", "        failOnStartupError: true",
    ]
    for row in sorted(DISABLED_ROWS):
        lines += [f"- id: {row}", "  disabled: true"]
    return "\n".join(lines) + "\n"


def call_budget_s(cfg: dict) -> float:
    """How long one decision may take, end to end: v0.1's attempts each up to request_timeout_s plus the delays between
    them. DSH retries inside (retryPolicy, the only retrying layer); OEH only bounds the whole and then fails the call
    the way v0.1 fails it after its last attempt (TeacherUnavailable)."""
    attempts = int(cfg.get("max_attempts", 4))
    delays = list(cfg.get("retry_delays_s") or [5])
    waits = [delays[min(k, len(delays) - 1)] for k in range(attempts - 1)]
    return attempts * float(cfg["request_timeout_s"]) + sum(waits)


def _jwt_exp(token: str) -> int | None:
    try:
        part = token.split(".")[1]
        return int(json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))["exp"]) * 1000
    except (IndexError, ValueError, KeyError, TypeError):
        return None


def write_credentials(login: Path, path: Path):
    """The episode's DSH credential file from one Codex login directory (its auth.json): access token, account, expiry;
    the refresh token is never copied. Mode 600."""
    auth = json.loads((login / "auth.json").read_text(encoding="utf-8"))
    tokens = auth.get("tokens") or {}
    access, account = tokens.get("access_token"), tokens.get("account_id")
    if not access:
        raise ValueError(f"{login}: no access token")
    record = {"version": 1, "records": {"llm-pi-ai/openai-codex": {"kind": "grant", "payload": {
        "type": "oauth", "access": access, "refresh": "not-copied", "expires": _jwt_exp(access) or 0,
        "accountId": account}}}}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(record, handle)  # JSON is YAML


class DshConversation:
    """What ``TeacherBrain`` keeps per episode for this transport: the content of the next tool result (DSH holds the
    history). ``items`` is the input/output log the call artifacts record; nothing is pruned here."""

    def __init__(self, cfg: dict, episode_id: str, prompt: str, tool: dict | None = None, views: int = 3):
        self.cfg = cfg
        self.tool = tool if tool is not None else tool_spec()
        self.views = views
        self.items: list = []
        self.pending: list = []
        self.cache_key = f"oeh-review-{episode_id}"
        self.pending_call: str | None = None
        self.last_input_tokens = 0
        self.prunes = 0
        self.recorded = 0

    def body(self) -> dict:
        return {"model": self.cfg["model"], "input": list(self.pending), "transport": API,
                "reasoning": {"effort": self.cfg["reasoning_effort"]}, "prompt_cache_key": self.cache_key,
                "tools": [self.tool]}

    def _add(self, content: list):
        self.pending.extend(content)
        self.items.extend(content)

    def add_packet(self, text: str, images: list[dict], intro: str | None = None):
        blocks = [{"type": "text", "text": text}]
        for image in images:
            prefix, _, data = image["image_url"].partition(",")
            media = prefix[len("data:"):].split(";", 1)[0] or "image/png"
            blocks.append({"type": "image", "mimeType": media, "data": data})  # MCP image content
        self._add(blocks)

    def add_error(self, text: str):
        self._add([{"type": "text", "text": text}])

    def add_output(self, output: list) -> dict | None:
        call = None
        for item in output:
            self.items.append(item)
            if item.get("type") == "function_call":
                call = item
        self.pending = []
        return call

    def unrecorded(self) -> list:
        items, self.recorded = self.items[self.recorded:], len(self.items)
        return items

    def prune(self) -> dict | None:
        return None


class _Bridge:
    """The Unix socket the episode's MCP bridge connects to. One request line at a time from the bridge
    ({"op": "start"} or {"op": "execute", "arguments": {...}}), one reply line from here ({"content": [...]})."""

    def __init__(self, path: Path):
        self.path = path
        self.calls: queue.Queue = queue.Queue()  # ("start" | "execute", arguments, reply function)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(4)
        self.open = 0
        self.count = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        # DSH may start the MCP server more than once (a discovery probe, then the session's server), so every
        # connection is served; the bridge counts as closed only when no connection is left.
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with self.count:
                self.open += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        reader = conn.makefile("r", encoding="utf-8")
        lock = threading.Lock()

        def reply(content: list):
            with lock:
                conn.sendall((json.dumps({"content": content}) + "\n").encode())

        try:
            for line in reader:
                message = json.loads(line)
                self.calls.put((message.get("op"), message.get("arguments") or {}, reply))
        except (OSError, ValueError):
            pass
        with self.count:
            self.open -= 1
            last = self.open == 0
        if last:
            self.calls.put(("__closed__", {}, None))

    def close(self):
        try:
            self.server.close()
        finally:
            self.path.unlink(missing_ok=True)


class DshClient:
    """One episode's DSH process (``teacher.ResponsesClient``'s contract: ``preflight``, ``create``, ``close``)."""

    def __init__(self, cfg: dict, *, workdir: Path, prompt: str, tool: dict, views: int = 3):
        self.cfg = cfg
        self.workdir = workdir
        self.prompt = prompt
        self.tool = tool
        self.views = views
        self.closed = threading.Event()
        # Fixed paths, so no model-visible text names the episode (rule 47): DSH's working directory is one shared
        # empty directory, its home one directory per lane, emptied before and after every episode. The home holds
        # the episode's credential file, so it is never under the evidence tree.
        self.home_root = Path(cfg["dsh_home"]) if cfg.get("dsh_home") else None
        self.home = workdir / "dsh-home"  # without dsh_home (tests): inside the episode's teacher directory
        self.slot_lock = None
        self.cwd = Path(cfg.get("dsh_cwd") or workdir)
        self.proc: subprocess.Popen | None = None
        self.bridge: _Bridge | None = None
        self.reply = None  # the reply function of the model's last tool call, answered by the next create()
        self.account: str | None = None
        self.started_session = False
        self.events = workdir / "dsh-events.jsonl"
        self.usage_offset = 0  # bytes of dsh-events.jsonl already accounted into a returned call's usage
        self.wire_offset = 0  # the same for dsh-wire.jsonl (the capture hook's per-response usage lines)
        self.wire_seen_usage = False
        self.compaction_usage = {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                                 "total_tokens": 0}

    # ---------------------------------------------------------------- start
    def _logins(self) -> list[Path]:
        lines = Path(self.cfg["codex_accounts_file"]).read_text(encoding="utf-8").splitlines()
        return [Path(line.split("#", 1)[0].strip()) for line in lines if line.split("#", 1)[0].strip()]

    def _take_slot(self):
        """With dsh_home, the episode's DSH home is <dsh_home>/<n>: the lowest slot no running episode holds (an flock
        held until close), so concurrent lanes never share a home and a lane's sequential episodes reuse one path."""
        import fcntl
        self.home_root.mkdir(parents=True, exist_ok=True)
        for n in range(64):
            handle = open(self.home_root / f"{n}.lock", "a+")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                continue
            self.slot_lock = handle
            self.home = self.home_root / str(n)
            return
        raise RuntimeError(f"no free DSH home slot under {self.home_root}")

    def _start(self):
        if self.home_root is not None and self.slot_lock is None:
            self._take_slot()
        if not self.cwd.exists():  # the shared empty working directory (rule 47): made once, read-only
            self.cwd.mkdir(parents=True, exist_ok=True)
            if self.cwd != self.workdir:
                self.cwd.chmod(0o555)
        if self.home.exists() and any(self.home.iterdir()):
            leftover = sorted(p.name for p in self.home.iterdir())
            (self.workdir / "dsh-home-cleared.json").write_text(json.dumps({"home": str(self.home),
                                                                             "entries": leftover}))
            shutil.rmtree(self.home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.home.chmod(0o700)
        (self.home / "profiles" / PROFILE).mkdir(parents=True)
        login = self._logins()[0]
        self.account = login.name
        credentials = self.home / "credentials.yaml"
        write_credentials(login, credentials)
        (self.home / "prompt.md").write_text(self.prompt, encoding="utf-8")
        (self.home / "tool.json").write_text(json.dumps(self.tool), encoding="utf-8")
        sock = Path(f"/tmp/oeh-dsh-{os.getpid()}-{id(self)}.sock")  # a Unix socket path is short; /tmp is the node's
        self.bridge = _Bridge(sock)
        env = {"OEH_DSH_SOCKET": str(sock), "OEH_DSH_PROMPT": str(self.home / "prompt.md"),
               "OEH_DSH_TOOL": str(self.home / "tool.json"), "OEH_DSH_CREDENTIALS": str(credentials)}
        profile = self.home / "profiles" / PROFILE
        (profile / "package.json").write_text(json.dumps({"name": f"dsh-profile-{PROFILE}", "private": True,
            "dependencies": {}, "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-headless"]}}},
            indent=2), encoding="utf-8")
        (profile / "cordis.patch.yml").write_text(profile_patch(self.cfg, python=sys.executable, bridge_env=env),
                                                  encoding="utf-8")
        child = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        (self.home / "tmp").mkdir(exist_ok=True)
        child.update(DSH_HOME=str(self.home), HOME=str(self.home), TMPDIR=str(self.home / "tmp"))
        # record-only wire capture (dsh_capture_hook.mjs): what the model receives each request, no headers
        child.update(NODE_OPTIONS=f"--import {Path(__file__).with_name('dsh_capture_hook.mjs').as_uri()}",
                     OEH_DSH_CAPTURE=str(self.workdir / "dsh-wire.jsonl"))
        program = self.cfg.get("dsh_program", "dsh")
        self._dump_config(program, child)
        self.proc = subprocess.Popen([program, PROFILE, "--json", intro(self.views)], cwd=self.cwd, env=child,
                                     stdin=subprocess.DEVNULL, stdout=self.events.open("ab"),
                                     stderr=(self.workdir / "dsh-stderr.log").open("ab"))

    def _dump_config(self, program: str, env: dict):
        """The composed profile, before start, kept beside the episode's teacher records (the configuration check)."""
        out = subprocess.run([program, "--profile", PROFILE, "--dump-config"], cwd=self.cwd, env=env,
                             capture_output=True, timeout=120)
        (self.workdir / "dsh-config.yml").write_bytes(out.stdout)
        if out.returncode != 0:
            raise RuntimeError(f"dsh --dump-config failed ({out.returncode}): {out.stderr.decode()[-400:]}")

    def preflight(self) -> dict:
        logins = self._logins()
        if not logins or not (logins[0] / "auth.json").exists():
            from .teacher import TeacherFatal
            raise TeacherFatal("no codex login with an auth.json for the dsh transport", [])
        return {"model": self.cfg["model"], "transport": API, "account": logins[0].name, "accounts": len(logins)}

    # ---------------------------------------------------------------- turns
    def _next_call(self, deadline: float):
        while True:
            if self.closed.is_set():
                raise RuntimeError("teacher client closed during a turn")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"dsh exited during a turn (code {self.proc.returncode})")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no robodojo_execute call in {call_budget_s(self.cfg):g} s (the whole retry budget)")
            try:
                op, arguments, reply = self.bridge.calls.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if op == "__closed__":  # a server DSH closed (its discovery probe, or the last one before exit):
                continue  # a dead process is caught by poll() above, a silent one by the deadline
            return op, arguments, reply

    def create(self, body: dict) -> tuple[dict, list[dict]]:
        """Hand the pending content to the model as the result of its last call (``robodojo_start`` for the first
        packet) and return its next ``robodojo_execute`` arguments as one function call. Rate limits, timeouts and
        transport errors of the model request are retried inside DSH (the profile's retryPolicy: v0.1's attempts and
        delays); this layer does not retry, so the two never multiply. When the whole budget (call_budget_s) passes
        without a decision, the call fails as v0.1's does after its last attempt (TeacherUnavailable). When the DSH
        process exits, the episode's conversation is gone: TeacherFatal, the episode's final model-call failure
        (rule 39), never a silent hand-back to the base policy."""
        from .teacher import TeacherFatal, TeacherUnavailable, mask
        started = time.monotonic()
        try:
            if self.proc is None:
                self._start()
            deadline = time.monotonic() + call_budget_s(self.cfg)
            if self.reply is None:  # the first packet answers the model's robodojo_start
                op, _, self.reply = self._next_call(time.monotonic() + 300)
                if op != "start":
                    raise RuntimeError(f"the model called {op} before {START_TOOL}")
            self._record_packet(body["input"])
            self.reply(body["input"])
            self.reply = None
            while True:
                op, arguments, reply = self._next_call(deadline)
                if op == "execute":
                    self.reply = reply
                    break
                reply([{"type": "text", "text": f"{START_TOOL} was already called; answer the current packet with "
                                                 f"{EXECUTE_TOOL}."}])
        except (OSError, RuntimeError, TimeoutError) as exc:
            error = {"status": None, "type": type(exc).__name__, "message": mask(exc)[:400], "attempt": 1,
                     "seconds": round(time.monotonic() - started, 3), "account": self.account, "retry": False,
                     "fatal": False}
            if self.proc is not None and self.proc.poll() is not None:
                # The episode's DSH process (its session and history) is gone: no later call can continue this
                # conversation, so this is the model call's final failure (rule 39), never a fallback to the base policy.
                error.update(fatal=True, code="dsh_exited", returncode=self.proc.returncode)
                raise TeacherFatal(f"dsh exited mid-episode: {error['message']}", [error]) from None
            raise TeacherUnavailable(f"dsh teacher unavailable: {error['message']}", [error]) from None
        self.started_session = True
        call_id = f"dsh-{time.time_ns()}"
        return {"id": call_id, "status": "completed",
                "output": [{"type": "function_call", "call_id": call_id, "name": EXECUTE_TOOL,
                            "arguments": json.dumps(arguments)}],
                "usage": self._usage_since_last(),
                "dsh": {"account": self.account, "seconds": round(time.monotonic() - started, 3),
                        "compaction_usage_episode": dict(self.compaction_usage)}}, []

    def _usage_since_last(self) -> dict:
        """Provider-reported tokens of this call, in the Responses usage shape (input includes cache reads).
        The capture hook appends one ``usage`` line per model response to dsh-wire.jsonl as the response completes,
        before DSH dispatches its tool call, so a call's own request is in the file when its decision arrives. Decision
        requests (and their retries) go into the call's usage; compaction requests are summed apart into
        ``self.compaction_usage`` (reported in the call's ``dsh`` record and the episode's checks), never mixed in.
        Without the capture (DSH not on Node, e.g. the desktop app's Electron) it falls back to DSH's step_end events,
        which omit a step whose first attempt failed."""
        wire = self.workdir / "dsh-wire.jsonl"
        inp = cached = out = total = 0
        rows = self._read_new(wire, "wire_offset")
        usage_rows = [r for r in rows if r.get("kind") == "usage"]
        if usage_rows or self.wire_seen_usage:
            self.wire_seen_usage = True
            for r in usage_rows:
                read = int(r.get("cacheRead") or 0)
                if r.get("compaction"):
                    c = self.compaction_usage
                    c["requests"] += 1
                    c["input_tokens"] += int(r.get("input") or 0) + read
                    c["cached_tokens"] += read
                    c["output_tokens"] += int(r.get("output") or 0)
                    c["total_tokens"] += int(r.get("totalTokens") or 0)
                    continue
                inp += int(r.get("input") or 0) + read
                cached += read
                out += int(r.get("output") or 0)
                total += int(r.get("totalTokens") or 0)
            self._read_new(self.events, "usage_offset")  # keep the fallback's offset current
        else:
            for event in self._read_new(self.events, "usage_offset"):
                u = event.get("usage") if event.get("phase") == "step_end" else None
                if isinstance(u, dict):
                    read = int(u.get("cacheReadTokens") or 0)
                    inp += int(u.get("inputTokens") or 0) + read
                    cached += read
                    out += int(u.get("outputTokens") or 0)
                    total += int(u.get("totalTokens") or 0)
        return {"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached}, "output_tokens": out,
                "output_tokens_details": {"reasoning_tokens": None}, "total_tokens": total}

    def _read_new(self, path: Path, offset_attr: str) -> list[dict]:
        """The whole JSON lines appended to ``path`` since the last read (a partial last line waits for next time)."""
        try:
            with path.open("rb") as handle:
                handle.seek(getattr(self, offset_attr))
                data = handle.read()
        except OSError:
            return []
        end = data.rfind(b"\n") + 1
        setattr(self, offset_attr, getattr(self, offset_attr) + end)
        rows = []
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def _record_packet(self, content: list):
        """What OEH hands DSH for this step (text, image hashes): the reference the wire capture is checked against."""
        import base64, hashlib
        text = "".join(c.get("text", "") for c in content if c.get("type") == "text")
        images = [hashlib.sha256(base64.b64decode(c["data"])).hexdigest() for c in content if c.get("type") == "image"]
        with (self.workdir / "dsh-packets.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"t": int(time.time() * 1000), "text": text, "images": images}) + "\n")

    def close(self):
        if self.reply is not None:
            try:
                self.reply([{"type": "text", "text": END_TEXT}])
            except OSError:
                pass
            self.reply = None
        self.closed.set()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=60)  # the model answers the end text with one sentence and stops
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        if self.bridge is not None:
            self.bridge.close()
        sessions = self.home / "sessions"
        if sessions.exists():  # the session log goes with the episode's evidence; the DSH home does not
            shutil.copytree(sessions, self.workdir / "dsh-sessions", dirs_exist_ok=True)
        (self.home / "credentials.yaml").unlink(missing_ok=True)
        shutil.rmtree(self.home, ignore_errors=True)  # the lane's home is empty again for the next episode
        if self.slot_lock is not None:
            self.slot_lock.close()  # releases the slot
            self.slot_lock = None
