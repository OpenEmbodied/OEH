"""Codex weekly-quota probe and gate for condition 3 (plan §1 budget rules).

`codex exec --json` carries no rate limits, so the campaign asks `codex app-server` itself:
newline-delimited JSON-RPC on stdio, without a "jsonrpc" field (app-server-protocol/src/rpc.rs:1-2).
Names below are verified against openai/codex rust-v0.155.1 (paths under codex-rs/):

- `initialize` {clientInfo {name, title, version}} -> {userAgent, codexHome, ...}:
  app-server-protocol/src/protocol/common.rs:507-511, v1.rs:27-41 and 68-80;
- `initialized` notification, no params: common.rs:2051-2053 and 2865-2874 (the server only logs it,
  app-server/src/message_processor.rs:733-737; `initialize` alone unlocks requests, :966-968);
- `account/rateLimits/read`, optional params: common.rs:1300-1304, v2/account.rs:311-345;
  windows {usedPercent, windowDurationMins, resetsAt (unix s)}: v2/account.rs:585-598 and 670-680,
  protocol/src/protocol.rs:2384-2393. `rateLimits` is the `codex` bucket, else the first one;
  `rateLimitsByLimitId` holds every bucket (app-server/src/request_processors/account_processor.rs:1176-1225).

The login directory is only passed as CODEX_HOME; nothing inside it is opened here.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Mapping

from .contracts import ConditionSpec, Recorder

PROBE = "codex app-server account/rateLimits/read"
CODEX_HOME_ENV = "OEH_CODEX_HOME"  # the variable the OEH `codex` provider reads (providers.yaml `env`)
THRESHOLD_FIELD = "codex_weekly_quota_max_percent"  # frozen in the condition's `model` block
DEFAULT_MAX_PERCENT = 85  # plan §1: no new Codex episode above 85% of the weekly quota
WEEK_MINUTES = 7 * 24 * 60
FIVE_HOUR_MINUTES = 5 * 60
TIMEOUT_SECONDS = 30.0
CLIENT_INFO = {"name": "oeh-eval", "title": None, "version": "0.1.0"}


class CodexQuotaError(RuntimeError):
    """The account's Codex rate limits could not be read or were not understood."""


def probe(codex_home: str | Path, *, program: str = "codex",
          timeout: float = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Read the rate limits of the Codex login in `codex_home` through `codex app-server`."""
    started, probed_at = time.monotonic(), _iso(time.time())
    deadline = started + timeout
    home = Path(codex_home).expanduser()
    if not home.is_dir():
        raise CodexQuotaError(f"codex home is not a directory: {home}")
    home = home.resolve()
    env = {**os.environ, "CODEX_HOME": str(home)}
    with tempfile.TemporaryDirectory(prefix="oeh-codex-quota-") as cwd:
        version = _version(program, env, cwd, deadline)
        server = _AppServer(program, env, cwd, deadline, timeout)
        try:
            hello = server.call("initialize", {"clientInfo": CLIENT_INFO})
            server.send({"method": "initialized"})
            # The reset-credit detail lookup is a second backend call that the gate does not use.
            limits = server.call("account/rateLimits/read", {"excludeResetCreditDetails": True})
        finally:
            server.close()
    reported = hello.get("codexHome")
    if not isinstance(reported, str) or Path(reported).resolve() != home:
        raise CodexQuotaError(f"codex app-server reports CODEX_HOME {reported!r}, expected {str(home)!r}")
    return {"probe": PROBE, "codex_version": version, "codex_home": str(home),
            "user_agent": hello.get("userAgent") if isinstance(hello.get("userAgent"), str) else None,
            "probed_at": probed_at, "duration_seconds": round(time.monotonic() - started, 3),
            **_parse(limits)}


def weekly_window(snapshot: Mapping[str, Any]) -> dict[str, Any] | None:
    """The window lasting 10080 minutes, else `secondary` (where Codex reports the weekly limit)."""
    for slot in ("primary", "secondary"):
        window = snapshot[slot]
        if window is not None and window["window_minutes"] == WEEK_MINUTES:
            return {"window": slot, "source": "windowDurationMins == 10080", **window}
    if snapshot["secondary"] is not None:
        return {"window": "secondary", "source": "secondary (no 10080-minute window)", **snapshot["secondary"]}
    return None


def evaluate(result: Mapping[str, Any], max_percent: float, model_id: str | None = None) -> dict[str, Any]:
    """The weekly windows binding a condition and the refusals they imply; no refusal means start."""
    ordinary = result["ordinary_limit_id"]
    binding = {ordinary: result["weekly"]}
    # Codex itself watches ordinary usage plus the selected model's own bucket and ignores the rest;
    # a bucket is named by limitName, else its id (tui/src/chatwidget/rate_limits.rs:194-200, 365-368).
    for limit_id, snapshot in result["limits"].items():
        if limit_id != ordinary and model_id and (snapshot["limit_name"] or limit_id) == model_id:
            window = weekly_window(snapshot)
            if window is not None:
                binding[limit_id] = {"limit_id": limit_id, **window}
    worst = max(binding.values(), key=lambda window: window["used_percent"])
    refusals = []
    if worst["used_percent"] > max_percent:
        bucket = "" if worst["limit_id"] == ordinary else f", limit {worst['limit_id']}"
        refusals.append(f"codex_weekly_quota_above_{max_percent:g}pct (used {worst['used_percent']:g}%, "
                        f"resets {worst['resets_at_iso'] or 'unknown'}{bucket})")
    # The backend's own verdict wins over percentages (v2/account.rs:332-334).
    blocked = ["ordinaryUsageAllowed=false"] if result["ordinary_usage_allowed"] is False else []
    blocked += [f"{limit_id} rateLimitReachedType={result['limits'][limit_id]['rate_limit_reached_type']}"
                for limit_id in sorted(binding) if result["limits"][limit_id]["rate_limit_reached_type"]]
    if blocked:
        refusals.append(f"codex_usage_blocked ({', '.join(blocked)})")
    return {"max_used_percent": max_percent, "model_id": model_id, "binding_limits": sorted(binding),
            "weekly_limit_id": worst["limit_id"], "weekly_used_percent": worst["used_percent"],
            "weekly_resets_at": worst["resets_at_iso"], "refusals": refusals}


def gated(condition: ConditionSpec) -> bool:
    """Codex conditions: the frozen model names a Codex provider or carries a quota threshold."""
    provider = condition.model.get("gpt_provider")
    return ((isinstance(provider, str) and provider.strip().lower().startswith("codex"))
            or THRESHOLD_FIELD in condition.model)


def before_episode(condition: ConditionSpec, recorder: Recorder) -> list[str]:
    """Probe before launch; returned issues seal the attempt as preflight_failed."""
    if not gated(condition):
        return []
    max_percent = condition.model.get(THRESHOLD_FIELD, DEFAULT_MAX_PERCENT)
    if isinstance(max_percent, bool) or not isinstance(max_percent, (int, float)) or not 0 <= max_percent <= 100:
        return [f"codex_quota_config_invalid: model.{THRESHOLD_FIELD} must be a number in [0, 100]"]
    try:
        result = probe(_codex_home())
    except CodexQuotaError as exc:
        recorder.append("codex_quota", {"phase": "before", "ok": False, "error": str(exc),
                                        "max_used_percent": max_percent})
        return [f"codex_quota_probe_failed: {exc}"]
    gate = evaluate(result, max_percent, condition.model.get("gpt_model_id"))
    recorder.append("codex_quota", {"phase": "before", "ok": True, **result, "gate": gate})
    return list(gate["refusals"])


def after_episode(condition: ConditionSpec, recorder: Recorder) -> None:
    """Probe again once the episode has stopped; a failed probe is evidence, not a status."""
    if not gated(condition):
        return
    try:
        recorder.append("codex_quota", {"phase": "after", "ok": True, **probe(_codex_home())})
    except CodexQuotaError as exc:
        recorder.append("codex_quota", {"phase": "after", "ok": False, "error": str(exc)})


def _codex_home() -> str:
    home = os.environ.get(CODEX_HOME_ENV, "")
    if not home.strip():
        raise CodexQuotaError(f"{CODEX_HOME_ENV} is not set (the Codex login the episode uses)")
    return home


def _version(program: str, env: Mapping[str, str], cwd: str, deadline: float) -> str:
    try:
        done = subprocess.run([program, "--version"], cwd=cwd, env=dict(env), capture_output=True, text=True,
                              timeout=max(0.1, deadline - time.monotonic()))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CodexQuotaError(f"`{program} --version` failed: {exc}") from exc
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        raise CodexQuotaError(f"`{program} --version` exited {done.returncode} without a version")
    return lines[0].strip()


class _AppServer:
    """One `codex app-server` on stdio in its own process group; `close` always ends it."""

    def __init__(self, program: str, env: Mapping[str, str], cwd: str, deadline: float, timeout: float):
        self.deadline, self.timeout, self.next_id = deadline, timeout, 0
        self.stderr = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen([program, "app-server", "--listen", "stdio://"], cwd=cwd,
                                            env=dict(env), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, start_new_session=True)
        except OSError as exc:
            self.stderr.close()
            raise CodexQuotaError(f"cannot start `{program} app-server`: {exc}") from exc
        self.lines: queue.Queue[bytes | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        except (OSError, ValueError):
            pass
        self.lines.put(None)

    def call(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        request_id = self.next_id
        self.send({"id": request_id, "method": method, "params": params})
        while True:
            message = self._receive(method)
            # Notifications (configWarning, remoteControl/status/changed, ...) and server requests carry
            # a method; only the response with our id answers this call.
            if "method" in message or message.get("id") != request_id:
                continue
            if "error" in message:
                error = message["error"] if isinstance(message["error"], dict) else {}
                raise CodexQuotaError(f"{method} failed: {error.get('code')} {error.get('message')}")
            if not isinstance(message.get("result"), dict):
                raise CodexQuotaError(f"{method} answered without a result object")
            return message["result"]

    def send(self, message: Mapping[str, Any]) -> None:
        try:
            self.process.stdin.write(json.dumps(message).encode() + b"\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise CodexQuotaError(f"codex app-server stopped reading its input{self._stderr_tail()}") from exc

    def _receive(self, method: str) -> dict[str, Any]:
        while True:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise CodexQuotaError(f"no answer to {method} within {self.timeout:g} s")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                try:
                    code = self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    code = None
                raise CodexQuotaError(f"codex app-server exited (rc {code}) before answering {method}"
                                      f"{self._stderr_tail()}")
            try:
                message = json.loads(line)
            except ValueError:
                continue  # stdout carries JSON-RPC lines only; anything else is not an answer
            if isinstance(message, dict):
                return message

    def _stderr_tail(self) -> str:
        try:
            self.stderr.seek(0)
            tail = " ".join(self.stderr.read().decode(errors="replace").split())[-300:]
        except (OSError, ValueError):
            return ""
        return f"; stderr: {tail}" if tail else ""

    def close(self) -> None:
        try:
            self.process.stdin.close()  # EOF ends a stdio app-server (app-server-transport/src/transport/stdio.rs:125-133)
        except OSError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            for sig, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.process.wait(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
        self.reader.join(timeout=1)
        streams = [self.stderr]
        if not self.reader.is_alive():  # closing a pipe the reader still blocks on would wait on its lock
            streams.append(self.process.stdout)
        for stream in streams:
            try:
                stream.close()
            except OSError:
                pass


def _parse(raw: Mapping[str, Any]) -> dict[str, Any]:
    allowed = raw.get("ordinaryUsageAllowed")
    if allowed is not None and not isinstance(allowed, bool):
        raise CodexQuotaError("ordinaryUsageAllowed is not a Boolean")
    ordinary = _snapshot(raw.get("rateLimits"), "rateLimits")
    ordinary_id = ordinary.pop("limit_id") or "codex"
    by_id = raw.get("rateLimitsByLimitId")
    if by_id is not None and not isinstance(by_id, dict):
        raise CodexQuotaError("rateLimitsByLimitId is not an object")
    limits = {ordinary_id: ordinary}
    for limit_id, value in (by_id or {}).items():
        snapshot = _snapshot(value, f"rateLimitsByLimitId.{limit_id}")
        snapshot.pop("limit_id")
        limits.setdefault(limit_id, snapshot)
    weekly = weekly_window(ordinary)
    if weekly is None:
        raise CodexQuotaError("rateLimits has no weekly window (no 10080-minute window and no secondary)")
    return {"ordinary_usage_allowed": allowed, "plan_type": ordinary["plan_type"],
            "rate_limit_reached_type": ordinary["rate_limit_reached_type"], "ordinary_limit_id": ordinary_id,
            "weekly": {"limit_id": ordinary_id, **weekly},
            "five_hour": _five_hour(ordinary, weekly["window"]), "limits": limits}


def _snapshot(raw: Any, where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CodexQuotaError(f"{where} is not an object")
    snapshot: dict[str, Any] = {}
    for field, key in (("limitId", "limit_id"), ("limitName", "limit_name"), ("planType", "plan_type"),
                       ("rateLimitReachedType", "rate_limit_reached_type")):
        value = raw.get(field)
        if value is not None and not isinstance(value, str):
            raise CodexQuotaError(f"{where}.{field} is not a string")
        snapshot[key] = value
    snapshot["primary"] = _window(raw.get("primary"), f"{where}.primary")
    snapshot["secondary"] = _window(raw.get("secondary"), f"{where}.secondary")
    return snapshot


def _window(raw: Any, where: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise CodexQuotaError(f"{where} is not an object")
    used = raw.get("usedPercent")
    if isinstance(used, bool) or not isinstance(used, (int, float)) or not math.isfinite(used) or used < 0:
        raise CodexQuotaError(f"{where}.usedPercent is not a nonnegative number")
    minutes, resets = raw.get("windowDurationMins"), raw.get("resetsAt")
    for name, value in (("windowDurationMins", minutes), ("resetsAt", resets)):
        if value is not None and type(value) is not int:
            raise CodexQuotaError(f"{where}.{name} is not an integer")
    return {"used_percent": used, "window_minutes": minutes, "resets_at": resets,
            "resets_at_iso": None if resets is None else _iso(resets, f"{where}.resetsAt")}


def _five_hour(snapshot: Mapping[str, Any], weekly_slot: str) -> dict[str, Any] | None:
    for slot in ("primary", "secondary"):
        window = snapshot[slot]
        if window is not None and window["window_minutes"] == FIVE_HOUR_MINUTES:
            return {"window": slot, **window}
    if snapshot["primary"] is not None and weekly_slot != "primary":
        return {"window": "primary", **snapshot["primary"]}
    return None


def _iso(seconds: float, where: str = "time") -> str:
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError) as exc:
        raise CodexQuotaError(f"{where} is out of range") from exc
