"""Terminal and file logging for study runs, in the style of loguru, with no dependency beyond the standard library.

``Console`` writes one line per message: ``2026-09-28 15:04:05 | INFO     | text`` (colored on a terminal), the same
line without color to the log file, and a JSON row to the events file for programs. ``AttemptWatcher`` follows a
compiled matrix on disk (attempt directories appearing, seal.json files landing, the live policy sidecar growing)
and reports each attempt's start, step progress, end, duration and result, so the display needs no hook inside
the campaign loop and works the same for a run on another pod that shares the volume.
"""

from __future__ import annotations

import datetime
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence, TextIO
from .record import RERUN_CLASSES

LEVELS = {"DEBUG": "\033[34m", "INFO": "\033[1m", "SUCCESS": "\033[32m", "WARNING": "\033[33m",
          "ERROR": "\033[31m"}
RESET, GREEN, DIM = "\033[0m", "\033[32m", "\033[2m"


def _stamp() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


class Console:
    """Loguru-style lines to a stream (color on a TTY) and, when paths are given, to a log file and an events file."""

    def __init__(self, log_path: Path | None = None, events_path: Path | None = None, *,
                 stream: TextIO | None = None, color: bool | None = None):
        self.stream = stream if stream is not None else sys.__stderr__
        self.color = (self.stream.isatty() and os.environ.get("NO_COLOR") is None) if color is None else color
        self.lock = threading.Lock()
        self.log_file = self.events_file = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log_file = Path(log_path).open("a", encoding="utf-8", buffering=1)
        if events_path is not None:
            Path(events_path).parent.mkdir(parents=True, exist_ok=True)
            self.events_file = Path(events_path).open("a", encoding="utf-8", buffering=1)
        self.log_path, self.events_path = log_path, events_path

    def close(self) -> None:
        for handle in (self.log_file, self.events_file):
            if handle is not None:
                handle.close()
        self.log_file = self.events_file = None

    def log(self, level: str, message: str, event: str | None = None, **fields: Any) -> None:
        stamp = _stamp()
        plain = f"{stamp} | {level:<8} | {message}"
        with self.lock:
            if self.color:
                colored = f"{GREEN}{stamp}{RESET} | {LEVELS.get(level, '')}{level:<8}{RESET} | " \
                          f"{LEVELS.get(level, '') if level in {'WARNING', 'ERROR', 'SUCCESS'} else ''}{message}{RESET}"
                print(colored, file=self.stream, flush=True)
            else:
                print(plain, file=self.stream, flush=True)
            if self.log_file is not None:
                self.log_file.write(plain + "\n")
            if self.events_file is not None and event is not None:
                self.events_file.write(json.dumps({"utc": utc(), "level": level, "event": event,
                                                   "message": message, **fields}, sort_keys=True, default=str) + "\n")

    def debug(self, message: str, **kw: Any) -> None:
        self.log("DEBUG", message, **kw)

    def info(self, message: str, **kw: Any) -> None:
        self.log("INFO", message, **kw)

    def success(self, message: str, **kw: Any) -> None:
        self.log("SUCCESS", message, **kw)

    def warning(self, message: str, **kw: Any) -> None:
        self.log("WARNING", message, **kw)

    def error(self, message: str, **kw: Any) -> None:
        self.log("ERROR", message, **kw)


class Tee(io.TextIOBase):
    """Copies what other code prints (the matrix's own ``[matrix] ...`` lines) into the console's log file."""

    def __init__(self, console: Console, stream: TextIO):
        self.console, self.stream, self.buffer = console, stream, ""

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip() and self.console.log_file is not None:
                with self.console.lock:
                    self.console.log_file.write(f"{_stamp()} | {'INFO':<8} | {line}\n")
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()


INFRA_STATUSES = frozenset({"preflight_failed", "aborted"})
# One native step in the live sidecar: the direct arm's proxy logs native_step_completed after each step; the OEH
# arm's gateway logs native_action_submitted per step (oeh_policy.deploy.NativeGateway). Neither arm logs both.
STEP_MARKS = (b'"kind":"native_step_completed"', b'"kind":"native_action_submitted"')


USAGE_MARK = b'"kind":"usage"'


class ApiSpend:
    """Hosted-model spend recorded by sealed attempts: the sum of their usage rows' cost_usd (the price the spec's
    usage rows carry, e.g. the review teacher's list prices). A sealed attempt's events never change, so each is read
    once."""

    def __init__(self) -> None:
        self.cache: dict[str, float] = {}

    def attempt(self, path: Path) -> float:
        key = str(path)
        if key in self.cache:
            return self.cache[key]
        if not (path / "seal.json").is_file():
            return 0.0
        cost = 0.0
        try:
            with (path / "events.jsonl").open("rb") as stream:
                for line in stream:
                    if USAGE_MARK in line:
                        value = (json.loads(line).get("payload") or {}).get("cost_usd")
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            cost += value
        except (OSError, ValueError):
            return 0.0
        self.cache[key] = cost
        return cost

    def total(self, attempts: Sequence[Mapping[str, Any]]) -> float:
        return sum(self.attempt(Path(item["path"])) for item in attempts)


def infrastructure(seal: Mapping[str, Any]) -> bool:
    """An ending caused by the infrastructure, not the policy: the seal's own failure_class when it has one (eval/stable
    adds it), otherwise the statuses that end an attempt before or outside its policy's episode."""
    if seal.get("failure_class") is not None:  # harness and cleanup_lost rerun like infrastructure (record.py)
        return seal["failure_class"] in RERUN_CLASSES
    return seal.get("status") in INFRA_STATUSES


def provider_refusal(path: Path, seal: Mapping[str, Any]) -> str | None:
    """The hosted-model provider's refusal of the operator's key, model or budget that an attempt's seal attaches (its
    policy-fatal report), by the evaluator's own rule (runtime_config.provider_refusal, eval/stable df7446a); None
    when the attempt attaches none. Not transient: every later attempt of that arm would end the same way."""
    entry = (seal.get("attachments") or {}).get("policy_fatal")
    if not isinstance(entry, Mapping) or not entry.get("path"):
        return None
    try:
        report = json.loads((path / str(entry["path"])).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    from .runtime_config import provider_refusal as rule
    return rule(report)


def attempt_id(task: str, seed: int, condition: str) -> str:
    return f"oeheval-{task}-{seed}-{condition}"  # campaign._attempt_id


def read_seal(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads((path / "seal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def attempt_seconds(path: Path, seal: Mapping[str, Any] | None) -> float | None:
    """Episode time of a sealed attempt: from its manifest's start to its seal."""
    try:
        started = json.loads((path / "manifest.json").read_text(encoding="utf-8"))["started_wall_ns"]
    except (OSError, ValueError, KeyError):
        return None
    if seal and isinstance(seal.get("sealed_wall_ns"), int):
        return (seal["sealed_wall_ns"] - started) / 1e9
    return (time.time_ns() - started) / 1e9


def outcome_text(seal: Mapping[str, Any], sealed_split: bool) -> str:
    status = seal.get("status")
    if sealed_split:
        return f"{status} (outcome withheld: sealed split)"
    native = seal.get("native_outcome") or {}
    if status == "completed":
        score = native.get("score")
        text = "success" if native.get("success") else "failure"
        return text + (f", score {score:.2f}" if isinstance(score, (int, float)) else "")
    reason = seal.get("status_reason") or native.get("reason") or ""
    return f"{status}: {reason}"[:240]


class AttemptWatcher(threading.Thread):
    """Follows the planned attempts of a selection on disk and reports them through a Console.

    ``planned`` holds one entry per attempt: case, condition, seed, attempt directory, step limit. ``mine`` (a
    callable taking a case output directory) says whether this runner holds the case's claim; only those attempts'
    starts and heartbeats are reported, but every seal is counted for progress.
    """

    def __init__(self, console: Console, planned: Sequence[Mapping[str, Any]], *, sealed_split: bool,
                 mine: Callable[[Path], bool] | None = None, interval: float = 2.0, heartbeat: float = 300.0,
                 estimate_seconds: float | None = None):
        super().__init__(daemon=True, name="oeh-eval-study-watch")
        self.console, self.planned, self.sealed_split = console, list(planned), sealed_split
        self.mine = mine or (lambda _: True)
        self.interval, self.heartbeat, self.estimate_seconds = interval, heartbeat, estimate_seconds
        self.done = threading.Event()
        self.state: dict[str, str] = {}
        self.started_at: dict[str, float] = {}
        self.last_beat: dict[str, float] = {}
        self.offsets: dict[str, tuple[int, int]] = {}
        self.session_durations: list[float] = []
        self.session_statuses: list[str] = []
        self.consecutive_infra = 0
        self.provider_refused: str | None = None  # the first provider refusal sealed in this session
        self.errors = 0
        self.scan_lock = threading.RLock()  # the run's stop check scans too; transitions are reported once
        self.initial = self._scan(report=False)

    def total(self) -> int:
        return len(self.planned)

    def sealed(self) -> int:
        return sum(state == "sealed" for state in self.state.values())

    def _key(self, item: Mapping[str, Any]) -> str:
        return str(item["path"])

    def _steps(self, item: Mapping[str, Any]) -> int | None:
        sidecar = Path(item["path"]) / "policy-events.jsonl"
        key = self._key(item)
        offset, count = self.offsets.get(key, (0, 0))
        try:
            with sidecar.open("rb") as stream:
                stream.seek(offset)
                data = stream.read()
        except OSError:
            return None
        # Count only complete lines; a partial last line is read again next time.
        end = data.rfind(b"\n") + 1
        count += sum(data[:end].count(mark) for mark in STEP_MARKS)
        self.offsets[key] = (offset + end, count)
        return count

    def _label(self, item: Mapping[str, Any], position: int) -> str:
        return f"[{position}/{self.total()}] {item['case_id']} · {item['condition']} · seed {item['seed']}"

    def _eta(self) -> str:
        left = self.total() - self.sealed()
        durations = self.session_durations or ([self.estimate_seconds] if self.estimate_seconds else [])
        if not durations or left <= 0:
            return ""
        return f" · ETA {duration(left * sum(durations) / len(durations))}"

    @staticmethod
    def _current(path: Path) -> str:
        if (path / "seal.json").is_file():
            return "sealed"
        return "running" if path.is_dir() else "pending"

    def _scan(self, report: bool = True) -> int:
        """Compare every planned attempt's state on disk with the last scan and report the transitions."""
        with self.scan_lock:
            return self._scan_locked(report)

    def _scan_locked(self, report: bool) -> int:
        for item in self.planned:
            key, path = self._key(item), Path(item["path"])
            previous, current = self.state.get(key), self._current(path)
            if previous == "sealed":
                continue
            self.state[key] = current
            if not report or previous is None:
                if current == "running":
                    self.started_at[key] = self.last_beat[key] = time.monotonic()
                continue
            if current == "sealed":
                seal = read_seal(path)
                if seal is None:  # seal.json still being replaced: look again next scan
                    self.state[key] = previous
                    continue
                self._finished(item, seal)
            elif current == "running" and previous != "running":
                self.started_at[key] = self.last_beat[key] = time.monotonic()
                self.offsets.pop(key, None)
                if self.mine(path.parent.parent):
                    limit = item.get("step_limit")
                    self.console.info(f"{self._label(item, self.sealed() + 1)} · started"
                                      + (f" (step limit {limit})" if limit else ""),
                                      event="attempt_started", case_id=item["case_id"],
                                      condition=item["condition"], seed=item["seed"], attempt=str(path))
            elif current == "running" and time.monotonic() - self.last_beat.get(key, 0) >= self.heartbeat \
                    and self.mine(path.parent.parent):
                self.last_beat[key] = time.monotonic()
                steps = self._steps(item)
                limit = item.get("step_limit")
                progress = f"step {steps}/{limit}" if steps is not None and limit else \
                    (f"step {steps}" if steps is not None else "no step events yet")
                self.console.info(f"{self._label(item, self.sealed() + 1)} · running "
                                  f"{duration(attempt_seconds(path, None))} · {progress}",
                                  event="attempt_heartbeat", case_id=item["case_id"], condition=item["condition"],
                                  steps=steps)
            elif current == "pending" and previous == "running":
                self.console.warning(f"{item['case_id']} · {item['condition']} · the unsealed attempt directory was "
                                     "moved aside (rerun of an interrupted attempt)", event="attempt_moved",
                                     case_id=item["case_id"], condition=item["condition"])
        return self.sealed()

    def _finished(self, item: Mapping[str, Any], seal: Mapping[str, Any]) -> None:
        path = Path(item["path"])
        seconds = attempt_seconds(path, seal)
        status = str(seal.get("status"))
        if seconds is not None:
            self.session_durations.append(seconds)
        self.session_statuses.append(status)
        self.consecutive_infra = self.consecutive_infra + 1 if infrastructure(seal) else 0
        if self.provider_refused is None and infrastructure(seal):
            self.provider_refused = provider_refusal(path, seal)
        text = f"{self._label(item, self.sealed())} · {outcome_text(seal, self.sealed_split)} · " \
               f"{duration(seconds)}{self._eta()}"
        native = seal.get("native_outcome") or {}
        fields = {"case_id": item["case_id"], "condition": item["condition"], "seed": item["seed"],
                  "status": status, "seconds": seconds, "attempt": str(path)}
        if not self.sealed_split:
            fields.update(success=native.get("success"), score=native.get("score"))
        if status == "completed":
            level = "SUCCESS" if (not self.sealed_split and native.get("success")) else "INFO"
        elif infrastructure(seal):
            level = "ERROR"
        else:
            level = "WARNING"
        self.console.log(level, text, event="attempt_sealed", **fields)

    def run(self) -> None:
        while not self.done.wait(self.interval):
            try:
                self._scan()
            except Exception as exc:  # the display must never stop the run
                self.errors += 1
                if self.errors <= 3:
                    self.console.warning(f"progress display: {type(exc).__name__}: {exc}")

    def finish(self) -> None:
        self.done.set()
        self.join(timeout=30)
        try:
            self._scan()
        except Exception:
            pass
