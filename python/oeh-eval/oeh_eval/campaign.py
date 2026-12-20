"""One trial at a time; comparison happens before the next seed is scheduled."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .contracts import (NATIVE_VOID, AttemptPlan, CampaignAdapterConfig, Judge, NativeOutcome, Scenario,
                        external_model_id)
from .record import (OBSERVATION_FORMAT, OBSERVATION_STORED, EpisodeRecorder, atomic_json, encoded, npy_bytes,
                     observation_bytes, observation_file_sha, observation_files, observation_format, plain, png_array,
                     sha_bytes, stored_locations, validate_observation_retention, validate_record)
from .report import campaign_report
from . import codex_quota, compute, runtime_config, serving


def _attempt_id(task: str, seed: int, condition: str) -> str:
    return f"oeheval-{task}-{seed}-{condition}"


def _execution_id(attempt_id: str) -> str:
    """The native run id of one execution: the stable attempt id plus a fresh nonce.

    The attempt id pairs conditions and names the sealed record; the benchmark and the
    OEH runtime name their outputs after the run id, so an interrupted execution's
    leftovers can never be read back as a later execution's result.
    """
    return f"{attempt_id}.r{secrets.token_hex(4)}"


# An attempt whose shared inference had to be recovered this many times counts as affected by the infrastructure
# (its outcome stands; the flag is in evidence_summary for the campaign's tables and reruns by hand).
INFRASTRUCTURE_AFFECTED_RETRIES = 3


def _import_sidecar(recorder: EpisodeRecorder, path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"initial_observation_sha256": None, "events": 0,
                               "oeh_admissions": 0, "oeh_receipts": 0,
                               "proposed_actions": 0, "executed_actions": 0,
                               "native_submissions": 0, "unacknowledged_submissions": 0, "cleanup_failures": 0,
                               "cleanup_stages": [], "episode_ended": False, "unacknowledged_tail_only": False,
                               "truncated_last_line": False,
                               # Shared OpenWAM recovery (plan B, 2026-11-03): cycles the policy started after a
                               # transport failure, and whether the infrastructure affected this attempt (>= 3).
                               serving.EVIDENCE["transport_retry"]: 0, "infrastructure_affected": False,
                               # Codex damage accounting from the policy's teacher_summary (2026-11-03; damaged =
                               # failed_decisions >= 1 or holds_retry_phase >= 3): None when
                               # the attempt wrote no summary (direct, or a runtime that never closed).
                               "teacher_retry_accounting": None, "codex_damaged": None}
    if not path.is_file():
        recorder.append("evidence_missing", {"source": "policy_event_sidecar"})
        return summary
    rows = []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for number, line in enumerate(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            # A writer that died mid-event leaves one partial last line; every complete row before it still counts
            # (review 2026-09-28, e15: one truncated line used to drop every imported row). Anywhere else it is corrupt.
            if number == len(lines) - 1 and not text.endswith("\n"):
                summary["truncated_last_line"] = True
                break
            raise
        if not isinstance(item, dict) or not isinstance(item.get("kind"), str) or not isinstance(item.get("payload"), dict):
            raise ValueError("invalid policy event sidecar row")
        rows.append(item)
    proposed: dict[int, str] = {}
    admitted: dict[str, dict[str, Any]] = {}
    receipts: dict[str, str] = {}
    executed: set[str] = set()
    usage_requests = set()
    additional_model_requests = set()
    observed: dict[int, int] = {}  # retained-format observation index -> file count (for its storage events)
    for item in rows:
        kind, payload = item["kind"], item["payload"]
        if kind == "observation":
            descriptor = payload.get("descriptor")
            if not isinstance(descriptor, dict) or not descriptor:
                raise ValueError("observation needs a projected descriptor")
            if set(descriptor) - set(recorder.manifest["scenario"]["permitted_observations"]):
                raise ValueError("evaluator-only data in policy observation descriptor")
            if payload.get("fields") != sorted(descriptor):
                raise ValueError("observation fields differ from descriptor")
            if payload.get("sha256") != sha_bytes(encoded(descriptor)):
                raise ValueError("observation descriptor hash mismatch")
            if not isinstance(payload.get("files"), list):
                raise ValueError("observation needs materialized file list")
            if observation_format(payload) == OBSERVATION_FORMAT:  # unknown formats raise here: never read wrongly
                if type(payload.get("index")) is not int or payload["index"] in observed:
                    raise ValueError("observation index missing or repeated")
                if any(not isinstance(file, dict) or "path" in file or "offset" in file for file in payload["files"]):
                    raise ValueError("retained-format observation entries carry identity only")
                observed[payload["index"]] = len(payload["files"])
        if kind == OBSERVATION_STORED:
            index = payload.get("index")
            slots = payload.get("files")
            if index not in observed or not isinstance(slots, list) or any(
                    not isinstance(slot, dict) or type(slot.get("slot")) is not int or
                    not 0 <= slot["slot"] < observed[index] for slot in slots):
                raise ValueError("observation storage event names no earlier observation slot")
        if kind in {"action_proposed", "action_executed"}:
            action = payload.get("action")
            if not isinstance(action, (dict, list)) or not action or payload.get("sha256") != sha_bytes(encoded(action)):
                raise ValueError(f"{kind} needs a hashed native action object or vector")
        if kind == "action_proposed":
            index = payload.get("index")
            if type(index) is not int or index < 0 or index in proposed:
                raise ValueError("proposed action index must be unique and nonnegative")
            proposed[index] = payload["sha256"]
        if item["kind"] == "oeh_admission":
            trace = payload.get("trace_id")
            if not isinstance(trace, str) or not trace or trace in admitted or payload.get("verdict") not in {
                "allow", "clamp", "deny", "ask"
            }:
                raise ValueError("OEH admission needs trace and verdict")
            action_index = payload.get("action_index")
            if type(action_index) is not int or proposed.get(action_index) != payload.get("proposed_action_sha256"):
                raise ValueError("OEH admission lacks matching proposed action")
            admitted[trace] = payload
        if item["kind"] == "oeh_receipt":
            trace = payload.get("trace_id")
            action_hash = payload.get("executed_action_sha256")
            if not isinstance(trace, str) or not trace or trace in receipts or not isinstance(action_hash, str):
                raise ValueError("OEH receipt needs unique trace and executed action hash")
            receipts[trace] = action_hash
        if kind == "action_executed":
            trace = payload.get("trace_id")
            if not isinstance(trace, str) or not trace or trace in executed:
                raise ValueError("executed action needs a unique receipt trace")
            executed.add(trace)
        if item["kind"] == "usage":
            request_id = payload.get("request_id")
            tokens = payload.get("total_tokens")
            if not isinstance(request_id, str) or not request_id or request_id in usage_requests:
                raise ValueError("usage requires a unique request_id")
            if type(tokens) is not int or tokens < 0:
                raise ValueError("usage requires final nonnegative total_tokens")
            if "model_id" in payload and (not isinstance(payload["model_id"], str) or not payload["model_id"]):
                raise ValueError("usage model_id must be nonempty when supplied")
            cost = payload.get("cost_usd")
            if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float))
                                     or not math.isfinite(cost) or cost < 0):
                raise ValueError("usage cost must be finite and nonnegative")
            usage_requests.add(request_id)
        if item["kind"] == "model_call":
            duration = payload.get("duration_ms")
            if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float))
                                         or not math.isfinite(duration) or duration < 0):
                raise ValueError("model call duration must be finite and nonnegative")
            if "model_id" in payload and (not isinstance(payload["model_id"], str) or not payload["model_id"]):
                raise ValueError("model call model_id must be nonempty when supplied")
            gpt_id = external_model_id(recorder.manifest["condition"]["model"])
            if gpt_id and payload.get("model_id") == gpt_id and (
                not isinstance(payload.get("input_sha256"), str) or
                len(payload["input_sha256"]) != 64 or
                any(char not in "0123456789abcdef" for char in payload["input_sha256"])
            ):
                raise ValueError("additional model call needs a hashed input")
            if gpt_id and payload.get("model_id") == gpt_id:
                request_id = payload.get("request_id")
                if not isinstance(request_id, str) or not request_id or request_id in additional_model_requests:
                    raise ValueError("additional model call needs a unique request_id")
                additional_model_requests.add(request_id)
    # Checks across rows are evidence issues, not a rejected sidecar: the attempt is then not completed, and its
    # complete rows stay in the record (a writer that stopped mid-event breaks its last pair; review 2026-09-28).
    consistency: list[str] = summary.setdefault("consistency_issues", [])
    observations = [row["payload"] for row in rows if row["kind"] == "observation"]
    if any("policy_input_sha256" in item for item in observations):
        observed_inputs = [item.get("policy_input_sha256") for item in observations]
        model_inputs = [row["payload"].get("sha256") for row in rows if row["kind"] == "policy_input"]
        if (not all(isinstance(item, str) and len(item) == 64 and
                    all(char in "0123456789abcdef" for char in item) for item in observed_inputs) or
                len(observed_inputs) != len(model_inputs) or observed_inputs != model_inputs):
            consistency.append("recorded observation differs from policy input")
        layouts = [row["payload"] for row in rows if row["kind"] == "initial_layout"]
        if layouts and (len(layouts) != 1 or
                        layouts[0].get("initial_policy_observation_sha256") != observed_inputs[0]):
            consistency.append("initial layout differs from policy observation")
    if any(admitted.get(trace, {}).get("verdict") not in {"allow", "clamp"} for trace in receipts):
        consistency.append("OEH receipt without admitted trace")
    if any(receipts.get(item["payload"].get("trace_id")) != item["payload"]["sha256"]
           for item in rows if item["kind"] == "action_executed"):
        consistency.append("executed action lacks matching OEH receipt")
    if set(receipts) != executed:
        consistency.append("OEH receipt and executed action traces differ")
    located = stored_locations(rows)  # malformed or duplicate storage events invalidate the sidecar
    validate_observation_retention(rows, located,
                                  expected_policy=(recorder.manifest.get("frozen", {}).get("shared") or {}).get(
                                      "observation_evidence"))
    evidence = summary.setdefault("observation_evidence", {"formats": [], "stored": 0, "dropped": 0})
    for item in rows:
        kind, payload = item["kind"], item["payload"]
        if kind in {"native_outcome", "judge_result"}:
            raise ValueError("policy sidecar cannot supply native judgment")
        if kind == "codex_quota":
            raise ValueError("policy sidecar cannot supply the campaign's Codex quota probe")
        if kind == "observation":
            if any(key in payload for key in ("reward", "success", "score", "layout_id", "oracle")):
                raise ValueError("evaluator-only data in policy observation event")
            descriptors = json.dumps(payload["descriptor"], sort_keys=True)
            layout = observation_format(payload)
            if layout not in evidence["formats"]:
                evidence["formats"].append(layout)
            for file in observation_files(payload, located):
                if not isinstance(file.get("sha256"), str) or file["sha256"] not in descriptors:
                    raise ValueError("observation file lacks descriptor hash binding")
                if not file["stored"]:  # a frame nobody read: identity recorded, bytes never stored
                    evidence["dropped"] += 1
                    continue
                if not isinstance(file.get("path"), str):
                    raise ValueError("observation file lacks descriptor hash binding")
                data = observation_bytes(recorder.path, file)  # a whole file or its pack slice
                if sha_bytes(data) != observation_file_sha(file):
                    raise ValueError("observation evidence hash mismatch")
                # A PNG frame must decode to exactly the array its descriptor names (record.lossless_png).
                if file.get("format") == "png" and sha_bytes(npy_bytes(png_array(data))) != file["sha256"]:
                    raise ValueError("observation PNG does not decode to the recorded array")
                evidence["stored"] += 1
            if summary["initial_observation_sha256"] is None:
                summary["initial_observation_sha256"] = payload.get("sha256")
        if kind == "oeh_admission":
            summary["oeh_admissions"] += 1
        if kind == "oeh_receipt":
            summary["oeh_receipts"] += 1
        if kind == "action_proposed":
            summary["proposed_actions"] += 1
        if kind == "action_executed":
            summary["executed_actions"] += 1
        if kind == "cleanup_failure":
            summary["cleanup_failures"] += 1
            summary["cleanup_stages"].append(str(payload.get("stage")))
        # The backend's serving events, by role (serving.EVENTS, the backend.openwam row's table): never by name (R2.2).
        role = serving.EVENT_ROLE.get(kind)
        if role == "transport_failure":
            summary.setdefault(serving.EVIDENCE[role], []).append(payload)
        if kind == "teacher_summary" and isinstance(payload.get("retry_accounting"), dict):
            summary["teacher_retry_accounting"] = payload["retry_accounting"]
            summary["codex_damaged"] = bool(payload["retry_accounting"].get("codex_damaged"))
        if role == "transport_retry":
            summary[serving.EVIDENCE[role]] += 1
            summary["infrastructure_affected"] = summary[serving.EVIDENCE[role]] >= INFRASTRUCTURE_AFFECTED_RETRIES
        if kind == EPISODE_ENDED:
            if summary["episode_ended"]:
                raise ValueError(f"the policy event sidecar records {EPISODE_ENDED} twice")
            summary["episode_ended"] = True
        recorder.append(kind, payload)
        summary["events"] += 1
    order = [row["payload"].get("trace_id") for row in rows if row["kind"] == "native_action_submitted"]
    submitted = set(order)
    summary["native_submissions"] = len(submitted)
    summary["unacknowledged_submissions"] = len(submitted - set(receipts))
    # The submissions without a receipt are the last ones only: what a lost final acknowledgement or final drain
    # leaves (harness audit ATTR-2), unlike a receipt missing between two acknowledged steps.
    acknowledged = [trace in receipts for trace in order]
    summary["unacknowledged_tail_only"] = bool(order) and acknowledged == sorted(acknowledged, reverse=True)
    recorder.attach("policy_events", path)
    return summary


# Every process an execution starts inherits this variable (its run id), including one that leaves the runner's
# session (RoboDojo's Isaac eval client does), so the execution's whole tree can be found and stopped at teardown.
EXECUTION_ENV = "OEH_EVAL_EXECUTION"
# The row oeh_policy.deploy writes when the official loop has ended its episode, before OEH's cleanup calls (its own
# drain refuses a runtime event of this kind): the native result was the benchmark's to write from then on.
EPISODE_ENDED = "official_episode_ended"
# Cleanup stages after the official episode (oeh_policy.deploy); a periodic drain failure happens mid-episode.
FINAL_CLEANUP_STAGES = frozenset({"final_observation", "final_acknowledgement", "close_episode", "drain_events"})
PROC = Path("/proc")
REAP_GRACE_SECONDS = 15.0
KILL_WAIT_SECONDS = 5.0  # how long _reap waits for a SIGKILLed process to be gone (one in the driver may take longer)


def _marked(marker: str, proc: Path = PROC) -> list[tuple[int, str]]:
    """Live processes whose environment holds this execution's marker (Linux /proc; none found elsewhere)."""
    needle = f"{EXECUTION_ENV}={marker}".encode()
    found = []
    try:
        entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return found
    for entry in entries:
        if int(entry.name) == os.getpid():
            continue
        try:
            if needle not in (entry / "environ").read_bytes().split(b"\0"):
                continue
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:  # exited meanwhile, or not ours to read
            continue
        found.append((int(entry.name), command[:200]))
    return found


def _running(pid: int, proc: Path = PROC) -> bool:
    """The process exists and is not a zombie (a container's init may never reap an orphan)."""
    try:
        return (proc / str(pid) / "stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z"  # the name may hold any byte
    except (OSError, IndexError):
        return False


def _reap(marker: str, proc: Path = PROC, grace: float = REAP_GRACE_SECONDS) -> list[dict[str, Any]]:
    """Stop every process still holding the execution's marker: SIGTERM, then SIGKILL after the grace period, and
    return once they are gone. A process that is exiting can no longer show its environment, so the wait follows the
    signalled processes themselves: waiting for the marker alone returned while one was still exiting (first Linux
    runs, 2026-09-29). Only a process that still holds the marker is killed, never a reused pid."""
    found = _marked(marker, proc)
    for pid, _ in found:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)
    signalled = [pid for pid, _ in found]
    deadline = time.monotonic() + grace
    while found and time.monotonic() < deadline and (any(_running(pid, proc) for pid in signalled)
                                                     or _marked(marker, proc)):
        time.sleep(0.2)
    killed = set()
    for pid, _ in _marked(marker, proc):  # only processes that still hold the marker
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
            killed.add(pid)
    deadline = time.monotonic() + KILL_WAIT_SECONDS
    while any(_running(pid, proc) for pid in killed) and time.monotonic() < deadline:
        time.sleep(0.1)
    return [{"pid": pid, "command": command, "sigkill": pid in killed} for pid, command in found]


POLICY_CLOSED_GRACE_SECONDS = 600.0
# How long a simulator that reported a lost GPU gets to exit by itself (Kit writes its crash dump first).
SIMULATOR_CRASH_GRACE_SECONDS = 60.0
WATCH_INTERVAL_SECONDS = 5.0


class _PolicyClosedWatch(threading.Thread):
    """Ends a run whose policy can serve no further episode while the official loop kept going.

    Two signals, both in the attempt directory. A policy server that knows it can serve no further episode (its
    runtime failed to start, or the official loop asked it for another episode) writes policy-fatal.json: the run
    is stopped at once. The OEH runtime writes attempt_closed to the live sidecar when its episode ends, normally
    just before the official loop writes its result and exits: a loop that outlives it by the grace period is
    running without a policy. Either way the tree is stopped and the attempt seals aborted with the reason,
    instead of the official loop cycling seeds (RoboDojo does) until the wall-clock limit.
    """

    def __init__(self, sidecar: Path, stop: Callable[[], Any], *, grace: float, interval: float,
                 runtime_events: Path | None = None):
        super().__init__(daemon=True, name="oeh-eval-policy-closed-watch")
        self.sidecar, self.stop_run, self.grace, self.interval = sidecar, stop, grace, interval
        self.fatal = sidecar.parent / runtime_config.FATAL_FILE
        self.runtime_events = runtime_events
        self.done = threading.Event()
        self.closed: tuple[float, str] | None = None
        self.reason: str | None = None
        self._read_state: dict[Path, tuple[int, bytes]] = {}

    def _poll(self, path: Path) -> None:
        offset, partial = self._read_state.get(path, (0, b""))
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read()
        except OSError:
            return
        *lines, partial = (partial + data).split(b"\n")
        self._read_state[path] = (offset + len(data), partial)
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("kind") == "attempt_closed":
                payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
                self.closed = (time.monotonic(), str(payload.get("reason")))
                return

    def _fatal_reason(self) -> str | None:
        try:
            report = json.loads(self.fatal.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # absent, or still being written
            return None
        return str(report.get("reason")) if isinstance(report, dict) else "unreadable report"

    def run(self) -> None:
        while not self.done.wait(self.interval):
            fatal = self._fatal_reason()
            if fatal is not None:
                self.reason = f"the policy server can serve no further episode: {fatal}"
                self.stop_run()
                return
            if self.closed is None:
                self._poll(self.sidecar)
                if self.closed is None and self.runtime_events is not None:
                    self._poll(self.runtime_events)
            if self.closed is not None and time.monotonic() - self.closed[0] >= self.grace:
                self.reason = (f"the policy runtime closed the attempt ({self.closed[1]}) and the official loop was "
                               f"still running {self.grace:.0f} s later")
                self.stop_run()
                return

    def finish(self) -> None:
        self.done.set()
        self.join(timeout=60)


class _SimulatorCrashWatch(threading.Thread):
    """Ends a run whose simulator reported a lost GPU but did not exit, and keeps the report either way.

    Isaac Sim reported a GPU crash and "Exiting the application...", then waited on a crash dialog a headless pod
    cannot show (`sh: 1: zenity: not found`), holding 32.7 GB of GPU memory until an operator killed it 27 min later
    (pod d24tuddy2218c0, 2026-09-28); the attempt's wall clock would have waited up to 3 h. The watch reads
    runner.log as it grows. A line holding one of the scenario's ``crash_markers`` starts a grace period for the
    simulator to exit by itself, after which the tree is stopped. ``crash`` keeps that line whether or not the watch
    had to stop the run: the device failed, not the arm, so the attempt counts as infrastructure.
    """

    def __init__(self, log: Path, markers: Sequence[str], stop: Callable[[], Any], *, grace: float, interval: float):
        super().__init__(daemon=True, name="oeh-eval-simulator-crash-watch")
        self.log, self.stop_run, self.grace, self.interval = log, stop, grace, interval
        self.markers = tuple(marker.encode() for marker in markers)
        self.done = threading.Event()
        self.crash: str | None = None
        self.reason: str | None = None
        self._seen_at: float | None = None
        self._offset, self._partial = 0, b""

    def _poll(self) -> None:
        if not self.markers or self.crash is not None:
            return
        try:
            with self.log.open("rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except OSError:  # not written yet
            return
        self._offset += len(data)
        *lines, self._partial = (self._partial + data).split(b"\n")
        for line in lines + [self._partial]:  # a line still being written counts once it holds a whole marker
            if any(marker in line for marker in self.markers):
                self.crash, self._seen_at = line.decode("utf-8", "replace").strip()[:500], time.monotonic()
                return

    def run(self) -> None:
        while not self.done.wait(self.interval):
            self._poll()
            if self._seen_at is not None and time.monotonic() - self._seen_at >= self.grace:
                self.reason = (f"the simulator reported a GPU crash ({self.crash}) and was still running "
                               f"{self.grace:.0f} s later")
                self.stop_run()
                return

    def finish(self) -> None:
        self.done.set()
        self.join(timeout=60)
        if not self.is_alive():  # a simulator that exited within one interval of its report
            self._poll()


def _refusal_of(attempt: Path) -> str | None:
    """The provider refusal the attempt's policy-fatal report records, if the evaluator's list knows it."""
    try:
        return runtime_config.provider_refusal(_json_or_none(attempt / runtime_config.FATAL_FILE))
    except OSError:  # no report (the usual case) or an unreadable one: the seal already classified the attempt
        return None


def _json_or_none(path: Path) -> Any:
    """A JSON file's content, or None if it is not JSON (an I/O error still raises, for ``guarded`` to retry)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _stop_group(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


# Evidence reads after a run retry transient I/O errors (a network volume's stale handles) this many times.
IO_RETRY_SECONDS = (0.5, 1.0, 2.0)
# A runner killed by a signal from outside (the host's OOM killer, an operator's kill): subprocess reports -N, a
# shell 128+N. The evaluator's own stops (the policy-closed watch, the wall clock) set a failure reason instead.
EXTERNAL_KILL_CODES = frozenset({-9, -15, 137, 143})


def _run_command(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int | None,
                 log_path: Path) -> tuple[int | None, str | None, float]:
    started = time.monotonic()
    with log_path.open("wb") as log:
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        except OSError as exc:
            log.write(f"runner launch failed: {exc}\n".encode())
            return None, f"runner launch failed: {exc}", time.monotonic() - started
        try:
            return process.wait(timeout=timeout), None, time.monotonic() - started
        except subprocess.TimeoutExpired:
            _stop_group(process)
            return process.returncode, "wall-clock timeout", time.monotonic() - started
        except BaseException:
            if process.poll() is None:
                _stop_group(process)
            if env.get(EXECUTION_ENV):  # the attempt stays unsealed; still free the GPU its tree holds
                _reap(env[EXECUTION_ENV])
            raise


def run_attempt(plan: AttemptPlan, scenario: Scenario, judge: Judge,
                frozen: dict[str, Any] | None, freeze_error: str | None, *,
                runner: Mapping[str, Any] | None = None) -> Path:
    recorder = EpisodeRecorder(plan, frozen or {"freeze_error": freeze_error})
    stage = {"launched": False}
    try:
        return _complete_attempt(plan, scenario, judge, recorder, freeze_error, runner, stage)
    except Exception as exc:
        if recorder.closed:
            raise
        reason = f"{type(exc).__name__}: {exc}"
        recorder.append("attempt_failed", {"reason": reason})
        # An I/O failure of the evaluator itself (a network volume dropping a file handle) is infrastructure. Before
        # the benchmark launched nothing the arm wrote exists yet, so any other exception is the evaluator's own
        # (harness audit ATTR-3); after launch it may come from the arm's own records (a malformed sidecar row), so it
        # stays the arm's, as before. Its name is in the reason either way.
        recorder.seal(NativeOutcome(False, False, None, None, None, None,
                                    f"attempt failed: {reason}"), "aborted", status_reason=reason,
                      failure_class="infrastructure" if isinstance(exc, OSError)
                      else "policy" if stage["launched"] else "harness")
        return plan.output


def _complete_attempt(plan: AttemptPlan, scenario: Scenario, judge: Judge,
                      recorder: EpisodeRecorder, freeze_error: str | None,
                      runner: Mapping[str, Any] | None = None, stage: dict[str, bool] | None = None) -> Path:
    attempt_id, output = plan.attempt_id, plan.output
    run_id = _execution_id(attempt_id)
    # Which runner (process on which host) executed this attempt; several may share one campaign volume. `compute` is
    # the GPU and driver nvidia-smi reports now, beside the compute the condition declared (harness audit COMP-1).
    recorder.append("execution", {"run_id": run_id, **({"runner": dict(runner)} if runner else {}),
                                  "compute": compute.live_gpu()})
    issues = list(scenario.preflight(plan))
    leftovers = getattr(scenario, "run_leftovers", None)
    if callable(leftovers):
        issues += [f"native output for execution {run_id} already exists: {path}" for path in leftovers(plan, run_id)]
    if freeze_error:
        issues.insert(0, freeze_error)
    if not issues:  # plan §1: no Codex episode starts above the frozen weekly quota
        issues = codex_quota.before_episode(plan.condition, recorder)
    if issues:
        recorder.append("preflight_failed", {"issues": issues})
        recorder.seal(NativeOutcome(False, False, None, None, None, None, "preflight failed"),
                      "preflight_failed", status_reason="; ".join(issues), failure_class="infrastructure")
        return output

    sidecar = output / "policy-events.jsonl"
    launch = scenario.launch(plan, run_id, sidecar)
    recorder.append("preflight_passed", {"checks": "scenario adapter preflight"})
    recorder.append("run_started", {"argv": launch.command, "cwd": launch.cwd,
                                    "environment_override_keys": sorted(launch.environment),
                                    **({"provenance": dict(launch.provenance)} if launch.provenance else {})})
    env = dict(os.environ)
    env.update(launch.environment)
    if env.get("OEH_SCORE_DIAGNOSTICS") == "1":
        env["OEH_SCORE_DIAGNOSTICS_DIR"] = str(output / "score-diagnostics")
    env[EXECUTION_ENV] = run_id
    runtime_events_path = getattr(scenario, "policy_runtime_events", None)
    runtime_events = runtime_events_path(plan, run_id) if callable(runtime_events_path) else None
    watch = _PolicyClosedWatch(sidecar, lambda: _reap(run_id), grace=POLICY_CLOSED_GRACE_SECONDS,
                               interval=WATCH_INTERVAL_SECONDS, runtime_events=runtime_events)
    crash_watch = _SimulatorCrashWatch(output / "runner.log", getattr(scenario, "crash_markers", ()),
                                       lambda: _reap(run_id), grace=SIMULATOR_CRASH_GRACE_SECONDS,
                                       interval=WATCH_INTERVAL_SECONDS)
    watch.start()
    crash_watch.start()
    if stage is not None:
        stage["launched"] = True
    try:
        rc, failure, elapsed = _run_command(list(launch.command), cwd=launch.cwd, env=env,
                                             timeout=launch.wall_seconds, log_path=output / "runner.log")
    finally:
        watch.finish()
        crash_watch.finish()
    failure = crash_watch.reason or watch.reason or failure
    recorder.append("run_stopped", {"returncode": rc, "failure": failure, "wall_seconds": elapsed})
    crash = crash_watch.crash
    if crash:
        recorder.append("simulator_crash", {"line": crash, "stopped_by_evaluator": crash_watch.reason is not None})
    reaped = _reap(run_id)  # whatever the run left behind, e.g. a simulator that escaped the process group
    if reaped:
        recorder.append("processes_reaped", {"execution": run_id, "processes": reaped})
    io_failures: list[str] = []

    def guarded(step: str, read: Callable[[], Any], default: Any = None) -> Any:
        """Evidence reads after the run survive a network volume's transient errors; one that keeps failing is an
        evidence issue of the evaluator (infrastructure), never a lost native result (review 2026-09-28, e14)."""
        for delay in IO_RETRY_SECONDS + (None,):
            try:
                return read()
            except OSError as exc:
                if delay is None:
                    io_failures.append(f"evaluator could not read {step}: {type(exc).__name__}: {exc}")
                    recorder.append("evidence_io_failure", {"step": step, "error": f"{type(exc).__name__}: {exc}"})
                    return default
                time.sleep(delay)

    guarded("the Codex quota after the episode", lambda: codex_quota.after_episode(plan.condition, recorder))
    guarded("runner.log", lambda: recorder.attach("runner_log", output / "runner.log"))
    if env.get("OEH_SCORE_DIAGNOSTICS") == "1":
        diagnostic_files = sorted((output / "score-diagnostics").glob("score-diagnostics-*.jsonl"))
        def attach_diagnostics():
            merged = output / "score-diagnostics.jsonl"
            with merged.open("wb") as dest:
                for path in diagnostic_files:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, dest)
            recorder.attach("score_diagnostics", merged)
        if diagnostic_files:
            guarded("score diagnostics", attach_diagnostics)
        else:
            recorder.append("score_diagnostics_missing", {"reason": "simulator hook produced no records"})
    no_session = None
    if serving.is_shared(plan.condition.compute):
        # The session the launcher leased: which service, and how long this attempt's calls queued behind others.
        shared_session = output / serving.SESSION_FILE
        record = guarded(serving.SESSION_FILE, lambda: _json_or_none(shared_session) if shared_session.is_file()
                         else None)
        recorder.append("serving", serving.summary(record, elapsed))
        if not (record or {}).get("lease"):  # no service, a full one, or one that is not the campaign's
            no_session = (record or {}).get("error") or "the launcher recorded no shared OpenWAM session"
        if record is not None:
            guarded(serving.SESSION_FILE, lambda: recorder.attach(serving.SESSION_ATTACHMENT, shared_session))
    refused = None
    fatal = guarded("the policy fatal report", lambda: (output / runtime_config.FATAL_FILE).is_file(), False)
    if fatal:
        guarded("the policy fatal report", lambda: recorder.attach("policy_fatal", output / runtime_config.FATAL_FILE))
        refused = runtime_config.provider_refusal(
            guarded("the policy fatal report", lambda: _json_or_none(output / runtime_config.FATAL_FILE)))
    runtime_missing: list[str] = []
    runtime_differences: list[str] = []
    expected_runtime = getattr(scenario, "expected_runtime", None)
    if callable(expected_runtime):
        expected_policy = getattr(scenario, "expected_policy_runtime", None)
        loaded = guarded("the runtime-config reports", lambda: runtime_config.load(
            output, expected_runtime(plan), expected_policy(plan) if callable(expected_policy) else None,
            serving.block(plan.condition.compute)["mode"]))
        if loaded is not None:
            effective, runtime_missing, runtime_differences = loaded
            recorder.append("runtime_config", {"effective": effective, "missing": runtime_missing,
                                               "differences": runtime_differences})
        for name, file in (("runtime_config_env", runtime_config.ENV_FILE),
                           ("runtime_config_policy", runtime_config.POLICY_FILE)):
            if guarded(file, lambda file=file: (output / file).is_file(), False):
                guarded(file, lambda name=name, file=file: recorder.attach(name, output / file))
    evidence_invalid_reasons: list[str] = []
    sidecar_summary: dict[str, Any] = {}
    try:
        sidecar_summary = guarded("the policy event sidecar", lambda: _import_sidecar(recorder, sidecar), {}) or {}
        recorder.append("evidence_summary", sidecar_summary)
    except (ValueError, json.JSONDecodeError) as exc:
        evidence_invalid_reasons.append(str(exc))
        recorder.append("evidence_invalid", {"reason": str(exc)})
    evidence_invalid_reasons += sidecar_summary.get("consistency_issues") or []
    if sidecar_summary.get("truncated_last_line"):
        evidence_invalid_reasons.append("the policy event sidecar ends in a truncated line: its writer stopped "
                                        "mid-event, so the attempt's last policy event is lost")
    oeh = plan.condition.policy.kind == "oeh"
    # OEH's cleanup after the official episode (the last acknowledgement, close_episode, the final drain) is evidence
    # transfer that direct never makes. Its failure, and the receipts it leaves missing at the end of the episode, are
    # a runner issue kept beside a valid native result, not a reason to count that result as the arm's failure
    # (harness audit ATTR-2). A receipt missing anywhere else stays an evidence issue.
    cleanup_gaps: list[str] = []
    final_cleanup = bool(FINAL_CLEANUP_STAGES & set(sidecar_summary.get("cleanup_stages") or ()))
    if oeh and sidecar_summary.get("cleanup_failures"):
        cleanup_gaps.append(f"{sidecar_summary['cleanup_failures']} OEH cleanup failure(s) "
                            f"({', '.join(sidecar_summary.get('cleanup_stages') or [])}): OEH runtime events after the "
                            "last drain may be lost (L13)")
    if oeh and sidecar_summary.get("unacknowledged_submissions"):
        gap = (f"{sidecar_summary['unacknowledged_submissions']} of {sidecar_summary['native_submissions']} native "
               "submissions have no OEH receipt")
        if final_cleanup and sidecar_summary.get("unacknowledged_tail_only"):
            cleanup_gaps.append(gap + " (the last ones, after a failed cleanup)")
        else:
            evidence_invalid_reasons.append(gap)

    def judged() -> NativeOutcome:
        try:
            return judge.read_native(plan, scenario.result_path(plan, run_id))
        except ValueError as exc:
            return NativeOutcome(False, False, None, None, None, None, str(exc))
    outcome = guarded("the native result", judged) or NativeOutcome(
        False, False, None, None, None, None, "native result unreadable (evaluator I/O failure)")
    if result_path := outcome.evidence_path:
        guarded("the native result", lambda: recorder.attach("native_result", result_path))
    additional = getattr(scenario, "additional_evidence", None)
    if callable(additional):
        for name, path in additional(plan).items():
            if guarded(name, path.is_file, False):
                guarded(name, lambda name=name, path=path: recorder.attach(name, path))
    available_evidence = {
        "native_result": "native_result" in recorder.attachments,
        "initial_observation": bool(sidecar_summary.get("initial_observation_sha256")),
        "proposed_actions": sidecar_summary.get("proposed_actions", 0) > 0,
        "executed_actions": sidecar_summary.get("executed_actions", 0) > 0,
        "oeh_admission": sidecar_summary.get("oeh_admissions", 0) > 0,
        "oeh_receipt": sidecar_summary.get("oeh_receipts", 0) > 0,
        "runner_log": "runner_log" in recorder.attachments,
        "score_diagnostics": "score_diagnostics" in recorder.attachments,
    }
    evidence_issues = io_failures + evidence_invalid_reasons + [
        f"missing required evidence: {name}" for name in plan.condition.evidence_requirements
        if not available_evidence.get(name, False)]
    # A benchmark may cross-check its own evaluator records (RoboTwin: every simulator step recorded).
    scenario_evidence = getattr(scenario, "evidence_issues", None)
    if callable(scenario_evidence):
        evidence_issues += [issue for issue in guarded("the benchmark's own records", lambda: scenario_evidence(plan),
                                                       []) or [] if issue not in evidence_issues]
    # What went wrong with the run itself. A valid native judgment of this attempt stands anyway (the benchmark
    # judged the episode; review 2026-09-28, e1): the problem is kept as runner_issue and shown in the tables.
    runner_issue = failure or (f"runner exited {rc}" if rc != 0 else None)
    if crash and crash_watch.reason is None:  # the simulator exited (or was stopped otherwise) after its report
        runner_issue = "; ".join(filter(None, (runner_issue, f"the simulator reported a GPU crash: {crash}")))
    if refused:
        runner_issue = "; ".join(filter(None, (
            runner_issue, f"a hosted model's provider refused the operator's account, key, model or budget ({refused})")))
    # The official loop ended its episode (oeh_policy.deploy's row), OEH's final cleanup then recorded a failure, and
    # no valid native result followed with nothing else wrong: the cleanup lost the result, not the arm's episode
    # (harness audit ATTR-1). Any other cause (a wall-clock or watch stop, a crash, a non-zero exit, an unreadable
    # result) is judged as it would be for direct, which has no such cleanup.
    cleanup_lost = (oeh and bool(sidecar_summary.get("episode_ended")) and final_cleanup and not outcome.valid
                    and runner_issue is None and not io_failures)
    # The policy server reported it could serve no episode and none started: a start-up fault of the harness (the OEH
    # runtime, its kernel or a teacher preflight), not a judged episode (ATTR-3). A provider refusal is handled above.
    never_started = bool(fatal) and not sidecar_summary.get("native_submissions") and not outcome.valid
    launch_failed = rc is None and bool(failure) and failure.startswith("runner launch failed")
    external_kill = failure is None and rc in EXTERNAL_KILL_CODES  # the watch and the wall clock set `failure`
    if runtime_differences:
        # The entry point refuses to start on these, so the runner's exit code is secondary: never started.
        status, reason, failure_class = "preflight_failed", "; ".join(runtime_differences), "infrastructure"
    elif refused:
        # The operator's account, key or budget ended the episode, whatever the benchmark then judged: its client may
        # still judge the cut episode, so a valid native result does not stand here (R4). The rule reads the refusal,
        # never the outcome (R3); the native outcome stays in the record.
        status, reason, failure_class = "aborted", runner_issue, "infrastructure"
    elif no_session and not outcome.valid:
        # Shared serving gave this attempt no session: the pod's serving, not the arm, kept the episode from running.
        status, reason, failure_class = "aborted", "; ".join(filter(None, (
            f"no shared OpenWAM session: {no_session}", runner_issue))), "infrastructure"
    elif outcome.valid and not evidence_issues and not runtime_missing:
        status, reason, failure_class = "completed", None, None
    elif not outcome.valid and (outcome.reason or "").startswith(NATIVE_VOID):
        # The benchmark voided the episode (review 2026-09-28, P1-B): neither arm's failure; panel60 excludes it.
        status, reason, failure_class = "unjudged", outcome.reason, "benchmark_void"
    elif not outcome.valid and sidecar_summary.get(serving.EVIDENCE["transport_failure"]):
        status, reason, failure_class = "aborted", "shared OpenWAM inference transport failed", "infrastructure"
    elif cleanup_lost:
        status, reason, failure_class = "aborted", "; ".join(filter(None, (
            "the official episode ended, then its native result was lost during OEH cleanup", runner_issue,
            outcome.reason))), "cleanup_lost"
    elif never_started and not (launch_failed or external_kill or crash):
        status, reason, failure_class = "aborted", "; ".join(filter(None, (
            "the policy server could serve no episode and no native step was taken", runner_issue))), "harness"
    elif runner_issue:
        status, reason = "aborted", runner_issue
        failure_class = "infrastructure" if launch_failed or external_kill or crash else "policy"
    elif runtime_missing:
        status, reason, failure_class = "preflight_failed", "; ".join(runtime_missing), "policy"
    elif not outcome.valid:
        status, reason = "unjudged", outcome.reason or "native judgment invalid"
        failure_class = "infrastructure" if io_failures else "policy"
    else:
        status, reason = "invalid_evidence", "; ".join(evidence_issues)
        failure_class = "infrastructure" if io_failures else "policy"
    # A cleanup gap is kept with the runner's own issue; it decides no status (a gap elsewhere is an evidence issue).
    recorder.seal(outcome, status, status_reason=reason, evidence_issues=[] if status == "completed" else evidence_issues,
                  failure_class=failure_class, runner_issue="; ".join(filter(None, (runner_issue, *cleanup_gaps))) or None)
    return output


def _visible(report: dict[str, Any], split: str) -> dict[str, Any]:
    """What a caller sees mid-campaign: a sealed split shows attempt statuses only until all are recorded."""
    if split != "sealed" or report["all_attempts_recorded"]:
        return report
    return {"schema": report["schema"], "benchmark": report["benchmark"], "split": split, "task": report["task"],
            "all_attempts_recorded": False,
            "withheld": "native outcomes, comparisons and aggregates stay closed until every planned attempt "
                        "is recorded",
            "attempts": [{key: row[key] for key in ("attempt_id", "seed", "condition", "status")}
                         for row in report["attempts"]]}


_ABSENT = object()
SHOWN_DIFFERENCES = 8


def _identity_differences(recorded: Any, current: Any, path: str = "") -> list[str]:
    """Where a campaign directory's recorded identity and the current one part: the paths of the differing values,
    hashed files named, so a refusal tells an evaluator update from an edited config or a changed frozen file."""
    if not (isinstance(recorded, dict) and isinstance(current, dict)):
        return [path] if recorded != current else []
    found = []
    for key in sorted(set(recorded) | set(current), key=str):
        if key == "frozen_sha256":  # the hash of `frozen`, which is compared itself
            continue
        old, new = recorded.get(key, _ABSENT), current.get(key, _ABSENT)
        if old == new:
            continue
        label = f"{path}[{key}]" if "/" in str(key) else f"{path}.{key}" if path else str(key)
        if old is _ABSENT or new is _ABSENT:
            found.append(f"{label} ({'added' if old is _ABSENT else 'removed'})")
        else:
            found += _identity_differences(old, new, label)
    return found


def run_campaign(config: CampaignAdapterConfig, output: Path, *, stop_after: int | None = None,
                 conditions: Sequence[str] | None = None, should_stop: Callable[[], bool] | None = None,
                 on_attempt: Callable[[dict[str, Any]], None] | None = None,
                 runner: Mapping[str, Any] | None = None,
                 order: Mapping[int, Sequence[str]] | None = None) -> dict[str, Any]:
    """Run every planned attempt that is not sealed yet; sealed attempts are reused, never re-run.

    ``conditions`` limits which planned conditions run now without changing the campaign
    identity. ``should_stop()`` is asked before each new attempt is launched and after each
    attempt; True ends the campaign without starting another. ``on_attempt(interim)`` sees the
    report after each attempt. A sealed split returns and passes statuses only until every
    planned attempt is recorded; then report.json is written. ``runner`` (runner_id, host,
    pid) is recorded in each new attempt's execution event. An attempt a hosted model's provider refused
    (PROVIDER-REFUSAL) ends the campaign once it seals: no later attempt could use that key or budget, and the
    returned report says so under ``provider_refusal``. ``order`` maps a seed to the order its conditions run in
    (a permutation of the planned conditions; the matrix lock records a seeded one per case); a seed it leaves out
    runs them in the configured order.
    """
    if config.split == "sealed" and stop_after is not None:
        raise ValueError("sealed campaigns cannot be partially revealed with stop_after")
    selected = list(config.conditions) if conditions is None else list(conditions)
    if set(selected) - set(config.conditions):
        raise ValueError(f"unknown conditions: {sorted(set(selected) - set(config.conditions))}")
    order = dict(order or {})
    for seed, ids in order.items():
        if seed not in config.seeds or sorted(ids) != sorted(config.conditions):
            raise ValueError(f"order for seed {seed} must be a permutation of the planned conditions "
                             f"{list(config.conditions)} for a planned seed, got {list(ids)}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "attempts").mkdir(exist_ok=True)
    try:
        shared_frozen, shared_error = config.freeze_shared(), None
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        shared_frozen, shared_error = None, f"shared freeze failed: {exc}"
    condition_frozen = {}
    condition_errors = {}
    for condition_id, condition in config.conditions.items():
        try:
            condition_frozen[condition_id] = config.freeze_condition(condition)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            condition_errors[condition_id] = f"condition freeze failed: {exc}"
    frozen_campaign = {"shared": shared_frozen, "conditions": condition_frozen}
    identity = {"schema": "oeh.eval.campaign.v2", "benchmark": config.benchmark,
        "benchmark_settings": plain(config.benchmark_settings), "config_sha256": hashlib.sha256(
        config.source_file.read_bytes()).hexdigest(), "split": config.split, "task": config.task,
        "seeds": list(config.seeds), "conditions": list(config.conditions),
        "condition_specs": {key: plain(value) for key, value in config.conditions.items()},
        "comparisons": [plain(value) for value in config.comparisons],
        "frozen": frozen_campaign, "frozen_sha256": hashlib.sha256(encoded(frozen_campaign)).hexdigest(),
        "shared_freeze_error": shared_error, "condition_freeze_errors": condition_errors}
    manifest = output / "campaign.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        if recorded != identity:
            differences = _identity_differences(recorded, identity) or ["the identity as a whole"]
            shown = "; ".join(differences[:SHOWN_DIFFERENCES]) + (
                f"; and {len(differences) - SHOWN_DIFFERENCES} more" if len(differences) > SHOWN_DIFFERENCES else "")
            raise ValueError(f"campaign config changed; use a new output directory. Differs from {manifest}: "
                             f"{shown}")
    else:
        atomic_json(manifest, identity)
    scenario, judge = config.make_scenario(), config.make_judge()
    completed = 0
    for seed in config.seeds:
        pending = [condition for condition in order.get(seed, config.conditions) if condition in selected]
        while pending:
            # Finish a partially observed comparison before choosing the next independent condition; among the
            # conditions that would, the first in this seed's order.
            interim = campaign_report(output, write=config.split == "development")
            observed = {(row["seed"], row["condition"]) for row in interim["attempts"]}
            condition = next((side for side in pending
                              if any((seed, other) in observed for comparison in config.comparisons
                                     for one, other in ((comparison.left, comparison.right),
                                                        (comparison.right, comparison.left)) if one == side)),
                             pending[0])
            pending.remove(condition)
            path = output / "attempts" / _attempt_id(config.task, seed, condition)
            refused = None
            if path.exists():
                validate_record(path)
            else:
                if should_stop is not None and should_stop():
                    return _visible(interim, config.split)
                plan = AttemptPlan(_attempt_id(config.task, seed, condition), config.split,
                                   config.scenario(seed, condition), config.conditions[condition], path)
                frozen = {"shared": shared_frozen, "condition": condition_frozen.get(condition)}
                freeze_error = "; ".join(error for error in
                                         (shared_error, condition_errors.get(condition)) if error) or None
                # Without a runner the call is unchanged for every existing caller.
                run_attempt(plan, scenario, judge, frozen, freeze_error, **({"runner": runner} if runner else {}))
                completed += 1
                refused = _refusal_of(path)
            interim = campaign_report(output, write=config.split == "development")
            if on_attempt is not None:
                on_attempt(_visible(interim, config.split))
            if refused:
                return {**_visible(interim, config.split), "provider_refusal": refused}
            if stop_after is not None and completed >= stop_after:
                return interim
            if should_stop is not None and should_stop():
                return _visible(interim, config.split)
    final = campaign_report(output, write=config.split == "development")
    if config.split == "sealed" and final["all_attempts_recorded"]:
        final = campaign_report(output)  # a sealed report opens only now that every attempt is recorded
    return _visible(final, config.split)
