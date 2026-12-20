"""One LIBERO-family attempt: a policy server plus the official single_eval.py client.

    python -m oeh_eval.libero_launch '<launch plan JSON>'

The campaign runs this as the attempt command, so the plan (both argv lists, their
working directories and environment overrides) is recorded in `run_started`. It
starts the server on a free local port, waits until it answers a WebSocket ping,
runs the client, stops the server and exits with the client's status. Both
children inherit this process's stdout/stderr, so all output lands in
`runner.log`. `{port}` in an argv element is replaced by the chosen port.

With shared OpenWAM serving the plan carries `serving` (the host's service manifest
and the attempt id): the launcher leases a session of that service for the whole
attempt, reports the service's build arguments as the attempt's runtime config
(refusing on a campaign mismatch), and fills `{openwam_host}` / `{openwam_port}`
with the session's address. The direct condition then has no server of its own:
the official client connects to the session itself (`{port}` is the session port).
The OEH condition's policy server still runs, without weights, and talks to the
session. The lease and its release summary are written to `openwam-session.json`.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Mapping

SCHEMA = "oeh.eval.libero_launch.v1"
SERVER_NOT_READY = 70
SERVER_EXITED = 71
NO_SESSION = 72


def _say(message: str) -> None:
    print(f"[oeh-eval libero-launch] {message}", flush=True)


def free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def ready(host: str, port: int, timeout: float = 2.0) -> bool:
    """Application-level ping, as the official scheduler's readiness check does."""
    try:
        from websockets.sync.client import connect
    except ImportError:  # the official launcher's own fallback: a listening port is ready
        try:
            socket.create_connection((host, port), timeout=timeout).close()
            return True
        except OSError:
            return False
    options = {"open_timeout": timeout, "close_timeout": timeout, "ping_interval": None, "proxy": None}
    supported = set(inspect.signature(connect).parameters)
    try:
        with connect(f"ws://{host}:{port}", **{k: v for k, v in options.items() if k in supported}) as ws:
            ws.send(json.dumps({"type": "ping"}))
            try:
                raw = ws.recv(timeout=timeout)
            except TypeError:  # websockets < 13
                raw = ws.recv()
        reply = json.loads(raw)
        return isinstance(reply, dict) and reply.get("type") == "pong"
    except Exception:
        return False


def _child_env(overrides: Mapping[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for key, value in overrides.items():
        if key == "PYTHONPATH" and os.environ.get("PYTHONPATH"):
            value = value + os.pathsep + os.environ["PYTHONPATH"]
        env[str(key)] = str(value)
    return env


def _start(role: str, spec: Mapping[str, Any], port: int, fill: Mapping[str, str] | None = None) -> subprocess.Popen:
    argv = []
    for item in spec["argv"]:
        item = str(item).replace("{port}", str(port))
        for key, value in (fill or {}).items():
            item = item.replace("{" + key + "}", value)
        argv.append(item)
    _say(f"{role}: {shlex.join(argv)}")
    return subprocess.Popen(argv, cwd=spec.get("cwd"), env=_child_env(spec.get("env", {})),
                            start_new_session=True)


def _stop(process: subprocess.Popen | None, grace: float) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def validate(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} launch plan")
    shared = plan.get("serving")
    if shared is not None and (not isinstance(shared, dict) or not isinstance(shared.get("manifest"), str)
                               or not isinstance(shared.get("attempt"), str)):
        raise ValueError("launch plan serving needs the service manifest and the attempt id")
    # The direct condition on a shared service has no server: the official client talks to the session.
    for role in ("client",) if shared is not None and plan.get("server") is None else ("server", "client"):
        spec = plan.get(role)
        if not isinstance(spec, dict) or not isinstance(spec.get("argv"), list) or not spec["argv"]:
            raise ValueError(f"launch plan {role} needs an argv list")
        if not isinstance(spec.get("env", {}), dict):
            raise ValueError(f"launch plan {role} env must be an object")
    if not isinstance(plan.get("host"), str) or type(plan.get("ready_seconds")) is not int \
            or plan["ready_seconds"] < 1:
        raise ValueError("launch plan needs host and positive integer ready_seconds")
    return plan


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: python -m oeh_eval.libero_launch '<launch plan JSON>'")
    plan = validate(json.loads(args[0]))
    host = plan["host"]
    server = client = lease = None

    def terminate(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)  # run the finally clause: no orphaned server or client

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        fill: dict[str, str] = {}
        if plan.get("serving") is not None:
            lease = _lease(plan["serving"])
            if lease is None:
                return NO_SESSION
            fill = {"openwam_host": lease.host, "openwam_port": str(lease.port)}
        if plan.get("server") is None:  # the official client on the shared session
            port = lease.port
            if not ready(lease.host, port):
                _say(f"the shared session on {lease.host}:{port} did not answer a ping")
                return SERVER_NOT_READY
        else:
            port = free_port(host)
            server = _start("server", plan["server"], port, fill)
            deadline = time.monotonic() + plan["ready_seconds"]
            while not ready(host, port):
                if server.poll() is not None:
                    _say(f"server exited with {server.returncode} before it answered a ping")
                    return SERVER_EXITED
                if time.monotonic() > deadline:
                    _say(f"server did not answer a ping on {host}:{port} within {plan['ready_seconds']}s")
                    return SERVER_NOT_READY
                time.sleep(0.25)
            _say(f"server ready on {host}:{port}")
        client = _start("client", plan["client"], port, fill)
        code = client.wait()
        _say(f"client exited with {code}")
        return code
    finally:
        _stop(client, 0)
        if plan.get("server") is not None:
            _stop(server, float(plan["server"].get("grace_seconds", 0)))
            if server is not None:
                _say(f"server stopped with {server.returncode}")
        if lease is not None:
            _release(lease)


def _record_dir() -> Path:
    return Path(os.environ["OEH_EVAL_EVENTS"]).parent if os.environ.get("OEH_EVAL_EVENTS") else Path.cwd()


def _lease(spec: Mapping[str, Any]):
    """A session of this GPU's shared OpenWAM service for the whole attempt, or None (recorded) when there is none
    or the service is not the campaign's."""
    from . import runtime_config, serving

    lease = serving.Lease(Path(spec["manifest"]), spec["attempt"])
    try:
        lease.acquire()
        _say(f"leased shared OpenWAM session {lease.ack['session']} on {lease.host}:{lease.port} "
             f"(service {lease.ack['service_id']}, {lease.ack['open_sessions']} open)")
        runtime_config.report_shared_session(lease.manifest["identity"], lease.ack)
        return lease
    except Exception as exc:  # noqa: BLE001 - no session, a refused lease or a mismatched service: no episode
        _say(f"no shared OpenWAM session: {type(exc).__name__}: {exc}")
        lease.release()
        serving.write_record(_record_dir(), {**lease.record, "error": f"{type(exc).__name__}: {exc}",
                                             "lease": None})
        return None


def _release(lease) -> None:
    from . import serving

    lease.release()
    summary = lease.released or {}
    _say(f"released the shared session: {summary.get('generates')} generates, "
         f"{summary.get('queue_ms_total')} ms queued, {summary.get('gpu_ms_total')} ms on the GPU"
         + (f" (release failed: {lease.release_error})" if lease.release_error else ""))
    serving.write_record(_record_dir(), lease.record)


if __name__ == "__main__":
    raise SystemExit(main())
