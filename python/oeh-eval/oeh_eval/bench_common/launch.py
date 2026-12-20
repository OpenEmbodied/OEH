"""An attempt launcher's process handling, the same for every benchmark that starts an OpenWAM server and a client.

A free loopback port; the server's environment; one WebSocket ping the way OpenWAM's client sends it and the wait for
it; SIGTERM/SIGINT held across a fork; children in their own process group that die with the launcher; the stop of
every group within a grace period; and, with shared OpenWAM serving, the lease of a session of the GPU's service.

Moved unchanged from `oeh_eval.robotwin_launch`, which re-exports every name; RoboTwin's own launcher (its spec
schema, `policy_config.yml`, the client's environment and `launch`) stays there.
"""

from __future__ import annotations

import inspect
import json
import os
from contextlib import contextmanager
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any

HOST = "127.0.0.1"


class Stopped(Exception):
    """The campaign's wall-clock limit (SIGTERM) or an operator (SIGINT) stopped the attempt."""


def free_port(host: str = HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


def server_environment(spec: dict[str, Any], base: dict[str, str]) -> dict[str, str]:
    """The OpenWAM server's environment: this process's, minus what only the client may see (a Codex login)."""
    server = spec["server"]
    env = {key: value for key, value in base.items() if key not in server.get("unset", [])}
    env.update(server["environment"])
    return env


def probe(url: str, timeout: float) -> dict[str, Any] | None:
    """One WebSocket ping the way OpenWAM's client sends it; a TCP connect when websockets is absent."""
    try:
        from websockets.sync.client import connect
    except ImportError:
        host, port = url.rsplit("/", 1)[-1].rsplit(":", 1)
        socket.create_connection((host, int(port)), timeout=timeout).close()
        return {"type": "tcp_open"}
    options = {"open_timeout": timeout, "max_size": None, "compression": None, "ping_interval": None, "proxy": None}
    supported = set(inspect.signature(connect).parameters)
    with connect(url, **{key: value for key, value in options.items() if key in supported}) as websocket:
        websocket.send(json.dumps({"type": "ping"}))
        try:
            raw = websocket.recv(timeout=timeout)
        except TypeError:
            raw = websocket.recv()
    reply = json.loads(raw)
    return reply if isinstance(reply, dict) and reply.get("type") == "pong" else None


def wait_ready(server: subprocess.Popen, url: str, limit: float) -> tuple[dict[str, Any] | None, float, str | None]:
    started = time.monotonic()
    while time.monotonic() - started < limit:
        if server.poll() is not None:
            return None, time.monotonic() - started, f"policy server exited {server.returncode} before it was ready"
        try:
            reply = probe(url, 5.0)
            if reply is not None:
                return reply, time.monotonic() - started, None
        except (OSError, ValueError, TimeoutError):
            pass
        except Exception as exc:  # websockets raises its own handshake/closure types while the port opens
            if type(exc).__module__.split(".")[0] != "websockets":
                raise
        time.sleep(1.0)
    return None, time.monotonic() - started, f"policy server not ready within {limit:.0f} s"


STOP_SIGNALS = {signal.SIGTERM, signal.SIGINT}


@contextmanager
def held_signals():
    """Defer SIGTERM/SIGINT across a fork and the assignment of its Popen, so no child goes untracked."""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _child_setup() -> None:
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)  # the mask held around fork is inherited
    if sys.platform.startswith("linux"):
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def spawn(argv: list[str], *, cwd: str, env: dict[str, str], stdout: Any) -> subprocess.Popen:
    """Own process group (so the whole tree can be stopped) that dies with this launcher on Linux.

    No terminal input: a prompt fails at once instead of waiting out the wall-clock limit.
    """
    return subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                            stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_child_setup)


def _signal_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)  # the whole group, stray children too, even after the leader exited
    except (ProcessLookupError, PermissionError):
        pass


def stop_all(processes: list[subprocess.Popen | None], grace: float) -> list[int | None]:
    """SIGTERM every group at once, wait up to `grace` in total, then SIGKILL whatever is left.

    Well inside the campaign's own 15 s between SIGTERM and SIGKILL of this launcher.
    """
    live = [process for process in processes if process is not None]
    for process in live:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace
    for process in live:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in live:
        _signal_group(process, signal.SIGKILL)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    return [process.poll() if process is not None else None for process in processes]


def _say(message: str) -> None:
    # The prefix stays the one _lease printed under before the move (it lived in oeh_eval.robotwin_launch): every
    # launcher's runner.log shows a refused lease with it, so these log bytes do not change.
    print(f"[oeh_eval.robotwin_launch] {message}", flush=True)


def _lease(spec: dict[str, Any], output: Path):
    """A session of this GPU's shared OpenWAM service, or None (recorded in openwam-session.json)."""
    from .. import runtime_config, serving

    lease = serving.Lease(Path(spec["serving"]["manifest"]), spec["serving"]["attempt"])
    try:
        lease.acquire()
        expected = json.loads(spec["server"]["environment"].get(runtime_config.EXPECTED_POLICY_ENV) or "{}")
        runtime_config.report_shared_session(lease.manifest["identity"], lease.ack, expected)
        return lease
    except Exception as exc:  # noqa: BLE001 - no session, a refused lease or a mismatched service: no episode
        _say(f"no shared OpenWAM session: {type(exc).__name__}: {exc}")
        lease.release()
        serving.write_record(output, {**lease.record, "error": f"{type(exc).__name__}: {exc}", "lease": None})
        return None
