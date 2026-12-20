"""One RoboTwin attempt is two processes: OpenWAM's WebSocket policy server and the RoboTwin client.

`python -m oeh_eval.robotwin_launch <attempt>/robotwin-launch.json` (written by the RoboTwin
scenario) starts the server in the OpenWAM env on a free loopback port (the spec's argv, `{port}`
filled in), with its output in `policy-server.log`; waits until it answers a WebSocket ping; writes the official
`benchmarks/robotwin/policy_config.yml` with that host and port the way `single_eval.sh` does;
runs the client in the RoboTwin env with `single_eval.sh`'s environment and argument order, its
output on this process's stdout (the campaign's `runner.log`); then stops the server and exits
with the client's status. `launcher.json` records ports, commands, timings and exit codes.

With shared OpenWAM serving the spec carries `serving` (the host's service manifest and the attempt id): no server is
started; the launcher leases a session of the GPU's shared service for the attempt, reports that service's build
arguments as the attempt's runtime config (refusing on a campaign mismatch), writes the session's host and port into
`policy_config.yml` the same way, and writes the lease and its release summary to `openwam-session.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
import time
from typing import Any

# The process handling every benchmark's launcher shares moved to the bench.adapter common layer (plugin protocol
# R1.3); re-exported here, so the old import path keeps every name.
from .bench_common.launch import (HOST, STOP_SIGNALS, Stopped, _child_setup, _lease, _signal_group,  # noqa: F401
                                  free_port, held_signals, probe, server_environment, spawn, stop_all, wait_ready)
from .record import atomic_json

SCHEMA = "oeh.eval.robotwin_launch.v1"


def runtime_policy_config(template: str, host: str, port: int) -> str:
    """`single_eval.sh`: sed -e 's/^host:.*/host: "<host>"/' -e 's/^port:.*/port: <port>/'."""
    text = re.sub(r"(?m)^host:.*$", f'host: "{host}"', template)
    return re.sub(r"(?m)^port:.*$", f"port: {port}", text)


def client_environment(spec: dict[str, Any], base: dict[str, str]) -> dict[str, str]:
    """`single_eval.sh`'s exports for the RoboTwin process, plus the campaign's attempt variables."""
    client = spec["client"]
    env = {key: value for key, value in base.items() if key not in client.get("unset", [])}
    env.update(client["environment"])
    env["PYTHONPATH"] = ":".join([*client["pythonpath"], base.get("PYTHONPATH", "")])
    env.setdefault("MPLCONFIGDIR", os.path.join(base.get("TMPDIR", "/tmp"), "matplotlib"))
    if not base.get("__EGL_VENDOR_LIBRARY_FILENAMES") and not base.get("__EGL_VENDOR_LIBRARY_DIRS"):
        # maybe_configure_sapien_egl: SAPIEN's EGL ICD inside the RoboTwin env, when present.
        icd = (Path(client["python"]).parent.parent / "lib/python3.10/site-packages/sapien/vulkan_library"
               / "10_nvidia.json")
        if icd.is_file():
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
    return env


def say(message: str) -> None:
    print(f"[oeh_eval.robotwin_launch] {message}", flush=True)


def launch(spec: dict[str, Any]) -> int:
    output, server_spec, client_spec = Path(spec["output"]), spec["server"], spec["client"]
    grace = float(spec.get("teardown_seconds", 5))
    host, port = HOST, free_port()
    report: dict[str, Any] = {"schema": SCHEMA, "attempt_id": spec["attempt_id"], "host": host, "port": port,
                              "started_wall_ns": time.time_ns()}
    server = client = lease = None
    status = 1
    stopping: list[str] = []

    def interrupt(signum, frame):
        if not stopping:  # once: a second signal must not interrupt the teardown
            stopping.append(signal.Signals(signum).name)
            raise Stopped(stopping[0])

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        if spec.get("serving") is not None:
            lease = _lease(spec, output)
            report["serving"] = {"session": (lease.ack or {}).get("session") if lease else None,
                                 "service_id": (lease.ack or {}).get("service_id") if lease else None}
            if lease is None:
                status = 4
                return status
            host, port = lease.host, lease.port
            report.update(host=host, port=port)
            pong = probe(f"ws://{host}:{port}", 5.0)
            if pong is None:
                say(f"the shared session on ws://{host}:{port} did not answer a ping")
                status = 3
                return status
            say(f"shared OpenWAM session {lease.ack['session']} on ws://{host}:{port}")
        else:
            server_argv = [part.replace("{port}", str(port)) for part in server_spec["argv"]]
            report["server"] = {"argv": server_argv}
            say(f"policy server: {shlex.join(server_argv)}")
            with (output / server_spec["log"]).open("ab") as log, held_signals():
                server = spawn(server_argv, cwd=server_spec["cwd"], env=server_environment(spec, dict(os.environ)),
                               stdout=log)
            report["server"]["pid"] = server.pid
            pong, waited, failure = wait_ready(server, f"ws://{HOST}:{port}", float(server_spec["ready_seconds"]))
            report["server"].update(ready_seconds=round(waited, 3), pong=pong, failure=failure)
            if pong is None:
                say(f"{failure}; see {server_spec['log']}")
                status = 3
                return status
            say(f"policy server ready on ws://{HOST}:{port} after {waited:.1f} s")
        config = output / client_spec["runtime_policy_config"]
        template = Path(client_spec["policy_config_template"]).read_text(encoding="utf-8")
        config.write_text(runtime_policy_config(template, host, port), encoding="utf-8")
        client_argv = [*client_spec.get("prefix", []), client_spec["python"], "-m", client_spec["module"],
                       "--config", str(config), "--overrides"]
        for key, value in client_spec["overrides"]:
            client_argv += [f"--{key}", str(value)]
        report["client"] = {"argv": client_argv}
        say(f"client: {shlex.join(client_argv)}")
        started = time.monotonic()
        with held_signals():
            client = spawn(client_argv, cwd=client_spec["cwd"], env=client_environment(spec, dict(os.environ)),
                           stdout=None)
        report["client"]["pid"] = client.pid
        status = client.wait()
        report["client"].update(returncode=status, seconds=round(time.monotonic() - started, 3))
        say(f"client exited {status}")
        return status
    except Stopped as exc:
        report["stopped"] = str(exc)
        say(f"stopped by {exc}")
        status = 128 + int(getattr(signal, str(exc), signal.SIGTERM))
        return status
    finally:
        stopping.append("teardown")
        client_code, server_code = stop_all([client, server], grace)
        if client is not None:
            report["client"]["returncode_after_stop"] = client_code
        if server is not None:
            report["server"]["returncode_after_stop"] = server_code
            say(f"policy server stopped ({server_code})")
        if lease is not None:
            from . import serving
            lease.release()
            serving.write_record(output, lease.record)
            report["serving"].update(release=lease.released, release_error=lease.release_error)
        report.update(status=status, finished_wall_ns=time.time_ns())
        atomic_json(output / "launcher.json", report)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("usage: python -m oeh_eval.robotwin_launch <robotwin-launch.json>")
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise SystemExit(f"expected a {SCHEMA} launch spec")
    return launch(spec)


if __name__ == "__main__":
    raise SystemExit(main())
