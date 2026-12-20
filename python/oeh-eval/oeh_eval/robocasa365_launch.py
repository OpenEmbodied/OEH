"""One RoboCasa365 attempt is two processes: OpenWAM's WebSocket policy server and the RoboCasa365 client.

`python -m oeh_eval.robocasa365_launch <attempt>/robocasa365-launch.json` (written by the RoboCasa365 scenario) does
what OpenWAM's ``benchmarks/robocasa365/run_eval.sh`` does for one task, the way ``single_eval.sh`` starts the client:
it starts the server in the OpenWAM env on a free loopback port (the spec's argv, ``{port}`` filled in), with its
output in ``policy-server.log``; waits until it answers a WebSocket ping; writes the attempt's copy of the pinned
``policy_config.yml`` with the case's ``seed`` and ``num_trials: 1`` (the README's way to change the trial count:
copy the file, edit it, point the loop at the copy; every other line is the pinned file's); runs the client in the
RoboCasa365 env with ``single_eval.sh``'s environment and arguments (``--config <copy> --task T --split S --host H
--port P``), its output on this process's stdout (the campaign's ``runner.log``); then stops the server and exits
with the client's status. ``launcher.json`` records ports, commands, timings and exit codes.

With shared OpenWAM serving the spec carries ``serving`` (the service's manifest, or a pool's directory, and the
attempt id), as RoboTwin's launcher reads it: no server is started; the launcher leases a session of the shared service
for the attempt (``robotwin_launch._lease``: the service's build arguments are reported as the attempt's runtime config
and a campaign mismatch refuses), gives the client the session's host and port, and writes the lease and its release
summary to ``openwam-session.json``.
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
from typing import Any, Mapping

from .record import atomic_json
from .bench_common.launch import (Stopped, _lease, free_port, held_signals, probe, server_environment, spawn,
                                  stop_all, wait_ready)

SCHEMA = "oeh.eval.robocasa365_launch.v1"
HOST = "127.0.0.1"
# The policy_config.yml lines the attempt's copy sets (each a top-level `key: value` line of the pinned file).
CONFIG_LINES = ("seed", "num_trials")


def runtime_policy_config(template: str, values: Mapping[str, Any]) -> str:
    """The pinned ``policy_config.yml`` with each top-level line in ``values`` set (``key: value``); every key must be
    exactly one such line of the pinned file."""
    text = template
    for key, value in values.items():
        if key not in CONFIG_LINES:
            raise ValueError(f"the launcher sets only {list(CONFIG_LINES)} in policy_config.yml, not {key!r}")
        if type(value) is not int:
            raise ValueError(f"policy_config.yml {key} must be an integer, got {value!r}")
        text, count = re.subn(rf"(?m)^{key}:.*$", f"{key}: {value}", text)
        if count != 1:
            raise ValueError(f"the pinned policy_config.yml has {count} top-level `{key}:` lines, expected one")
    return text


def client_argv(client: Mapping[str, Any], config: Path, port: int, host: str = HOST) -> list[str]:
    """``single_eval.sh``'s arguments, through the condition's entry module (after the campaign's argv prefix, as the
    RoboTwin launcher runs its client)."""
    return [*client.get("prefix", []), client["python"], "-m", client["module"], "--config", str(config),
            "--task", client["task"], "--split", client["split"], "--host", host, "--port", str(port)]


def client_environment(spec: Mapping[str, Any], base: Mapping[str, str]) -> dict[str, str]:
    """``single_eval.sh``'s exports for the RoboCasa365 process (the OpenWAM root and the loop's folder first on
    PYTHONPATH, EGL rendering on the attempt's GPU), plus the campaign's attempt variables."""
    client = spec["client"]
    env = {key: value for key, value in base.items() if key not in client.get("unset", [])}
    env.update(client["environment"])
    env["PYTHONPATH"] = ":".join(item for item in [*client["pythonpath"], base.get("PYTHONPATH", "")] if item)
    return env


def say(message: str) -> None:
    print(f"[oeh_eval.robocasa365_launch] {message}", flush=True)


def launch(spec: dict[str, Any]) -> int:
    output, server_spec, client_spec = Path(spec["output"]), spec["server"], spec["client"]
    grace = float(spec.get("teardown_seconds", 5))
    host, port = HOST, free_port(HOST)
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
        # The attempt's policy_config.yml first: a pinned file the launcher cannot edit as declared stops the attempt
        # before any process starts.
        config = output / client_spec["runtime_policy_config"]
        template = Path(client_spec["policy_config_template"]).read_text(encoding="utf-8")
        config.write_text(runtime_policy_config(template, client_spec["config"]), encoding="utf-8")
        if spec.get("serving") is not None:
            lease = _lease(spec, output)
            report["serving"] = {"session": (lease.ack or {}).get("session") if lease else None,
                                 "service_id": (lease.ack or {}).get("service_id") if lease else None}
            if lease is None:
                say(f"no shared OpenWAM session; see {output / 'openwam-session.json'}")
                status = 4
                return status
            host, port = lease.host, lease.port
            report.update(host=host, port=port)
            if probe(f"ws://{host}:{port}", 5.0) is None:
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
        argv = client_argv(client_spec, config, port, host)
        report["client"] = {"argv": argv}
        say(f"client: {shlex.join(argv)}")
        started = time.monotonic()
        with held_signals():
            client = spawn(argv, cwd=client_spec["cwd"], env=client_environment(spec, dict(os.environ)),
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
    except (OSError, ValueError) as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        say(f"launch failed: {exc}")
        status = 3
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
        raise SystemExit("usage: python -m oeh_eval.robocasa365_launch <robocasa365-launch.json>")
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise SystemExit(f"expected a {SCHEMA} launch spec")
    return launch(spec)


if __name__ == "__main__":
    raise SystemExit(main())
