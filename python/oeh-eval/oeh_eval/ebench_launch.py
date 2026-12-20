"""One EBench attempt is three processes: OpenWAM's policy server, GenManip's evaluation server and the bridge client.

`python -m oeh_eval.ebench_launch <attempt>/ebench-launch.json` (written by the EBench scenario):

1. starts OpenWAM's WebSocket policy server in the OpenWAM env on a free loopback port (`deploy.sh`'s server, the spec's
   argv with `{port}` filled in, output in `policy-server.log`) and waits until it answers a ping;
2. starts GenManip's local evaluation server in the GenManip env (`oeh_eval.ebench_sim`: the released
   `ray_eval_server.py`, one case) on another free loopback port, its output on this process's stdout (the campaign's
   `runner.log`, where the crash watch reads Isaac Sim's and Ray's fatal lines), and waits until it answers
   `GET /docs` (the genmanip-client's own health check);
3. runs the bridge client in the bridge env (`oeh_eval.ebench_client` or `oeh_policy.ebench_runner`), which submits
   the case's job to that server and runs OpenWAM's released bridge loop, with its output on this process's stdout
   (the campaign's `runner.log`);
4. stops all three (every process group: the Ray processes GenManip starts carry the campaign's execution marker too,
   so its final reap finds any that left) and exits with the client's status. `launcher.json` records ports, commands,
   timings and exit codes.

The simulator is the local server only; no online endpoint and no token are ever involved.

With shared OpenWAM serving the spec carries `serving` (the service's manifest, or a pool's directory, and the attempt
id), as RoboTwin's launcher reads it: step 1 starts no server; the launcher leases a session of the shared service for
the attempt (`robotwin_launch._lease`: the service's build arguments are reported as the attempt's runtime config and a
campaign mismatch refuses; exit 5 when there is no session), gives the bridge the session's host and port (`--south-host`
/ `--south-port`), and writes the lease and its release summary to `openwam-session.json`. GenManip still runs here, on
the attempt's own GPU.
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import time
from typing import Any

from .ebench_client import POLICY_HOST_ENV, POLICY_PORT_ENV, SIM_PORT_ENV
from .record import atomic_json
from .bench_common.launch import Stopped, _lease, free_port, held_signals, probe, spawn, stop_all, wait_ready

SCHEMA = "oeh.eval.ebench_launch.v1"
HOST = "127.0.0.1"
# Loopback only: no proxy may sit between the client and the two local servers.
LOOPBACK = "127.0.0.1,localhost"


def environment(part: dict[str, Any], base: dict[str, str]) -> dict[str, str]:
    env = {key: value for key, value in base.items() if key not in part.get("unset", [])}
    env.update(part["environment"])
    return env


def client_environment(spec: dict[str, Any], base: dict[str, str], sim_port: int, policy_port: int,
                       policy_host: str = HOST) -> dict[str, str]:
    env = environment(spec["client"], base)
    direct = LOOPBACK if policy_host == HOST else f"{LOOPBACK},{policy_host}"  # a shared session's host, unproxied too
    env.update({SIM_PORT_ENV: str(sim_port), POLICY_PORT_ENV: str(policy_port), POLICY_HOST_ENV: policy_host,
                "NO_PROXY": direct, "no_proxy": direct})
    return env


def sim_responds(port: int, timeout: float) -> bool:
    """`EvalClient._health_check`: GET /docs answers 200 (a direct loopback connection, never through a proxy)."""
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        connection.request("GET", "/docs")
        return connection.getresponse().status == 200
    except (http.client.HTTPException, OSError, ValueError):
        return False
    finally:
        connection.close()


def wait_sim(process, port: int, limit: float) -> tuple[bool, float, str | None]:
    started = time.monotonic()
    while time.monotonic() - started < limit:
        if process.poll() is not None:
            return False, time.monotonic() - started, f"GenManip server exited {process.returncode} before it was ready"
        if sim_responds(port, 5.0):
            return True, time.monotonic() - started, None
        time.sleep(1.0)
    return False, time.monotonic() - started, f"GenManip server not ready within {limit:.0f} s"


def say(message: str) -> None:
    print(f"[oeh_eval.ebench_launch] {message}", flush=True)


def launch(spec: dict[str, Any]) -> int:
    output, server_spec, sim_spec, client_spec = Path(spec["output"]), spec["server"], spec["sim"], spec["client"]
    grace = float(spec.get("teardown_seconds", 10))
    policy_port, sim_port = free_port(), free_port()
    while sim_port == policy_port:
        sim_port = free_port()
    policy_host = HOST
    report: dict[str, Any] = {"schema": SCHEMA, "attempt_id": spec["attempt_id"], "host": HOST,
                              "policy_port": policy_port, "sim_port": sim_port, "started_wall_ns": time.time_ns()}
    server = sim = client = lease = None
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
                say(f"no shared OpenWAM session; see {output / 'openwam-session.json'}")
                status = 5
                return status
            policy_host, policy_port = lease.host, lease.port
            report.update(policy_host=policy_host, policy_port=policy_port)
        else:
            server_argv = [part.replace("{port}", str(policy_port)) for part in server_spec["argv"]]
            report["server"] = {"argv": server_argv}
            say(f"policy server: {shlex.join(server_argv)}")
            with (output / server_spec["log"]).open("ab") as log, held_signals():
                server = spawn(server_argv, cwd=server_spec["cwd"], env=environment(server_spec, dict(os.environ)),
                               stdout=log)
            report["server"]["pid"] = server.pid
        sim_argv = [part.replace("{port}", str(sim_port)) for part in sim_spec["argv"]]
        report["sim"] = {"argv": sim_argv}
        say(f"GenManip server: {shlex.join(sim_argv)}")
        if sim_spec.get("log"):
            with (output / sim_spec["log"]).open("ab") as log, held_signals():
                sim = spawn(sim_argv, cwd=sim_spec["cwd"], env=environment(sim_spec, dict(os.environ)), stdout=log)
        else:  # on this process's stdout: the campaign's runner.log, which its crash watch reads
            with held_signals():
                sim = spawn(sim_argv, cwd=sim_spec["cwd"], env=environment(sim_spec, dict(os.environ)), stdout=None)
        report["sim"]["pid"] = sim.pid
        if lease is not None:
            if probe(f"ws://{policy_host}:{policy_port}", 5.0) is None:
                say(f"the shared session on ws://{policy_host}:{policy_port} did not answer a ping")
                status = 3
                return status
            say(f"shared OpenWAM session {lease.ack['session']} on ws://{policy_host}:{policy_port}")
        else:
            pong, waited, failure = wait_ready(server, f"ws://{HOST}:{policy_port}",
                                               float(server_spec["ready_seconds"]))
            report["server"].update(ready_seconds=round(waited, 3), pong=pong, failure=failure)
            if pong is None:
                say(f"{failure}; see {server_spec['log']}")
                status = 3
                return status
            say(f"policy server ready on ws://{HOST}:{policy_port} after {waited:.1f} s")
        ready, waited, failure = wait_sim(sim, sim_port, float(sim_spec["ready_seconds"]))
        report["sim"].update(ready_seconds=round(waited, 3), ready=ready, failure=failure)
        if not ready:
            say(f"{failure}; see {sim_spec.get('log') or 'its output above'}")
            status = 4
            return status
        say(f"GenManip server ready on http://{HOST}:{sim_port} after {waited:.1f} s")
        client_argv = [*client_spec.get("prefix", []), client_spec["python"], "-m", client_spec["module"]]
        report["client"] = {"argv": client_argv}
        say(f"client: {shlex.join(client_argv)}")
        started = time.monotonic()
        with held_signals():
            client = spawn(client_argv, cwd=client_spec["cwd"],
                           env=client_environment(spec, dict(os.environ), sim_port, policy_port, policy_host),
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
        client_code, sim_code, server_code = stop_all([client, sim, server], grace)
        for name, process, code in (("client", client, client_code), ("sim", sim, sim_code),
                                    ("server", server, server_code)):
            if process is not None:
                report[name]["returncode_after_stop"] = code
        say(f"servers stopped (GenManip {sim_code}, policy {server_code})")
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
        raise SystemExit("usage: python -m oeh_eval.ebench_launch <ebench-launch.json>")
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise SystemExit(f"expected a {SCHEMA} launch spec")
    return launch(spec)


if __name__ == "__main__":
    raise SystemExit(main())
