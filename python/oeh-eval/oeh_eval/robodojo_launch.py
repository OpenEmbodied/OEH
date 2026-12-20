"""One RoboDojo attempt on a shared OpenWAM service: the official runner, whose policy process holds a session.

    python -m oeh_eval.robodojo_launch --manifest M --attempt A -- bash scripts/robodojo.sh eval ...

The campaign runs this as the attempt command of a condition with `compute.serving.mode: shared` (the official
command after `--` is the one an exclusive attempt runs, unchanged). Before 2026-11-03 this launcher leased the
session itself and handed its address to the policy server (`OEH_OPENWAM_SESSION`). Now the lease is held by the
policy process (plan B: a tunnel cut no longer loses the session for good): the launcher names the manifest (one
instance's file, or a pool's directory) and the attempt id in `OEH_OPENWAM_MANIFEST` / `OEH_OPENWAM_ATTEMPT`, the
OEH Model leases a session at start (oeh_policy.openwam_protocol.SessionLease), keeps the control connection for
its lifetime and re-leases after a transport failure; its exit releases the session. The process writes
`openwam-session.json` next to the sidecar (the lease, its recoveries and the release summary); when it wrote none,
this launcher records why, and without a session no episode runs (exit 72).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any

NO_SESSION = 72


def _say(message: str) -> None:
    print(f"[oeh-eval robodojo-launch] {message}", flush=True)


def _record_dir() -> Path:
    return Path(os.environ["OEH_EVAL_EVENTS"]).parent if os.environ.get("OEH_EVAL_EVENTS") else Path.cwd()


def _stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            continue


def main(argv: list[str] | None = None) -> int:
    from oeh_policy.openwam_protocol import ATTEMPT_ENV, MANIFEST_ENV, SESSION_ENV

    from . import serving

    args = list(sys.argv[1:] if argv is None else argv)
    cut = args.index("--") if "--" in args else len(args)
    own, command = args[:cut], args[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="the shared service manifest, or a pool's directory of instance manifests")
    parser.add_argument("--attempt", required=True, help="the session id to lease (the attempt id)")
    args = parser.parse_args(own)
    if not command:
        parser.error("the official runner command follows --")
    runner: subprocess.Popen | None = None

    def terminate(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)  # run the finally clause: no orphaned runner

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    record = _record_dir() / serving.SESSION_FILE
    env = {k: v for k, v in os.environ.items() if k != SESSION_ENV}
    env.update({MANIFEST_ENV: str(args.manifest), ATTEMPT_ENV: args.attempt})
    try:
        _say(f"policy process leases its own shared OpenWAM session {args.attempt} from {args.manifest}")
        runner = subprocess.Popen(command, env=env, start_new_session=True)
        code = runner.wait()
        _say(f"runner exited with {code}")
        return code
    finally:
        _stop(runner)
        written = None
        if record.is_file():
            try:
                written = json.loads(record.read_text(encoding="utf-8"))
            except ValueError:
                written = None
        if written is None:
            serving.write_record(record.parent, {"schema": serving.SESSION_SCHEMA, "mode": "shared",
                                                 "holder": "policy_process", "manifest": str(args.manifest),
                                                 "lease": None, "release": None, "recoveries": [],
                                                 "error": "the policy process recorded no shared OpenWAM session"})
            _say("the policy process recorded no shared OpenWAM session")
        elif not written.get("lease"):
            _say(f"no shared OpenWAM session: {written.get('error')}")
        else:
            summary = written.get("release") or {}
            _say(f"session {written['lease'].get('session')} ({len(written.get('recoveries') or [])} recoveries): "
                 f"{summary.get('generates')} generates, {summary.get('queue_ms_total')} ms queued, "
                 f"{summary.get('gpu_ms_total')} ms on the GPU"
                 + (f" (release: {written.get('release_error')})" if written.get("release_error") else ""))


if __name__ == "__main__":
    sys.exit(main())
