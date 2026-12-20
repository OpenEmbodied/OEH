"""Condition 1 client: the pinned single_eval.py with a transparent evidence shim.

    python -m oeh_eval.libero_direct --openwam-root R --benchmark libero -- <single_eval.py arguments>

The official `OpenWAMLiberoPolicy` gets the official `WSPolicyClient`, constructed
exactly as the class would construct it, behind `RecordingClient`; the official env
is behind `RecordingEnv`. Both record to `OEH_EVAL_EVENTS` and change nothing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from .libero_evidence import RecordingClient, RecordingEnv, WireEvidence
from .libero_official import FOLDERS, run, split_argv


def main(argv: list[str] | None = None) -> int:
    own, official = split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openwam-root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=sorted(FOLDERS), required=True)
    args = parser.parse_args(own)
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise RuntimeError("OEH_EVAL_EVENTS must name the attempt's fresh evidence sidecar")
    evidence = WireEvidence(Path(events))

    def make_client(kwargs: Mapping[str, Any], interface: Any) -> RecordingClient:
        # OpenWAMLiberoPolicy.__init__ defaults, as used when no _client is given.
        host, port = kwargs.get("host", "127.0.0.1"), kwargs.get("port", 8848)
        official = interface.WSPolicyClient(f"ws://{host}:{port}", timeout=kwargs.get("request_timeout", 300))
        return RecordingClient(official, evidence)

    return run(args.openwam_root, args.benchmark, official, make_client=make_client,
               wrap_env=lambda env: RecordingEnv(env, evidence))


if __name__ == "__main__":
    raise SystemExit(main())
