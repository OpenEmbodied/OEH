"""OpenWAM's WebSocket policy server for RoboTwin, started as `bash scripts/deploy.sh <ckpt_dir>` starts it.

    python -m oeh_eval.robotwin_server --openwam-root R --server-sha256 H -- <openwam.deploy.server flags>

The official RoboTwin flow serves the released checkpoint with OpenWAM's `scripts/deploy.sh`, which
runs `scripts/deploy.py`: the OpenWAM root and its `third_party/` on sys.path, then
`openwam.deploy.server.main` with the pinned `configs/deploy.yaml` and no inference flag. This is the
entry LIBERO's direct condition uses (`oeh_eval.libero_openwam`): the frozen server file (refused
when its sha256 is not H), its unmodified `main(argv)`, and one hook that records what
`build_server_from_config` is handed (`runtime-config-policy.json`, entry `openwam_server`) and
refuses before any weight is loaded when that differs from the campaign's
`OEH_EVAL_EXPECTED_POLICY_RUNTIME`. Every RoboTwin condition runs this same server; conditions differ
only in the RoboTwin client process.
"""

from __future__ import annotations

from .bench_common.openwam_server import main

if __name__ == "__main__":
    main()
