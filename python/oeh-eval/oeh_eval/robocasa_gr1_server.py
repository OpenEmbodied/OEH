"""OpenWAM's WebSocket policy server for RoboCasa GR1, started as `bash scripts/deploy.sh <ckpt_dir>` starts it.

    python -m oeh_eval.robocasa_gr1_server --openwam-root R --server-sha256 H -- <openwam.deploy.server flags>

The released GR1 flow (OpenWAM fa431ec benchmarks/robocasa_gr1/README.md section 2) serves the EEF33 checkpoint with
`scripts/deploy.sh`, which runs `scripts/deploy.py`: `openwam.deploy.server.main` with the pinned `configs/deploy.yaml`
and no inference flag. This is the entry RoboTwin's attempts use (`oeh_eval.robotwin_server`, `oeh_eval.libero_openwam`):
the frozen server file (refused when its sha256 is not H), its unmodified `main(argv)`, and one hook that records what
`build_server_from_config` is handed (`runtime-config-policy.json`) and refuses before any weight is loaded when that
differs from the campaign. Every RoboCasa GR1 condition runs this same server; conditions differ only in the client.
"""

from __future__ import annotations

from .bench_common.openwam_server import main

if __name__ == "__main__":
    main()
