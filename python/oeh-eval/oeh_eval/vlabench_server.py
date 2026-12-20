"""OpenWAM's WebSocket policy server for VLABench, started as `bash scripts/deploy.sh <ckpt_dir>` starts it.

    python -m oeh_eval.vlabench_server --openwam-root R --server-sha256 H -- <openwam.deploy.server flags>

OpenWAM's VLABench README serves the released checkpoint with `bash scripts/deploy.sh
assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-VLABench`, which runs `scripts/deploy.py`: the OpenWAM root and its
`third_party/` on sys.path, then `openwam.deploy.server.main` with the pinned `configs/deploy.yaml` and no inference
flag. This is RoboTwin's server entry (`oeh_eval.robotwin_server`, `oeh_eval.libero_openwam`): the frozen server file
(refused when its sha256 is not H), its unmodified `main(argv)`, and one hook that records what
`build_server_from_config` is handed (`runtime-config-policy.json`, entry `openwam_server`) and refuses before any
weight is loaded when that differs from the campaign's `OEH_EVAL_EXPECTED_POLICY_RUNTIME`. Every VLABench condition
runs this same server; conditions differ only in the VLABench client process.
"""

from __future__ import annotations

from .bench_common.openwam_server import main

if __name__ == "__main__":
    main()
