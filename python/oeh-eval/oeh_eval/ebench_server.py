"""OpenWAM's WebSocket policy server for EBench, started as `bash scripts/deploy.sh <ckpt_dir>` starts it.

    python -m oeh_eval.ebench_server --openwam-root R --server-sha256 H -- <openwam.deploy.server flags>

OpenWAM's EBench flow (benchmarks/ebench/README.md at fa431ec) serves the released OpenWAM-Alpha-Sim-EBench checkpoint
with `bash scripts/deploy.sh <ckpt_dir>`: `scripts/deploy.py` puts the OpenWAM root and its `third_party/` on sys.path
and runs `openwam.deploy.server.main` with the pinned `configs/deploy.yaml` and no inference flag. This is the entry
RoboTwin's and LIBERO's direct conditions use (`oeh_eval.libero_openwam`): the frozen server file (refused when its
sha256 is not H), its unmodified `main(argv)`, and one hook that records what `build_server_from_config` is handed
(`runtime-config-policy.json`, entry `openwam_server`) and refuses before any weight is loaded when that differs from
the campaign's `OEH_EVAL_EXPECTED_POLICY_RUNTIME`. Every EBench condition runs this same server; conditions differ only
in the bridge client's driver.
"""

from __future__ import annotations

from .bench_common.openwam_server import main

if __name__ == "__main__":
    main()
