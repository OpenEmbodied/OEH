"""OpenWAM's WebSocket policy server for RoboCasa365, started as OpenWAM's ``benchmarks/robocasa365/run_eval.sh`` starts it.

    python -m oeh_eval.robocasa365_server --openwam-root R --server-sha256 H -- <openwam.deploy.server flags>

``run_eval.sh`` serves the released checkpoint with ``scripts/deploy.py --ckpt-dir D --ckpt-name W --device cuda:0
--host H --port P``: the OpenWAM root and its ``third_party/`` on sys.path, then ``openwam.deploy.server.main`` with
the repository's ``configs/deploy.yaml`` (the default ``--config``, which the campaign passes explicitly so the report
names it) and no inference flag. This is the entry LIBERO's and RoboTwin's conditions use
(``oeh_eval.libero_openwam``): the frozen server file (refused when its sha256 is not H), its unmodified
``main(argv)``, and one hook that records what ``build_server_from_config`` is handed
(``runtime-config-policy.json``, entry ``openwam_server``) and refuses before any weight is loaded when that differs
from the campaign's ``OEH_EVAL_EXPECTED_POLICY_RUNTIME``. Every RoboCasa365 condition runs this same server; the
conditions differ only in the client process.
"""

from __future__ import annotations

from .bench_common.openwam_server import main

if __name__ == "__main__":
    main()
