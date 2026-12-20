"""What several benchmark adapters share, owned by the `bench.adapter` definition (plugin protocol R1.3).

Each benchmark (`bench.<name>` row) is one Provider of `bench.adapter`. A helper that two benchmarks use lives here, not
inside one of them, so no benchmark module imports another benchmark's module and each can become its own Provider:

    argv            split_argv: `own options -- official arguments`
    openwam_server  the frozen OpenWAM WebSocket policy server every benchmark serves: its import, report hook, entry
                    `main`, its argparser defaults and its device rule
    launch          the attempt launcher's process handling: free port, readiness ping, signal mask, process groups,
                    the shared-session lease
    evidence        the policy event sidecar (`policy-events.jsonl`) and the JSON/hash helpers its rows use

The code was moved here unchanged from `libero_openwam`, `libero_official`, `robotwin_launch`, `robotwin_evidence` and
`robotwin`; those modules re-export what moved, so every old import path still works. Every module here is in the
campaign identity (`EXECUTION_MODULES`, `EVALUATOR_MODULES`) of each adapter that runs it. Importing this package
imports nothing. See README.md.
"""
