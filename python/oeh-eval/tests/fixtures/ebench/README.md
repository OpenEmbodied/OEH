Unmodified copies of the pinned upstream files the EBench campaign path executes on the policy side, so
the tests can drive OpenWAM's released EBench bridge loop without a simulator, a GPU or a network checkout.

- `OpenWAM/` is `policy/OpenWAM/OpenWAM` from XPolicyLab at commit
  `fa431ecd893ee706883e64fe5fe1464ec8cd928d` (Apache-2.0, `OpenWAM/LICENSE`): the released EBench bridge
  (`benchmarks/ebench/openwam2ebench_interface.py`, `prompt_template.py`, `policy_config.yml`,
  `single_eval.sh`, `README.md` with the published EBench table), its imports under `benchmarks/utils/`
  (`action_conversion.py` holds `raw23_to_ebench_action`), the deploy configuration, `scripts/deploy.{py,sh}`
  and `openwam/deploy/server.py`. The server needs torch and weights, so tests only check its entry points;
  a test host replaces it with a fake that has the same ones.

GenManip (InternRobotics/GenManip, pinned at `1958e3781e4fb1921d1834b658b295e3660899ab`) and
genmanip-client (EBench `355fe56`'s `third_party/genmanip-client`, pinned at
`7a4b7aa07961a146d47763b08eff2e62fb9c4e8f`) publish no license, so none of their files is copied here.
`ebench_fixture.py` writes stand-ins that speak their wire as the pinned sources define it (the routes,
bodies and status codes of `eval_server.py`, the job, reset and step protocol of `isaac_worker_pool.py`,
the seed and result bookkeeping of `progress_manager.py`, the flags of `ray_eval_server.py`, the
`EvalClient` and `gmp submit` wire). `test_ebench.py` compares those stand-ins with the real sources
(flags, routes, method signatures, argument parsers) when `OEH_TEST_GENMANIP_ROOT` and
`OEH_TEST_GENMANIP_CLIENT_ROOT` name checkouts at the pins, and with `OEH_TEST_GENMANIP_CLIENT_ROOT` plus
`OEH_TEST_EBENCH_PYTHON` runs the campaign through the real genmanip-client instead of the stand-in.

`MANIFEST.json` lists every file's SHA-256; `test_ebench.py` checks the copies against it and, when
`OEH_TEST_OPENWAM_ROOT` names a real checkout, byte for byte against it. No fixture result is a
benchmark result.
