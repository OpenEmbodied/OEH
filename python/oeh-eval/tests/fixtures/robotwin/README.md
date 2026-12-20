Unmodified copies of the pinned upstream files the RoboTwin campaign path executes, so the
tests can drive the real evaluation loop without a simulator, a GPU or a network checkout.

- `RoboTwin/` is from RoboTwin-Platform/RoboTwin at commit
  `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4` (MIT, `RoboTwin/LICENSE`): the official
  `script/eval_policy.py` loop, the task, step-limit, camera and embodiment configs it reads, and the
  env sources the workspace-bounds derivation cites (`envs/_base_task.py`, `envs/robot/robot.py`,
  `envs/utils/create_actor.py`, two task files).
- `RoboTwin/assets/embodiments/aloha-agilex/` holds `config.yml` and `urdf/arx5_description_isaac.urdf`
  as the campaign pod downloaded them (`assets/_download.py`: the HF dataset TianxingChen/RoboTwin2.0
  `embodiments.zip`, whose revision RoboTwin does not pin, hence the sha256 in `MANIFEST.json`).
- `OpenWAM/` is `policy/OpenWAM/OpenWAM` from XPolicyLab at commit
  `fa431ecd893ee706883e64fe5fe1464ec8cd928d` (Apache-2.0, `OpenWAM/LICENSE`): the released RoboTwin
  wrapper (`eval_policy_wrapper.py`), client (`openwam2robotwin_interface.py`), its imports under
  `benchmarks/utils/`, `policy_config.yml`, `step_limits.yml`, the deploy configuration and
  `openwam/deploy/server.py`. The server needs torch and weights, so tests only check its entry points
  (`main(argv)`, `build_server_from_config`); a test host replaces it with a fake that has the same ones.

`MANIFEST.json` lists every file's SHA-256; `test_robotwin.py` checks the copies against it and,
when `OEH_TEST_ROBOTWIN_ROOT` / `OEH_TEST_OPENWAM_ROOT` name real checkouts, byte for byte against
those. The tests add fakes for everything else (the `envs` package and task environment, the episode
instruction generator and the OpenWAM policy server); those fakes live in the tests, not here.
No fixture result is a benchmark result.
