Unmodified copies of the pinned upstream files the RoboCasa365 campaign path executes or reads, so the
tests can drive the real evaluation loop and check the port's assumptions without a simulator, a GPU,
the ~10 GB kitchen assets or a network checkout.

- `OpenWAM/` is `policy/OpenWAM/OpenWAM` from XPolicyLab at commit
  `fa431ecd893ee706883e64fe5fe1464ec8cd928d` (Apache-2.0, `OpenWAM/LICENSE`): the official loop
  (`benchmarks/robocasa365/single_eval.py`), the released client (`openwam2robocasa365_interface.py`),
  its imports under `benchmarks/utils/`, `policy_config.yml`, `prompt_template.py`, the 50 target tasks
  (`target_tasks.txt`), the launch and setup scripts (`run_eval.sh`, `single_eval.sh`, `setup_env.sh`,
  `run_smoke.sh`), the deploy configuration, the RoboCasa365 dataloader configuration (its `num_frames`
  sets OpenWAM's chunk length) and `openwam/deploy/server.py` with `scripts/deploy.py`. The server
  needs torch and weights, so tests only check its entry points; a test host replaces it with a fake
  that has the same ones.
- `robocasa/` is from robocasa/robocasa at commit `a07e365c958c4216cd6bbd5f30b47f09a65c6f00` (v1.0.1,
  MIT, `robocasa/LICENSE`): the dataset registry and its helpers (task horizons, the target task
  groups), the kitchen environment (control rate), the gym wrapper and `env_utils.py`.
- `robosuite/` is from ARISE-Initiative/robosuite at commit
  `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (MIT, `robosuite/LICENSE`): PandaOmron's controller
  configuration, the torso's joint-position controller, the Panda gripper, the Omron mobile base and the
  Panda arm models the port's constants and review workspace come from.

`MANIFEST.json` lists every file's SHA-256; the RoboCasa365 tests check the copies against it and,
when `OEH_TEST_OPENWAM_ROOT` names a real OpenWAM checkout, byte for byte against it. The tests add
fakes for everything else (gymnasium, the `robocasa` package's import surface and its kitchen
environment, the OpenWAM policy server); those fakes live in the tests, not here. No fixture result is
a benchmark result.
