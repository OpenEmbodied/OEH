Unmodified copies of the pinned upstream files the VLABench campaign path executes or derives from, so the tests can
drive the real evaluation loop without a simulator, assets, a GPU or a network checkout.

- `VLABench/` is from OpenMOSS/VLABench at commit `cf588fe60c0c7282174fe979f5913170cfe69017` (MIT,
  `VLABench/LICENSE.txt`; the Panda model under `VLABench/assets/robots/franka_emika_panda/` is Apache-2.0, its own
  `LICENSE`): the `Evaluator` (`evaluation/evaluator/base.py`, which the tests run unchanged), `load_env`
  (`envs/__init__.py`), the dm_control environment and task base (`envs/dm_env.py`, `tasks/dm_task.py`), the task and
  robot configs, the robot classes and `panda.xml` the review workspace is derived from
  (`oeh_policy.vlabench_bounds`), `utils/utils.py` and the physics timestep (`assets/base/default.xml`). The track
  episode files (`configs/evaluation/tracks/*.json`, about 3 MB each) are not copied: `index.json` stands for them.
- `OpenWAM/` is `policy/OpenWAM/OpenWAM` from XPolicyLab at commit `fa431ecd893ee706883e64fe5fe1464ec8cd928d`
  (Apache-2.0, `OpenWAM/LICENSE`): OpenWAM's VLABench client (`benchmarks/vlabench/single_eval.py`,
  `openwam2vlabench_interface.py`, `policy_config.yml`, `single_eval.sh`), its imports under `benchmarks/utils/`, the
  deploy configuration, the checkpoint's data config (`configs/dataloader/vlabench.yaml`: `unify_action_map`,
  `num_frames`) and `openwam/deploy/server.py`. The server needs torch and weights, so tests only check its entry
  points; a test host replaces it with a fake that has the same ones.
- `index.json` is not an upstream file: `python/oeh-eval/ops/panel/select_vlabench_panel50.py --write-index` wrote it
  from the five pinned track files (their sha256 inside), one sha256 per episode config plus the randomness keys each
  asks for. `test_vlabench_review_spec.py` regenerates the committed panel and case lists from it byte for byte, and
  rebuilds it from a checkout when `OEH_TEST_VLABENCH_ROOT` names one.

`MANIFEST.json` lists every copied file's SHA-256; `test_vlabench.py` checks the copies against it and, when
`OEH_TEST_VLABENCH_ROOT` / `OEH_TEST_OPENWAM_ROOT` name real checkouts, byte for byte against those. The tests add
fakes for everything else (dm_control, MuJoCo and the scene, `load_env`'s registry, the robot, `utils/utils.py`'s
SciPy/Open3D imports, mediapy, tqdm and the OpenWAM policy server); those fakes live in the tests
(`vlabench_fixture.py`), not here. No fixture result is a benchmark result.
