Unmodified copies of the pinned upstream files the RoboCasa GR1 adapter's tests read, with their sha256 in
`MANIFEST.json` (the tests check every file against it, and against a local checkout when one is named:
`OEH_TEST_OPENWAM_ROOT`, `OEH_TEST_ROBOCASA_GR1_ROOT`, `OEH_TEST_ROBOSUITE_ROOT`). Each was written from its
repository's git objects at the pinned commit.

- `OpenWAM/`: `policy/OpenWAM/OpenWAM` of XPolicyLab (https://github.com/XPolicyLab/XPolicyLab) at
  `fa431ecd893ee706883e64fe5fe1464ec8cd928d`, the campaign pin: the released GR1 loop and client
  (`benchmarks/robocasa_gr1/`), their utilities (`benchmarks/utils/`), the GR1 kinematics, the policy server, its sync
  executor and deploy entry points and configs. Apache-2.0; see `OpenWAM/LICENSE`.
- `robocasa-gr1-tabletop-tasks/`: https://github.com/robocasa/robocasa-gr1-tabletop-tasks at
  `4840e671596f93ca03651524b9f72ffb1aadfeff` (`PIN_ROBOCASA_GR1`): the README's task list, the gym wrappers and their
  registration, the GR1 robot classes and the tabletop environment modules the seeding and control-rate facts come
  from. MIT; see `robocasa-gr1-tabletop-tasks/LICENSE`.
- `robosuite/`: https://github.com/ARISE-Initiative/robosuite at tag `v1.5.1`
  (`51cc01785bab80ffeed20da15e67d7dd4140e76a`), the version the GR1 environment installs (`ops/envs/robocasa_gr1.txt`):
  the GR1 robot and Fourier hand models and classes the workspace bounds are derived from
  (`oeh_policy.robocasa_gr1_bounds`), and the base environment's seeding. MIT; see `robosuite/LICENSE`.

They are included only to test the adapter, its workspace derivation and its panel selection without a simulator, a
model server or the asset download. `tests/robocasa_gr1_fixture.py` builds a campaign host from them and replaces
what needs MuJoCo, robosuite or a GPU (the environment, the GR1 kinematics, the OpenWAM server) with fakes; no fixture
result is a benchmark result.
