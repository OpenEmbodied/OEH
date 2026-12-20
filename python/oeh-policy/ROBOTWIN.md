# Pinned RoboTwin policy boundary

This is a **development integration**, not a RoboTwin score. Every campaign
condition runs the pinned RoboTwin `script/eval_policy.py` loop through OpenWAM's
released `eval_policy_wrapper.py` against the released OpenWAM WebSocket server.
RoboTwin alone sets `eval_success`, counts `TASK_ENV.suc` and writes
`eval_result/.../_result.txt`. OEH records actions and receipts without deciding
task success.

## Who does what in one attempt

`oeh_eval.robotwin_launch` (python/oeh-eval) starts OpenWAM's server, then the
RoboTwin client. For OEH conditions the client is
`python -m oeh_policy.robotwin_runner`, which validates the frozen OEH
configuration once and then calls `oeh_eval.robotwin_client.run` with
`policy_name` `oeh_policy.robotwin_entry`: the same driver, hooks and native-episode
capture condition 1 uses with OpenWAM's official client. The runner:

- creates the attempt's policy event sidecar (`OEH_EVAL_EVENTS`) before any
  policy code runs; `RoboTwinEndpoint` appends to it and refuses to start
  without it;
- records every reset candidate and sets `TASK_ENV._oeh_last_setup_seed`, which
  the entry reads for its `native_reset` record;
- records the observation handed to `eval` (head and wrist RGB, `endpose`,
  instruction) with `policy_input_sha256`, which the campaign importer requires
  to equal the OEH runtime's `policy_input` hash, and the initial actor-pose
  fingerprint;
- reports the effective runtime config at `reset_model` (including the hash of
  the `robotwin_entry.py` it imported, which must be the one the frozen config's
  `identity_files` pins) and refuses to start on a mismatch; a configuration
  `RoboTwinContract` rejects (a slow mode, an unfilled bounds placeholder, a file
  that changed after the freeze) is reported as a refusal, which the campaign seals
  `preflight_failed`;
- records every `take_action` (`native_step_completed`); the campaign requires one
  per native step, each matching an OEH `action_executed`;
- writes `native-episode.json` from `eval_policy()`'s `(now_seed, TASK_ENV.suc)`.

`robotwin_entry.eval` owns only the permitted policy input, one admitted EE16
submission per call and OEH's admission, authorization, receipt and execution
evidence. After the step it reads the arm poses and grippers exactly as
`get_obs()` would (`get_arm_pose`, `get_*_gripper_val`) but without calling
`get_obs()`: that re-renders, and under RoboTwin's random lighting every render
draws from `np.random`, so an extra call would move the OEH episode off the direct
one.

## Verified contracts

The RoboTwin pin is `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4`, unmodified.
`eval_policy.py` starts at `100000 * (1 + requested_seed)`, tests expert
feasibility, increments the candidate seed after unstable/failed setups, and
uses the approved seed for the actual policy reset. `ROBOTWIN_TEST_NUM=1` makes
OpenWAM's wrapper pass `test_num=1` to `eval_policy`; it also caps the episode
instruction generator at one description, so the instruction is the first
matching template, identically in every condition. Pinned `main` still divides
`_result.txt` by its local `test_num = 100`, so one success reads `0.01`: the
campaign judges the native per-episode count and only checks the file against it.

The released OpenWAM client extracts only `head_camera`, `left_camera`,
`right_camera` RGB, native `endpose`, and task instruction. Its wire payload
contains `images`, `prompt`, and 20-dimensional state. The server returns a
20-dimensional EEF action. The client's own `eef20d_to_ee16d` converts this to
the native 16-dimensional `take_action(..., action_type="ee")` input. The OEH
backend imports and calls those same released functions; its fast mode submits
one action per observation. The tests compare direct and fast client payloads,
server wire traffic and native action values.

After a native reset and successful policy-server reset, the first permitted
observation emits `obs/sim_policy_ready`. A separate kernel plugin moves the
simulation FSM from BOOT to STANDING. It checks benchmark identity, episode
identity, initial observation hash, reset and connection flags. It does not
emit an ARX-X5 ledger or claim physical robot readiness.

### Quaternion review (resolved)

RoboTwin's `envs/robot/robot.py` builds `endpose` with
`transforms3d.quaternions.mat2quat`, and `take_action(..., action_type="ee")`
reads `[l_xyz, l_quat, l_grip, r_xyz, r_quat, r_grip]` through `quat2mat`
(`_trans_from_gripper_to_endlink`): native RoboTwin quaternions are **wxyz**. The
released OpenWAM `robotwin_endpose_to_eef20d` and `eef20d_to_ee16d` label the same
four numbers `xyzw` on the way in and on the way out. The label is wrong but
consistent, so the checkpoint (trained through the same reader) and the fast
path round-trip native wxyz unchanged; `test_robotwin_hybrid.py` checks this
against the pinned conversion. The fast endpoint keeps the released conversion
exactly. Everything OEH adds for condition 3 treats native as wxyz. The gripper
is 1 open / 0 closed and `get_*_gripper_val` returns the last commanded value, so
the observed gripper is the previous command.

## Condition 3: hybrid (dual_arm_ee16)

`mode: hybrid` (template `examples/robotwin-hybrid.template.json`) reuses the
RoboDojo persona and primitives (`method.txt`, `actions.Method`) through
`robotwin_hybrid.py`, which maps EE16 to the 4-field dict `actions.py` uses and
back. The dual-arm method never composes rotations (it interpolates and
normalizes quaternions), and its rows leave as native EE16. The official loop
asks for one action per `eval()` callback, so a slow chunk (at most 32 rows) is
served one row per callback (`RoboTwinEndpoint.get_action` ->
`Runtime.next_action`), each authorized only after the previous receipt. Fast rows
keep the condition-2 validation (16 finite scalars); workspace bounds apply to
slow primitives. A slow `vla` subgoal drives that decision's VLA step only; the
released client resets the OpenWAM server whenever its instruction changes,
which happens on entering and leaving the subgoal.

- **Escalation clock.** `control_hz` = 250/15: `envs/_base_task.py:223` sets the
  SAPIEN timestep to 1/250 s and `task_config/demo_{clean,randomized}.yml` record a
  demonstration frame every `save_freq: 15` steps, the checkpoint's data rate and
  one native EE step. It is nominal: a native `take_action` runs its planned path,
  whose physics length varies (`_base_task.py:1576-1592`).
- **Slow-brain input.** The three released RGB views (`cam_head`,
  `cam_left_wrist`, `cam_right_wrist`, i.e. `head_camera`, `left_camera`,
  `right_camera`), per-arm EE pose (xyz + wxyz) and gripper, the last gripper
  commands, phase/target, previous receipt and escalation note. No depth,
  point cloud, success, layout or front camera.
- **Bounds.** `primitives.left/right_xyz_bounds` and `bounds_source` stay
  `READ_FROM_PINNED` in the template; `robotwin_freeze` derives them
  (`oeh_policy.robotwin_bounds`, see step 2 below) before the profile check, which
  refuses a placeholder.
- `native_step_limit` is the pinned task's `_eval_step_limit.yml` value, as for
  fast; preflight re-reads it.

Freeze with `python -m oeh_policy.robotwin_freeze`; the hybrid freeze also pins
`providers.yaml` and `method.txt` and records the brain provider's declaration
(`brain.provider_declaration`: for `codex`, `codex_exec` and the variable `OEH_CODEX_HOME`
that names the login directory); validation re-reads it from the pinned file. The
campaign runs it exactly like fast, with the hybrid frozen configuration: the
condition's `configuration.codex_home` reaches the RoboTwin client process (where the
runtime, its kernel and `codex exec` run) as that variable, and no other process. The
pod template keeps fast's budgets (`wall_seconds` 7200, below the campaign's 10800 s
attempt budget less the server's 1800 s load allowance; `decision_seconds` 300, the
released client's `request_timeout`, which also bounds the VLA's first compiled call)
and adds 40 Codex calls of at most 2048 output tokens.

## Freeze and run on the pod

1. The pod stages install RoboTwin at the pin, its assets, the OpenWAM env and
   the `OpenWAM-Alpha-Sim-RoboTwin-Full` checkpoint at revision
   `04b96af53eeeb111c64631f822efcbb82f4b186e` (`ops/openwam-model-pins.json`).
   The RoboTwin env needs OpenWAM's client dependencies (`websockets`, `pyyaml`)
   and `oeh-sdk`, `oeh-policy`, `oeh-eval`; the kernel is
   `/workspace/oeh/target/debug/oeh`.
2. Copy `examples/robotwin-fast.template.json` (the pod pilot case) and freeze it
   where `oeh-policy` is installed. Freezing hashes sources, kernel, checkpoint and
   normalizer and records the RoboTwin commit and tracked diff; an unexpected patch
   or weight fails:

   ```bash
   "$OPENWAM_PY" -m oeh_policy.robotwin_freeze examples/robotwin-fast.template.json \
     /workspace/oeh-campaign/campaign/robotwin-pilot/fast.frozen.json
   "$OPENWAM_PY" -m oeh_policy.robotwin_freeze examples/robotwin-hybrid.template.json \
     /workspace/oeh-campaign/campaign/robotwin-pilot/hybrid.frozen.json
   ```

   The template pins no server host or port; the launcher assigns a loopback
   port per attempt. `data_kind: synthetic` is only for test fixtures, which may
   name another RoboTwin commit; a `simulation` config must be at the pin.

   A config with slow primitives leaves `primitives.left_xyz_bounds`,
   `right_xyz_bounds` and `bounds_source` as `READ_FROM_PINNED`; freeze derives
   them (`oeh_policy.robotwin_bounds`) from the pinned task config, embodiment
   registry, `assets/embodiments/aloha-agilex/config.yml` and URDF and
   `envs/_base_task.py`, `envs/robot/robot.py`, `envs/utils/create_actor.py` and
   the task file, cites every file with its sha256 in `bounds_source` and pins
   them in `identity_files` (the assets are downloaded unpinned by RoboTwin's
   `assets/_download.py`, so their hashes are the identity). A typed value that
   differs from the derivation fails. The bounds are in RoboTwin's world frame at
   the point the EE16 action targets and `get_arm_pose` reports (the ee joint
   origin moved `gripper_bias - 0.12`, 0 for aloha-agilex): per arm the arm base
   link (`fl_base_link`/`fr_base_link`, placed by `robot_pose`) ± the sum of the
   joint-origin offsets to the ee joint + slack 0.01 m in x and y and up to the
   top; the floor is 0.05 m below the lowest table top the task and task config
   produce (0.74 at `_base_task.py:120`, + the task's `table_height_bias`, −
   `random_table_height`). For `stack_bowls_two`/`demo_clean`: left
   x [−1.132, 0.538], y [−1.254, 0.415], z [0.69, 1.617]; right
   x [−0.528, 1.141], y [−1.253, 0.416], z [0.69, 1.616]. Forward kinematics over
   the URDF joint limits stays inside in x, y and the top; the floor is a scene
   bound the URDF does not know (about a quarter of uniformly drawn joint
   configurations put the wrist below it, i.e. below the table top).
3. Name each frozen file in its campaign condition's `configuration.policy_config`
   with its sha256 as `configuration_ref` (python/oeh-eval
   `examples/robotwin-campaign.json`; the hybrid condition also names
   `configuration.codex_home`) and run the campaign with `oeh-eval run`, with
   `OEH_CODEX_HOME` set to that same directory for the campaign's quota gate. Each
   execution gets a fresh launcher, server and client. The runtime's own evidence
   (kernel log, events, seal) goes to the frozen
   `output`/`<run id>-<attempt directory hash>/<mode>` (`ROBOTWIN_RUN_ID`), which the
   campaign attaches; the run id is also the native `ckpt_setting`.

Standalone (outside a campaign), the runner needs what the launcher provides:
`ROBOTWIN_PATH`, `ROBOTWIN_TEST_NUM=1`, `OEH_POLICY_CONFIG`,
`OEH_EVAL_EVENTS` (a path that does not exist yet), `OEH_CODEX_HOME` for a hybrid,
`ROBOTWIN_RUN_ID`, `PYTHONPATH=<RoboTwin>:<OpenWAM>/benchmarks/robotwin`, the cwd
at the RoboTwin checkout, and a running OpenWAM server on the host and port of the
`--config` file:

```bash
python -m oeh_policy.robotwin_runner --config robotwin-policy-config.yml --overrides \
  --task_name stack_bowls_two --task_config demo_clean --ckpt_setting one-attempt \
  --seed 0 --policy_name oeh_policy.robotwin_entry --instruction_type unseen
```

The endpoint verifies local checkpoint bytes, normalizer bytes, benchmark
source and client files. The released WebSocket protocol does **not** attest
which weights a remote server actually loaded; in a campaign the launcher starts
the server from the frozen checkpoint directory and the server reports the
arguments it built its engine from. No live RoboTwin episode or benchmark outcome
was produced by the fixture tests.
