# LIBERO and LIBERO-Plus OEH policy port

This is the OEH side of the released OpenWAM-alpha **single-task** path. It holds no
live LIBERO/Plus result. All loop tests use a stub simulator and a fake model behind
the real released client code. Native `env.step(...).done` in the released
`single_eval.py` remains the only task success source; OEH records authorization and
evidence, never success.

## Pinned native contracts

| | LIBERO | LIBERO-Plus |
| --- | --- | --- |
| Benchmark id (campaign, config) | `libero` | `libero_plus` (the OpenWAM folder stays `benchmarks/libero-plus`) |
| Benchmark source commit | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | `4976dc30028e805ff8094b55501d532c48fec182` |
| Released OpenWAM source | XPolicyLab `fa431ec`, `policy/OpenWAM/OpenWAM` | Same source, separate `benchmarks/libero-plus` client |
| Checkpoint | OpenWAM-Alpha-Sim-LIBERO | **Same LIBERO checkpoint** |
| One-task seed/RNG | 42, environment seeded | 10000, global RNG seeded |
| Before policy | 30 native 7D settle steps | 30 native 7D settle steps |
| Model input | Rotated/resized official head/wrist PNG, task text, achieved EEF10 | Same slots; perturbations remain native |
| Model output | Raw EEF10 | Raw EEF10 |
| Native action | Official client converts EEF10 to 7D OSC delta | Same released conversion |
| Embodiment (required in every config) | `single_arm_eef` | `single_arm_eef` |

One attempt is one rollout, so it is **not** LIBERO's 50-trial protocol or
LIBERO-Plus's category aggregate. Never label it benchmark performance.

## How an OEH condition runs

The campaign (`python/oeh-eval`, `oeh_eval.libero`) launches two processes per attempt
and records both command lines. Fast (condition 2) and hybrid (condition 3) run the
same way; only the frozen config differs.

```bash
# policy env (py3.11); a hybrid server also gets OEH_CODEX_HOME from the campaign
python -m oeh_policy.libero_server --config <frozen config> --host 127.0.0.1 --port <free port> --attempt-id <id>
# simulator env (py3.10)
python -m oeh_policy.libero_eval --oeh-config <frozen config> -- \
  --config <openwam>/benchmarks/<libero|libero-plus>/policy_config.yml --suite <suite> --task-id <id> \
  --trial-start <init_state_index> --num-trials 1 --seed <42|10000> --host 127.0.0.1 --port <port> \
  --result-dir <attempt>/native-results
```

Both config paths default to the campaign's `OEH_EVAL_INTERNAL_CONFIG.policy_config`
and must agree with it when given.

`libero_server` builds the official OpenWAM server through the released
`openwam.deploy.server.main`, with the same flags as the direct condition
(`--config <deploy.yaml> --ckpt-dir --ckpt-name --device --denoise-steps 10
--denoise-mode sync --inference-mode sync --inference-horizon 10`, from the frozen
`official_server` block), checks the imported source path and hash and the EEF
representation, reports the effective arguments (`runtime-config-policy.json`), and
replaces only the WebSocket loop with `LiberoService`. `libero_boundary.py` filters
the exact wire payload immediately before the released `PolicyServer.predict`; the
released server then preprocesses and calls its model. Each predict is
`serve_step`: observe, take the next admitted row (a fresh fast decision, a slow
decision, or the next row of an admitted primitive chunk) and authorize it. Every
reply carries the OEH runtime events emitted since the previous one (`oeh_events`);
a readiness ping on its own connection does not start or end an episode; the process
exits after its one episode connection closes, with the runtime sealed under
`<output>/<attempt id>/<mode>`.

`libero_eval` runs the released `single_eval.py` `main` through
`oeh_eval.libero_official`, the same hook the direct condition uses: the official CLI
merge with `policy_config.yml`, reset, seed, init state, 30 settling steps,
termination and `results.json` are untouched. It swaps only the official client's
transport and wraps `env.step`. The transport sends one model request without retry
(released `predict_once`) and waits up to `decision_seconds + 15 s` (fast) or
`3 × decision_seconds + 15 s` (hybrid: a refused fast decision, its turn end and a full
slow decision) for the reply. The wrapper admits only the exact official 7D
conversion, submits it once, then returns a receipt with the native post-step
achieved EEF10 and `done`. An exception after native submission is an ambiguous
attempt, never a reason to resend the step. The released direct WebSocket client may
reconnect and resend an ambiguous model request; record that reliability difference
in any comparison. The client writes the campaign sidecar live (`OEH_EVAL_EVENTS`):
the wire observation as sent, `native_settle`, `native_action_submitted`,
`native_step_completed` and the forwarded server events (escalations, model calls,
usage included); `native-submissions.json` remains an extra attachment.

## Configuration

Fill `examples/libero{,-plus}-fast.template.json` or
`examples/libero{,-plus}-hybrid.template.json` (pod paths already set; `FILL_` compute
identities, and the task in `native` must be the campaign's panel case) and freeze it.
Freezing refuses an existing output file.

```bash
python -m oeh_policy.libero_config freeze \
  python/oeh-policy/examples/libero-hybrid.template.json /workspace/oeh-campaign/campaign/libero-pilot/hybrid.frozen.json
python -m oeh_policy.libero_config check /workspace/oeh-campaign/campaign/libero-pilot/hybrid.frozen.json
```

The campaign preflight compares every value the frozen config shares with the
campaign (source and benchmark roots, checkpoint and its sha256, deploy config,
device, `official_server`, native protocol and task, step limit), requires
`embodiment: single_arm_eef`, and for hybrid also the OSC interpreter and the Codex
home (below).

## Condition 3: hybrid (single_arm_eef)

Fast uses the shared OEH runtime's benchmark contract seam and the separate
simulation readiness distiller; it needs a built kernel containing
`distill-sim-ready`. Hybrid (`mode: hybrid`) keeps that fast path unchanged until
an escalation and adds the single-arm slow method; a pure `slow` mode is not a
condition.

- **When.** The frozen escalation schedule (plan §1) runs on LIBERO's own 20 Hz
  control clock: `ControlEnv(control_freq=20)` in LIBERO `8f1084e`
  `libero/libero/envs/env_wrapper.py:27` (LIBERO-Plus `4976dc3` line 191), and the
  released `single_eval.py` `_make_env` passes no other rate. The freeze refuses
  another `control_hz`. The fast path is validated exactly as in condition 2
  (finite, `|a| <= 1` after the official conversion, which clips), so a gate
  rejection can only come from a malformed action; periodic review and stall
  are the working triggers. The stall's gripper-reversal count uses the sign of
  the native gripper command, which is what robosuite's Panda gripper consumes.
- **What Codex sees** (`LiberoContract.camera_payload`, then the Rust isolation
  whitelist): the released client's own encoded `agentview` and `eye_in_hand`
  views, the task prompt, the achieved EEF10, the last native gripper command,
  phase/target, the active subgoal, the previous receipt and the escalation
  reason/simulated time. Never success, reward, layout or oracle state.
- **Capabilities** (`single_arm.py`, persona `method_single_arm.txt`):
  `vla` replaces the prompt with the brain's subgoal for this and every later
  fast decision until the next escalation; `move_relative` (at most 3 cm),
  `gripper` (native sign, -1 open / +1 close), `wait` and `home` (toward the
  first-seen pose, only with an open gripper) emit up to 32 rows.
- **Rows.** robosuite's `OSC_POSE` with `control_delta` sets its goal to the pose
  achieved at the start of a step plus the scaled delta, so a precomputed chunk
  of deltas would drift with the tracking lag. Each primitive row is therefore
  computed from the latest achieved EEF10 so the goal lands on a reference that
  advances at most 5 mm and 25 mrad per row (the dual-arm bounds) and then
  holds; rows are clipped to `[-1, 1]` and each is admitted just before its own
  `env.step` (`FollowingRows`, `Runtime.next_action`). The released client still
  converts every action: a primitive row travels as a raw EEF10 synthesized so
  that the pinned `native_eef10_to_libero7d` maps it back (the server admits the
  official conversion's output, so the ticket digest matches the client's).
- **OSC scale.** `osc_controller: {"python": <LIBERO env interpreter>}` is
  resolved at freeze time: the interpreter reports where its robosuite lives
  (`importlib` find_spec, without importing robosuite), the version must be the
  pinned 1.4.0 (OpenWAM `benchmarks/libero*/environment.yml`, `setup_env.sh`), and
  `controllers/config/osc_pose.json` is hashed and its ranges recorded. A missing
  file or other version fails the freeze and every later `check`. The server's
  `check` re-runs that interpreter, so the policy process must be able to execute
  it; the campaign requires it to be the condition's own simulator interpreter
  (`policy.eval_env/bin/python`).
- **Bounds.** The wire state is world-frame `robot0_eef_pos`, and the arena
  offset of LIBERO's `MountedPanda` base is not observable; the base is only
  translated, so primitive targets are checked against a box in base axes
  anchored at the first EE position seen after the frozen settle (a primitive
  may not move the EE further outside it). The 0.5 m extents are a design
  value, recorded in `bounds_source`.
- **Codex home.** The runtime's `codex exec` provider reads the Codex home from the
  variable its declaration names (`OEH_CODEX_HOME`). The campaign passes it to the
  hybrid server from the condition's `configuration.codex_home` or its own
  environment, and fails preflight when neither names a directory.
- **Budgets.** `decision_seconds` bounds every decision of the hybrid condition,
  fast ones included; the template's 180 s is the plan's per-decision budget.
