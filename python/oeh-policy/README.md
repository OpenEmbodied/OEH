# OEH internal manipulation policy — first experiment

RoboTwin's pinned endpoint is documented in [ROBOTWIN.md](ROBOTWIN.md) and
LIBERO/LIBERO-Plus in [LIBERO.md](LIBERO.md). The RoboDojo method below is the
dual-arm reference that the embodiment profiles generalize.

Reviewable simulation implementation. **No live OpenWAM/RoboDojo result has been
produced for this method.** Local tests run a real OEH kernel, synthetic VLA/model
services, and a synthetic native environment. They establish execution and evidence
contracts. The five-seed, three-condition campaign awaits code review, server paths,
the actual checkpoint and task configuration, and the final slow policy freeze.

## Embodiment profiles

Every policy configuration names its `embodiment` (`profiles.py`). The profile
fixes, for fast and slow alike, the native action, observation mapping,
primitive-limit shape, slow persona, primitive set, gripper and quaternion
conventions and slow-brain cameras. Preflight rejects a missing profile or one
that does not match the benchmark.

| Profile | Benchmarks | Native action | Slow method |
| --- | --- | --- | --- |
| `single_arm_eef` | `libero`, `libero_plus` (`libero-plus` accepted) | 7D OSC delta; EEF10 state from `robot0_eef_quat` (xyzw); gripper native sign, -1 open / +1 close | `single_arm.py`, `method_single_arm.txt`, cameras `agentview` + `eye_in_hand` |
| `dual_arm_ee16` | `robodojo`, `robotwin` | per arm xyz + wxyz + gripper (1 open / 0 closed, previous command) | `actions.py`, `method.txt`, three RGB views |
| `mobile_arm_eef12` | `robocasa365` | 12D: OSC_POSE delta in the mobile base frame, gripper native sign (+1 close), base forward/side/yaw, torso, control mode; state: base world pose and grip-site pose in the base frame (xyzw), finger joints | none: review mode only (`robocasa365_review.py`, prompt set `teacher/robocasa365/`), three RGB views |

The shared `Runtime` asks the benchmark contract for everything
profile-specific: `make_method(cfg, backend)`, `intent_schema`,
`project_observation`, `model_observation` (the VLA's input; a LIBERO subgoal
replaces the prompt here), `subgoal_observation` (a slow `vla` decision),
`escalated` (called once an escalation payload is built), `validate_action`,
`motion_features` (escalation stall inputs), `camera_payload` and
`ledger_payload`. Loops that submit one native action per official call (LIBERO
`predict`, RoboTwin `eval`) use `Runtime.next_action()`: rows of an admitted
chunk are served across calls, and a `FollowingRows` chunk computes each later
row from the newest observation and admits it just before its submission.
Condition 3 (`mode: hybrid`) runs on all four benchmarks; pure `slow` remains a
RoboDojo-only configuration.

## Evidence and implementation scope

This work is isolated on `codex/oeh-policy-method`, based on the primitives branch
`8d2bfeb`, merged with remote main `1e6f0b2` and committed OEH Eval `33e96f9`.
The sibling evaluation worktrees and their active edits are untouched. The inherited
historical reports are reference evidence, not results of this implementation.

| Reference | What the evidence supports |
| --- | --- |
| `docs/vla-integration-open/live-trial-report.md` | External Python brain, π₀.₅, real OEH kernel and RoboDojo: two native successes on one fixed development case. |
| `docs/vla-integration-open/native-brain-proposals.md` | Rust internal brain originates VLA intents through a real kernel; model/robot fixtures are synthetic. |
| `docs/vla-integration-open/evidence/organize_table/REPORT-organize_table-success.md` | A completed historical RPent GPT+π₀.₅ `organize_table` run: 830/1000 steps without reset; 320 VLA and 510 analytic steps. The saved recipe is an incomplete exploration fragment, not that exact successful trajectory. |

The last experiment motivates the sequence **grasp → assess lift → carry →
supported release → assess placement → retreat/home** and the separate ledger of
gripper commands. Its OEH port had only offline verification. This package supplies
the missing internal closed-loop implementation. It changes the action interface to
official OpenWAM EE commands and uses the permitted RGB views; the historical
RGB-D/joint-control recipe is not reproduced exactly. Effectiveness must be measured
in the new experiment.

## One endpoint, two frozen configurations

| Condition | Endpoint behavior |
| --- | --- |
| OpenWAM-alpha direct | Existing `OEHEvalOpenWAM` adapter and official OpenWAM model. |
| OpenWAM-alpha through OEH(fast brain) | `OEHInternalPolicy`, `mode: fast`. A deterministic SDK brain proposes the full official VLA chunk. No GPT calls, changed instruction, extra normalization or silent clipping. Invalid actions fail closed. |
| GPT + OpenWAM through OEH(slow brain) | The same `OEHInternalPolicy`, `mode: slow`. Rust `NativeBrain` selects a VLA subgoal/prefix or a bounded manipulation primitive. Provider, model, instructions and budgets are frozen separately. |

```mermaid
flowchart LR
  A[Official RoboDojo episode loop] --> B[Permitted RGB and EE state]
  B --> C[Internal fast or slow brain]
  C --> D[OEH admission and execution lease]
  D --> E[Official OpenWAM or EE primitive]
  E --> F[Per-action native gateway]
  F --> G[RoboDojo take_action]
  G --> H[Execution acknowledgment]
  H --> D
  G --> I[Native evaluator and OEH Eval evidence]
```

The slow brain sees three RGB images resized within 320×240, EE state, the last
acknowledged gripper commands, current phase/target and executed-step count. The
VLA receives the official full-resolution RGB/EE projection, with an explicit
subgoal in slow mode. No task outcome, layout identity, object pose oracle, depth,
reward, evaluator budget state or native success enters either model observation.
The Rust isolation option reconstructs the exact camera wake, clears other state
and events, ignores steering, disables review and restricts advertised/executable
tools to `robot_oeh_manipulate`. Each attempt has a fresh knowledge directory.

The method is sequential: one current observation, one admitted intent and one
outstanding action prefix. Each model turn has one call and no provider retries.
VLA, relative translation, explicit gripper motion, wait and home all go through
the same capability. Relative moves are at most 3 cm, with Cartesian interpolation
of at most 5 mm per update; orientation interpolation is bounded by a roughly
25 mrad target. Short prefixes may stop before the requested target. The brain
must observe again. All numeric actions must fit the frozen robot workspace.

Visual grasp/placement assessments are model estimates. The phase checks enforce
observation checkpoints; they do not prove grasp or supported placement. There is
no depth-based geometry, collision checker, protected-object memory or calibrated
grasp detector here. Home follows a direct interpolated path and requires open
grippers. These limits require development trials before any effectiveness claim.
No physical robot control is implemented.

## Execution and evidence contracts

`get_action` returns proposed EE rows while the real OEH motion capability retains
its execution lease. The companion deploy wrapper calls `before_action` immediately
before each native submission, then `after_action` only after `take_action` returns
and the next state is available. The XPolicyLab generic RPC carries exactly one
`obs` payload for every custom method. Tickets are single-use and bound to the
exact action hash. Kernel loss, cancellation, stale intents, changed actions and
budget exhaustion stop subsequent submissions. An uncertain submission is never
retried. Cancellation cannot undo a native simulator step already submitted.

The wrapper calls the pinned official single-environment episode loop. It stops
that loop when native termination occurs inside a chunk. Its cached post-step
observation preserves the original loop's observation/update cadence. The server
owns official wire-image decoding; the gateway never changes image channels.

Each runtime directory contains frozen configuration and identities, policy events,
raw kernel events, exact slow-model requests, logs and a recursive SHA-256 seal.
The OEH Eval sidecar separately materializes policy observations and records actual
native submissions. Validation joins proposals, kernel admissions, authorizations,
native submissions and receipts. A receipt establishes returned native command
execution, not achieved motion or task success. Missing model usage and cost remain
unknown; no zero-cost assumption is made. RPC timings and actual model calls have
distinct `method` values. Full safety/health events remain in the kernel log.

OEH Eval still owns attempt accounting, matching by actual layout/initial observation,
native judgment and aggregation. Its frozen baseline validates sidecar consistency;
run the additional `check-evidence --sidecar` check before accepting this internal
policy's result. The current active evaluation branch may require a new adapter
allowlist entry when this policy is integrated; no sibling validator is bypassed.

## Local reproduction

From this worktree, using Python 3.11+ and the repository's Rust toolchain:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e python/oeh-sdk -e 'python/oeh-policy[test]' -e python/oeh-eval
POLICY_CARGO="$HOME/.cargo/bin/cargo" scripts/test-policy.sh
cargo test -p oeh-brain --locked --features tls
cargo clippy -p oeh-brain --all-targets --locked --features tls -- -D warnings
```

Tests need permission to bind local sockets. They cover nested evaluator-field
exclusion, gripper command preservation, action limits, cancellation, budget edges,
early terminal conditions, ambiguous submissions, kernel loss, fast action parity,
the internal Rust supervisor sequence, and the full official-loop → Model endpoint
→ kernel → native receipt path. Synthetic fixtures contain explicit oracle markers
and are identified as synthetic in their frozen records.

## Prepare the live host after review

The deployment contract was inspected at XPolicyLab
`a768326d05f68d421542636e6467bea7ef6bbe42`. The installer requires the exact official
OpenWAM deploy SHA-256 `a114b1f8168b3c170d2f20389cca63de6e9ef413b12a859e8129923c031cf685`.
Review source changes before accepting another version. Use the RoboDojo and
OpenWAM source/asset pinning instructions in `python/oeh-eval/README.md`.

1. Install `oeh-sdk`, `oeh-policy` and `oeh-eval` in both the policy and simulator
   Python environments. Keep the official OpenWAM dependencies in its policy env.
2. Build the kernel with `cargo build -p oeh-cli --locked --features oeh-brain/tls`.
3. Run `oeh-policy install /absolute/path/to/RoboDojo/XPolicyLab`. It creates a
   separate `policy/OEHInternalPolicy` directory and leaves OpenWAM untouched.
4. Fill `examples/openwam-slow.template.json`. Obtain workspace bounds, native step
   budget, checkpoint/source paths, normalization, provider identity and compute
   facts from the reviewed server. Verify whether initial gripper state really
   represents the previous command. Do not fill this declaration by assumption.
   Provider configuration uses environment-variable names for secrets.
5. Create a fast template with identical OpenWAM/input/action/budget settings,
   set `mode: fast`, and remove `brain`. Keep the same native endpoint for both.
6. Freeze both: `oeh-policy freeze slow.template.json slow.frozen.json`, and
   likewise for fast. `oeh-policy check slow.frozen.json` verifies file identities.
   Changing method, provider configuration, code, weights or limits needs a new
   freeze and a new campaign. The policy checkpoint hash covers the entire
   checkpoint directory; OEH Eval's separately named weight-set hash covers sorted
   safetensors. Do not substitute these two hashes for each other.
7. Fill the OEH Eval five-seed development manifest. For conditions 2 and 3, use
   `policy.kind: oeh`, the same `OEHInternalPolicy` directory and endpoint, and
   `configuration: {"policy_config": "/absolute/path/to/fast-or-slow.frozen.json"}`.
   Include the frozen file, all its `identity_files`, the provider declaration,
   native task/robot configuration and the installed adapter in campaign identities.
   Record all additional slow inputs/calls/model identity explicitly. Freeze the
   same weights, normalizer, robot, native budgets, compute and action limits for
   comparisons that require them. Match native step/chunk limits in both manifests.
8. Export `OPENWAM_ROOT` and `OPENWAM_DEPLOY_CONFIG` to the same absolute paths as
   the frozen official constructor settings. The launcher must name those same
   sources and checkpoint; mismatches are rejected before model loading.

The existing `oeh-eval run --config ... --output ...` invokes RoboDojo's official
`robodojo.sh eval --eval-num 1` path. `OEH_EVAL_INTERNAL_CONFIG` selects the frozen
policy configuration. `ROBODOJO_RUN_ID` creates a fresh
`<configured output>/<run-id>/<fast-or-slow>/` runtime directory. One server serves
one episode; repeated reset fails. `OEH_POLICY_CONFIG` is the manual-run fallback.
Use the environment's matching model and simulator Python environments, not the
local synthetic test environment.

After each completed attempt, validate both records:

```bash
oeh-eval validate /absolute/path/to/campaign/attempts/attempt-id
oeh-policy check-evidence /absolute/path/to/policy-output/run-id/slow \
  --sidecar /absolute/path/to/attempt-native-events.jsonl
```

The native sidecar path is the attempt's `OEH_EVAL_EVENTS`; retain its original
contents. Preserve failed preflights, aborted and unjudged attempts. Compare all
three conditions on the five fixed seeds under one frozen development campaign,
then report native success, all-attempt reliability, action parity, overhead,
usage/cost and evidence completeness separately. Five development episodes per
condition can test feasibility; a gain in benchmark effectiveness remains an
empirical question. Held-out outcomes must not be used to revise this policy.

## Review map

- `oeh_policy/model.py`, `deploy.py`: the shared endpoint and official-loop boundary.
- `oeh_policy/runtime.py`, `gateway.py`: actual kernel ownership, leases and receipts.
- `oeh_policy/actions.py`, `method.txt`: the candidate internal manipulation method.
- `oeh_policy/profiles.py`: embodiment profiles and their preflight checks.
- `oeh_policy/single_arm.py`, `method_single_arm.txt`, `osc_controller.py`: LIBERO's
  single-arm slow method and the frozen robosuite OSC scale.
- `oeh_policy/robotwin_hybrid.py`: RoboTwin's EE16 adapter onto the dual-arm method.
- `oeh_policy/contracts.py`, `evidence.py`, `cli.py`: frozen inputs and evidence checks.
- `crates/oeh-brain/src/native/vision.rs`: evaluator-state isolation in the Rust brain.
- `tests/test_endpoint.py`, `tests/test_runtime.py`: real-kernel integration evidence.

## Zero-policy (D6) configuration

Use the existing `mode: "review"` configuration with **no `stmem` or `semmem` keys** for the original task policy with all added memory disabled. Existing fast/slow/hybrid modes also remain non-memory. Do not set `semmem.policy: "zero-policy"`: SemMem selection is only meaningful in `review-stmem`.

Zero keeps the original task prompt, action schema, observations, execution state, normal LLM conversation and explicitly configured non-memory context/budget behavior. It allocates no STMem/perception worker or spatial notification state, exposes no memory auxiliaries, and performs no EventTree/lifecycle/clock/frame processing. It is distinct from Context base-policy and SemMem base-policy, which retain memory. `review-stmem` and its enabled-memory configurations are unchanged. Historical experiment configurations retain their original meaning.

## Research implementation layers

- `oeh_policy/perception/`: camera geometry, DA3/SAM3 worker/inference, cross-view utilities and existing legacy annotation helpers.
- `oeh_policy/memory/`: spatial/semantic storage, frame history, queries/updates, EventTree, lifecycle and memory descriptions.
- `oeh_policy/context/`: zero/base delivery, model views, execution-state presentation and bounded input projection.

Old module imports forward to the same implementation objects; the original perception/inference `python -m` entrypoints remain available. Runtime/teacher/model transports, benchmark adapters, worker orchestration (`stmem_runtime`), CLI dispatch, and shared budget machinery remain outside these packages. The canonical interaction contract and original benchmark prompt resources remain in their existing locations and are included in the wheel. This relocation changes import paths only; algorithms, schemas, checkpoints and action ordering are unchanged. See `SemMemPlan.md` C2/C3 for scope and validation history.
