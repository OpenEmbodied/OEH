# OEH Eval

OEH Eval is an evaluation runner and evidence validator. It does not contain a
brain, planner, GPT policy, OpenWAM model, or a replacement success function.
The benchmark owns task judgment. RoboDojo, LIBERO, LIBERO-Plus, and RoboTwin
have separate adapters and share the campaign runner, recorder, and report.
The campaign pins RoboDojo commit
`ee67a1468510da7624a089164402359f2afc72c8` (the native source of the frozen
`robodojo_panel60_v1` panel) and XPolicyLab commit
`fa431ecd893ee706883e64fe5fe1464ec8cd928d`, whose vendored `policy/OpenWAM`
`deploy.py` matches `PINNED_OPENWAM_DEPLOY_SHA256`. The adapter was first
written against RoboDojo `726e9aa`, XPolicyLab `a768326` and OpenWAM `90e94ae`.
The agreed campaign plan is `docs/oeh-campaign-open/plan.md`; the frozen task
panel is `examples/task-panel.json`, and a campaign bound to it through
`task_panel` refuses to run until the cases of every benchmark the panel covers are frozen (a panel may cover any
of the four; RoboDojo panel60 covers RoboDojo only). All four
benchmarks are frozen: RoboDojo from `robodojo_panel60_v1`; LIBERO by suite
index 0 (libero_90 is not accepted by the pinned OpenWAM `single_eval`, so its
slot is a third spatial task); LIBERO-Plus by lowest id per perturbation
category from the 28-task spatial subset; RoboTwin from the tasks the earlier
evalbench baseline exercised plus `adjust_bottle`. RoboDojo, LIBERO, LIBERO-Plus
and RoboTwin campaigns bind to the panel.
Pin the live host's
sources in each campaign manifest and review upstream changes before using
another revision.

## eval/stable: the default evaluation, the gate, the known issues

- **Default evaluation**: `examples/matrix/eval-stable-robodojo-panel60.yaml`. RoboDojo panel60 (the GPT-as-Policy
  paper's frozen 60 cases, 10 tasks and 13 runtime tasks, native source RoboDojo `ee67a14`), OpenWAM-Alpha-Sim-RoboDojo
  direct and the same model through OEH (fast), one sealed attempt per case and condition (120 attempts). Its panel
  file, `examples/task-panel-robodojo-panel60.json`, is frozen on a pod from the pinned assets with
  `ops/panel/list_robodojo_layouts.py` and `ops/panel/select_panel60.py` (commands in the spec's header).
- **RoboDojo call limit**: RoboDojo's official client gives one policy call 120 s (its eval_env never passes
  `request_timeout_s`), so compile refuses an OEH config whose longest call could exceed it less a 10 s margin, and a
  first decision shorter than the others. A fast decision's budget covers inference and its whole 32-row chunk (oeh-v1:
  up to 31.3 s): the default spec gives every decision 90 s. No `oeh_hybrid` condition fits RoboDojo's client.
- **Gate**: `scripts/test-eval.sh` runs this package's and `oeh-policy`'s tests against a real kernel, prints every
  skip reason and fails above the known skips (CI job `eval`). Test dependencies: pytest, pytest-asyncio, numpy,
  pillow, pyyaml, websockets, opencv-python-headless.
- **Known issues**: `docs/eval-stable/known-issues.md`: every known defect and limitation with its status, the latest
  verification, and what has not run yet. `oeh-eval scan-credentials <dir>` lists credential-shaped strings in records
  (tables and `pod.sh pull` refuse records holding one).

### Merged policy ports: integration status

The `oeh-policy` LIBERO, LIBERO-Plus, and RoboTwin fast boundaries are present
in this integration checkout. Their synthetic native-boundary tests use the
real OEH kernel, and the RoboTwin sidecar now passes OEH Eval's observation,
native vector action, admission, and receipt importer. LIBERO and LIBERO-Plus
are wired: every condition runs the pinned OpenWAM `single_eval.py` (see
[LIBERO and LIBERO-Plus](#libero-and-libero-plus)). RoboTwin is wired: every
condition, hybrid included, runs the pinned `script/eval_policy.py` at `0aeea2d`
through OpenWAM's wrapper and is judged from the per-episode native success count
(see [RoboTwin](#robotwin)). No live episode or benchmark performance claim
follows from these tests.

## Contracts

`Scenario` declares task/reset, permitted observations, action representation,
budgets, and terminal conditions. `Judge` reads the benchmark's native result.
`EpisodeRecorder` freezes identities, appends timestamped events with a hash chain,
attaches source files, and validates the final seal. `campaign.py` schedules one
configured condition at a time and evaluates configured comparisons between trials.

Every attempt has `manifest.json`, `events.jsonl`, `seal.json`, and attached evidence.
Failures before launch also get a sealed attempt. `report.json` keeps native valid
success and all-attempt reliability distinct. Missing usage is `null`, never zero.
Attempt `status` is `completed`, `invalid_evidence`, `aborted`, `preflight_failed`,
or `unjudged`. `completed` requires a valid native judgment and all required
evidence. A valid native judgment with missing or malformed policy evidence is
sealed as `invalid_evidence`, with `status_reason` and `evidence_issues` in both
the seal and report. The native result stays visible as a separate fact. The
report counts each status per condition and gives evaluable native outcomes
separately from all native-valid outcomes. When reading older sealed attempts,
the report explicitly classifies `completed` records with incomplete evidence as
`invalid_evidence` and retains their original `sealed_status`.
`oeh-eval validate` displays the same evidence-aware status, its reason, and the
native judgment separately. Comparison failures identify both attempt IDs and
their statuses and reasons.
The planned seed is frozen before reset. The actual layout and initial observation
are only knowable after reset and are bound to the sealed native outcome and
observation evidence before a pair is accepted.

The RoboDojo example uses campaign schema `oeh.eval.campaign.v2`; the other
adapters use `oeh.eval.campaign.v3` with an explicit `adapter` and
`benchmark_settings`. Both accept any nonempty mapping of condition IDs.
Each condition declares its policy entry, model identity, inputs, budgets, compute
conditions, configuration, identity files, and evidence requirements. The adapter
selects its direct instrumentation by `policy.kind`, never by condition ID.
`comparisons` is a separate list of IDs and left/right condition references. Each
comparison declares `match_on` and `require_equal` paths into the condition spec.
RoboDojo requires actual layout and initial observation in `match_on`; `seed` may
also be required. An unequal or missing required setting is reported for that
comparison, without rejecting other conditions or comparisons.

The first phase example has three conditions. Its 1↔2 comparison requires the
same checkpoint, normalizer, observations, action limits, budgets, and compute
conditions. Its 2↔3 comparison separately requires the shared OEH adapter and
endpoint. Condition 3 has its own GPT identity and configuration slot; the
package does not choose or implement them. To add condition 4, add a unique entry
under `conditions` and optionally add comparisons referencing its ID. No framework
edit or fixed condition count is needed.

## Install and prepare a live RoboDojo host

Use a dedicated RoboDojo checkout and its matching XPolicyLab submodule. Follow
[RoboDojo's installation and evaluation guide](https://robodojo-benchmark.com/doc/usage/)
and [XPolicyLab's policy contract](https://github.com/XPolicyLab/XPolicyLab). Install
the `oeh-eval` package in the RoboDojo simulator environment; the direct adapter's
`deploy.py` imports it there. OpenWAM's policy environment needs its official
dependencies and the selected checkpoint.

```bash
python -m pip install -e /absolute/path/to/oeh-eval/python/oeh-eval
oeh-eval install-direct-adapter --xpolicylab-root /absolute/path/to/RoboDojo/XPolicyLab
```

The installer creates `policy/OEHEvalOpenWAM`, a separate evaluation adapter. Its
model class is the official XPolicyLab OpenWAM model; its deployment function calls
the official OpenWAM `eval_one_episode` loop. The wrapper records policy observations
and actions and removes evaluator-only fields before the model call. It forces one
environment (`eval_batch: false`) so each command yields one native detail.
Preflight verifies that `policy.kind: openwam_direct` points to this generated entrypoint and the
official OpenWAM source link. No model weights or upstream source files are edited.

The OEH conditions need an externally supplied XPolicyLab policy directory that
routes observations and action chunks through the **same OEH endpoint**. That adapter
must implement XPolicyLab's `reset`, `update_obs`, and `get_action` contract and
produce the OEH admission, receipt, execution, and usage events below. Install an
evaluation entrypoint around its external `Model` class:

```bash
oeh-eval install-oeh-adapter --xpolicylab-root /absolute/path/to/RoboDojo/XPolicyLab --source-policy ExternalOEH
```

This creates `policy/OEHEvalExternalOEH` with the official OpenWAM episode loop,
the external OEH model class, and an OEH Eval owned observation boundary at the
actual XPolicyLab `model_client.update_obs` call. The boundary projects the frozen
permitted inputs, rejects evaluator-only fields before transmission, and records
the transmitted observation. Preflight rejects a replaced deployment entrypoint.
OEH Eval does not implement the external adapter's policy behavior.
The example's OEH conditions point to the same generated policy directory and endpoint;
their frozen `configuration` values select the supplied configuration.
The test proves the XPolicyLab client call receives only projected fields. What
the external OEH server passes to its internal model remains a live host boundary
to verify with server-side instrumentation.

For the campaign pilot, copy [the pilot template](examples/robodojo-pilot.json),
which is bound to the frozen task panel; the older
[five-seed template](examples/robodojo-five-seed.json) is kept for reference. Fill every
absolute path and identity. `checkpoint_sha256` is the SHA-256 of the concatenated
hex SHA-256 values of all `*.safetensors` files in sorted filename order. The
normalizer field is the SHA-256 of `normalization_stats.npy`. Add the official
task/environment configuration and asset manifest files to `identity_files`.
Verify the task's actual step limit, OpenWAM chunk length, action limits, GPU
allocation, device/driver/simulator versions, environment identities, and selected
policy configuration before running. The `compute` block requires one trial at a
time. Store no secrets
in the campaign file.

```bash
oeh-eval run --config /absolute/path/to/campaign.json --output /absolute/path/to/campaign-output
oeh-eval report --campaign /absolute/path/to/campaign-output
oeh-eval report --campaign /absolute/path/to/campaign-output \
  --config /absolute/path/to/campaign.json --official
oeh-eval validate /absolute/path/to/campaign-output/attempts/<attempt-id>
```

The run resumes sealed attempts only when the campaign config and frozen source,
checkpoint, normalizer, and adapter identities match. A condition-specific freeze
failure becomes that condition's preflight failure and does not stop other
conditions. Each RoboDojo invocation uses
its official `robodojo.sh eval` path with `--eval-num 1`. It captures the native
`_result.json` from that invocation and rejects an absent or multi-episode result.
Run a fresh campaign directory when any frozen condition changes.
Use `split: development` for iteration. For `split: sealed`, run on a host whose
RoboDojo native result directory and OEH Eval campaign output are access restricted
until the campaign ends; the package suppresses interim reports but cannot hide
files from users with direct host access. The sealed runner rejects `--stop-after`.
It publishes a report only after every configured condition/seed attempt is
recorded, including failed, invalid, and unjudged attempts. A mismatched
comparison does not suppress the final failure report.

The official summary command makes a campaign-only view of the native result
folders and calls RoboDojo's own summarizer. The view groups every condition
under its own path identity even when conditions share an OEH policy adapter;
the native result files are unchanged. A five-episode single-task pilot is
below RoboDojo's full cell size, so an empty official summary cell is expected.
The pilot's per-episode native outcomes and OEH Eval diagnostics remain available
in `report.json`; they are not a full benchmark score.

## Event sidecar for OEH adapters

The runner provides `OEH_EVAL_EVENTS`, `OEH_EVAL_CONDITION`,
`OEH_EVAL_ENDPOINT`, `OEH_EVAL_INTERNAL_CONFIG`, and
`OEH_EVAL_PERMITTED_OBSERVATIONS` to the benchmark process.
The generated direct and OEH entrypoints emit observation and native-submission
events at the XPolicyLab boundary. The external OEH adapter supplies its own
proposal, admission, receipt, execution, model-usage, and safety events with
related identities:

| Event | Required payload |
| --- | --- |
| `observation` | `sha256` of the projected `descriptor`, `index`, `fields`, and materialized array `files` |
| `action_proposed` | `sha256` of the native action dict, unique `index`, and `action` |
| `oeh_admission` | Unique `trace_id`, `action_index`, `proposed_action_sha256`, `verdict` (`allow`, `clamp`, `deny`, `ask`) |
| `oeh_receipt` | `trace_id` of an admitted action and `executed_action_sha256` |
| `action_executed` | `trace_id`, `sha256` of the native action dict, and `action` |
| `native_action_submitted` | Hash and native action actually sent to the RoboDojo task environment by the OEH entrypoint |
| `model_call` | `method`, `duration_ms`, `model_id`, `input_sha256`; additional model calls require a unique `request_id` |
| `usage` | Unique `request_id`, final `total_tokens`, optional `cost_usd` and `model_id`; omit the event if unknown |
| `safety_event` | kind, trace, source time, and evidence reference |

The direct path can attest to the action submitted to RoboDojo and completion of
its native step call. It cannot infer the simulator's lower-level interpolated
commands from that boundary. OEH conditions must provide their admission and
execution receipts. The report marks missing evidence; it never invents a receipt.
RoboDojo's `_result.json`, rather than any sidecar field, supplies success and score.
Any condition with an additional GPT model should identify those calls with its frozen
`gpt_model_id` and record provider request IDs, input hashes, and final usage.
Usage needs `model_id` and a matching `request_id` for every additional model call
to attribute token and cost totals. Missing or unmatched usage remains unknown
in the additional-model fields.
OEH Eval rejects duplicate usage IDs so cumulative snapshots cannot be counted
twice. It also checks observation and action hashes and joins proposals, admission
decisions, receipts, and executed actions by index and trace ID. Missing usage or
cost remains unknown in the report.

A condition whose `model.gpt_provider` starts with `codex`, or that sets
`model.codex_weekly_quota_max_percent` (default 85), is gated on the Codex login in
`$OEH_CODEX_HOME` (`oeh_eval/codex_quota.py`). Before launch the campaign reads the
account's rate limits through `codex app-server` and records a `codex_quota` event. A
failed probe, a weekly window above the frozen percentage, or a backend verdict that
usage is blocked seals the attempt `preflight_failed`. After the run the campaign probes
again, and a failure there is recorded, not a status. The report puts both readings
in each attempt's `codex_quota`. `oeh-eval codex-quota` prints the same probe.

### Effective runtime config (RoboDojo)

Declared settings can agree while the processes run differently, so each RoboDojo
entry point reports what it actually ran with, next to the sidecar:

- `runtime-config-policy.json`: the exact mapping handed to the official OpenWAM
  `Model`. The direct adapter writes the launcher's `model_cfg`; the OEH `Model`
  writes its frozen `openwam` block.
- `runtime-config-env.json`: the eval client's argv and the task's `step_lim`.
  The campaign passes the frozen `task_name`, `env_cfg_type`, `num_envs` 1, `seed`
  and `native_step_limit` in `OEH_EVAL_EXPECTED_RUNTIME`; a difference stops the
  episode before the first policy call.

A difference or a missing report seals the attempt as `preflight_failed`. A pair whose
OpenWAM arguments differ (ignoring `policy_name`, `protocol`, `host`, `port`,
`eval_batch`, `gpu_id`) is `runtime_config_mismatch`, never `matched`. Freeze the OEH
`openwam` block by copying the direct attempt's reported `constructor_args`, not by
writing it by hand. `oeh-eval` must be importable in both the policy and simulator
environments. On the pod, `ops/pod/run_all.sh` (see `ops/pod/README.md`)
installs the packages, the checkpoints from `ops/openwam-model-pins.json` and the
generated adapters, and writes `checkpoints/<name>.observed.json` whose
`checkpoint_sha256`/`normalization_sha256` fill the pilot config.

RoboDojo pairing requires both actual layout ID and identical initial observation fingerprint.
A seed match alone is insufficient. Exact action hashes and numeric difference under
the frozen `parity_atol` are reported separately. Mismatched or incomplete pairs
remain in the report; no result is silently discarded or replaced.

## LIBERO and LIBERO-Plus

Every condition runs OpenWAM's own `benchmarks/<libero|libero-plus>/single_eval.py`,
vendored in XPolicyLab `fa431ec` (the loop files must match
`oeh_eval.libero.PINNED_LOOP_SHA256`). An attempt is
`python -m oeh_eval.libero_launch '<plan>'`: it starts a policy server on a free
local port, waits until it answers a WebSocket ping, runs the official client,
stops the server and exits with the client's status. Both processes write to
`runner.log`; the plan (every argv and environment override) is recorded in
`run_started`.

| `policy.kind` | Policy server (`policy.env`, py3.11) | Official client (`policy.eval_env`, py3.10) |
| --- | --- | --- |
| `openwam_direct` | `python -m oeh_eval.libero_openwam --openwam-root R --server-sha256 H -- <official flags>` runs the unmodified `openwam.deploy.server.main` | `python -m oeh_eval.libero_direct --openwam-root R --benchmark B -- <single_eval args>` |
| `oeh` (fast; hybrid is the same launch with its own frozen config) | `python -m oeh_policy.libero_server --config <policy_config> --host 127.0.0.1 --port P --attempt-id A`, with `OEH_CODEX_HOME` for a hybrid | `python -m oeh_policy.libero_eval --oeh-config <policy_config> -- <single_eval args>` |

The official server flags are the pinned scheduler's (`_server_command`):
`--config <openwam_root>/configs/deploy.yaml --ckpt-dir --ckpt-name --device cuda:0
--denoise-steps 10 --denoise-mode sync --inference-mode sync --inference-horizon 10`.
The OEH server builds its official server through the same `main` and flags and
replaces only the WebSocket loop. The client arguments are
`--config <pinned policy_config.yml> --suite S --task-id T --trial-start <init_state_index>
--num-trials 1 --seed <official seed> --host 127.0.0.1 --port P --result-dir <attempt>/native-results`,
with the managed launcher's process environment (`LIBERO[_PLUS]_PATH`, a per-attempt
`LIBERO[_PLUS]_CONFIG_ROOT`, EGL, one BLAS thread). The client wrapper only swaps the
official `OpenWAMLiberoPolicy`'s transport (its own `_client` seam) and wraps the
env's `step`; it imports neither LIBERO nor torch before `run_eval`, so LIBERO-Plus's
global seeding sees an unchanged RNG sequence.

**Campaign.** `oeh.eval.campaign.v3` with `adapter` `libero` or `libero_plus`
(see [LIBERO](examples/libero-campaign.json),
[LIBERO-Plus](examples/libero-plus-campaign.json)). A `task_panel` case is required
and must match suite, task ID and name, `init_state_index`, seed and `max_steps`
(LIBERO-Plus also category, difficulty level, base task, one trial).
`benchmark_settings.protocol` is copied from the pinned `policy_config.yml` and
checked against it at freeze; `openwam_server` holds the deploy config, device and
server flags. `seeds` is exactly the official seed (42 LIBERO, 10000 LIBERO-Plus);
`init_state_index` selects the episode through the official trial range. The freeze
resolves the task in the pinned task map without importing LIBERO (LIBERO-Plus: its
`task_classification.json` row, id = task ID + 1), hashes the BDDL (LIBERO: also the
init-state file), the loop, server, deploy config and checkpoint (weight-set sha256),
and checks both git commits. Preflight checks every value an OEH condition's frozen
policy config shares with the campaign (paths, checkpoint, server flags, device,
native protocol and task, `embodiment` must be `single_arm_eef`,
`configuration_ref`). A condition declares `model.gpt_model_id` exactly when its
config is hybrid, and it must be the frozen brain's model. For a hybrid config the
OSC-scale interpreter (`osc_controller.python`) must be the condition's own executable
simulator python (the server's `check` re-reads robosuite's `osc_pose.json` through
it), and the Codex home comes from `configuration.codex_home` or the campaign's own
environment (the variable the provider declaration names, `OEH_CODEX_HOME`); it must
name a directory, and only its path is passed to the OEH server. As for RoboTwin, it must
be the `OEH_CODEX_HOME` the campaign's weekly-quota gate probes, and the hybrid's
`model.gpt_provider` must name `codex`, so the gate probes that login. A comparison path
that does not exist in a condition spec is refused at load (the fields are
`policy.policy_dir`, `policy.policy_env`, ...).

**Judge.** The official `run_eval`'s `native-results/results.json`, which must
describe exactly the frozen suite, task, trial, seed, settle and max steps, with one
trial. Success is that trial's `success` (the env's `done`); the file is sealed as
the `native_result` attachment with its sha256. No OEH success predicate exists.

**Evidence.** The client is the only writer of the sidecar and writes it live:
`observation` (fields `images`, `prompt`, `state` exactly as sent; images are the
PNG bytes it sent, under `policy-observations/`), `native_settle` (the official
settle phase: count and action hashes), `action_proposed` and `model_call` (direct),
`native_action_submitted` and `native_step_completed`, and every OEH runtime event
(`policy_identity`, `action_proposed`, `oeh_admission`, `native_action_authorized`,
`oeh_receipt`, `action_executed`, a hybrid's `escalation`, Codex `model_call` and
`usage`, ..., `attempt_closed`), which the OEH server returns on each reply
(`oeh_events`) and on the final `oeh_close`. The campaign's
`permitted_observations` must be exactly `images`, `prompt`, `state`.
`native-submissions.json` and the OEH runtime's own seal and events are extra
attachments.

**Effective runtime config.** `runtime-config-policy.json` (entry `openwam_server`:
`ckpt_dir`, `ckpt_name`, `device`, deploy config path and sha256, the `deploy_cfg`
handed to `build_server_from_config`, the parsed official `server_args`) and
`runtime-config-env.json` (entry `libero_single_eval`: the merged `single_eval.py`
config plus the official `resolved` trial range and max steps). The expected values
arrive in `OEH_EVAL_EXPECTED_POLICY_RUNTIME` and `OEH_EVAL_EXPECTED_RUNTIME`; a server
refuses before loading weights and a client before `run_eval` when they differ
(`preflight_failed`). A pair whose reports differ outside transport keys is
`runtime_config_mismatch`.

Known differences and limits: the direct client uses the official
`WSPolicyClient.predict`, which reconnects and resends on a dropped socket; the OEH
client uses `predict_once`, because an authorized request must never be resent, and
waits up to `decision_seconds + 15 s` (hybrid: `3 × decision_seconds + 15 s`) where
the official client waits its `request_timeout` (300 s).
One trial per attempt: with `init_state_index` k > 0 the env starts from init state
k after one reset of the `env.seed(42)` env, not after the k resets of the official
50-trial sequence. Results are single-episode diagnostics, not LIBERO's 50-trial or
LIBERO-Plus's category statistics.

```bash
oeh-eval run --config /workspace/oeh-campaign/campaign/libero-pilot/campaign.json \
  --output /workspace/oeh-campaign/campaign/libero-pilot/out
oeh-eval report --campaign /workspace/oeh-campaign/campaign/libero-pilot/out
```

## RoboTwin

Every condition runs RoboTwin's pinned `script/eval_policy.py` at `0aeea2d`,
unmodified, entered the way OpenWAM's released `benchmarks/robotwin/single_eval.sh`
enters it: through `eval_policy_wrapper.py` (`bootstrap_robotwin_module`, then
`_install_test_num_override` with `ROBOTWIN_TEST_NUM=1`, then RoboTwin's own
`main`). An attempt is two processes, started by `oeh_eval.robotwin_launch`:

1. OpenWAM's WebSocket policy server in the OpenWAM env (`policy.env`), the same
   in every condition, started as `bash scripts/deploy.sh <ckpt_dir>` starts it:
   `python -m oeh_eval.robotwin_server --openwam-root <OpenWAM> --server-sha256 <frozen>
   -- --config configs/deploy.yaml --ckpt-dir <dir> --ckpt-name <file> --host 127.0.0.1
   --port <free port>` puts the OpenWAM root and `third_party/` on `sys.path` like
   `scripts/deploy.py`, refuses a `openwam/deploy/server.py` other than the frozen
   one and calls its unmodified `main(argv)`; no inference flag is passed, so the
   pinned `deploy.yaml` values (device `cuda:0` among them) stand. Output in
   `policy-server.log`;
2. once the server answers a ping, the RoboTwin client in the RoboTwin env
   (`policy.eval_env`) with `single_eval.sh`'s environment and override order and
   the official `policy_config.yml` carrying that host and port:
   `python -m oeh_eval.robotwin_client` for condition 1 (`policy_name`
   `openwam2robotwin_interface`, OpenWAM's official client) or
   `python -m oeh_policy.robotwin_runner` for OEH conditions (`policy_name`
   `oeh_policy.robotwin_entry` with the condition's frozen
   `configuration.policy_config`). The hybrid condition is the same route with the
   frozen hybrid config; its `configuration.codex_home` (the Codex login directory)
   is handed, as the variable the frozen `codex` provider declares
   (`OEH_CODEX_HOME`), to that client process only, where the OEH runtime and its
   kernel run. The server and every other condition's client run without it.

The launcher's own lines and the client's output are `runner.log`; the server is
stopped when the client exits or the campaign's wall-clock limit stops the
launcher. The commands, port, readiness time and exit codes are in `launcher.json`.

The client wraps function objects in the loaded modules; no pinned file is edited.
It records every `setup_demo` call (expert-check rejections included); at the
policy module's `reset_model` it reports the effective runtime config and refuses
to start on a mismatch; at the policy module's `eval` it records the observation
the policy is given (head and wrist RGB, `endpose`, instruction: the `vision`,
`state` and `instruction` fields, materialized and hash-bound, identical for every
condition; OEH rows also carry the OEH `policy_input` hash they must equal); at
`TASK_ENV.take_action` it records the EE16 vector (`action_proposed` in condition
1, `native_step_completed` in every condition; the OEH trace adds admission,
receipt and `action_executed`); and it writes `eval_policy()`'s return
`(now_seed, TASK_ENV.suc)` with its `test_num` to `native-episode.json`.

Judgment reads that per-episode native success count: `suc` must be 0 or 1, with
`test_num` 1 and one policy episode. `main` still divides it by its local
`test_num = 100`, so `_result.txt` reads `0.01` for a success, a known upstream
quirk: the judge requires exactly `suc / 100` there and attaches the file, and it
requires the runner log's single `current seed:`, verdict (`Success!`/`Fail!`),
`Success rate: <suc>/1` and `Data has been saved to` lines to agree. Results land
in `eval_result/{task}/{policy_name}/{task_config}/{run_id}/{time}/`: `ckpt_setting`
is the execution's run id (the attempt ID plus a nonce, the campaign's `execution`
event), and the OEH runtime keeps its kernel evidence under
`<frozen output>/<run_id>-<hash of the attempt directory>/<mode>/` (attached as
`oeh_runtime_seal` and `oeh_runtime_events`). Preflight refuses an execution whose
run id already names either directory, so a rerun of an interrupted attempt never
reads its leftovers. The pinned loop plays the expert on each seed from
`100000*(seed+1)` and runs the policy on the first one the expert solves
(`expert_check = True`), before any policy acts and alike in every condition. The
judge requires the evaluator-side `setup_demo` trail to be exactly that search: each
rejected seed set up once (its expert failed, or its setup raised), the kept seed
twice (the expert check, then the policy episode), all within the panel seed's
block of 100000 seeds; any other trail is `unjudged`. The kept seed is the native
`actual_layout`, so pairs match on it and on the initial observation hash.

The campaign binds one task-panel case and requires the unmodified pin (empty
tracked diff), the step limit of `task_config/_eval_step_limit.yml` after
OpenWAM's `step_limits.yml` overrides (none at `fa431ec`), the camera types and
sizes of the task config and `_camera_config.yml`, an asset-tree fingerprint
(`ops/fingerprint_assets.py`), exactly one `checkpoint_step_*.safetensors` in the
checkpoint directory, and for OEH conditions a frozen config naming the same
task, seed, sources and weights, the `dual_arm_ee16` embodiment, no host or port
(the launcher assigns them per attempt), an absolute `output` and
`oeh_policy/robotwin_entry.py` among its pinned identity files. A hybrid condition's `model.gpt_model_id` must be the frozen
slow brain's model (fast and direct have none), its `model.gpt_provider` must name
`codex` so the campaign's weekly-quota gate probes the login, and
`configuration.codex_home` must be an existing directory, the same one as the
campaign environment's `OEH_CODEX_HOME` that the gate probes. The hybrid's workspace
bounds are derived from the pinned files when it is frozen (`oeh_policy.robotwin_bounds`,
see `python/oeh-policy/ROBOTWIN.md`).
The client reports what `eval_policy()` received (task, config, seed start,
instruction type, the step limit actually in force, camera, action type,
`test_num`, `eval_batch`, the hashes of the pinned files, of its own evaluator
modules and of the policy module it loaded) in `runtime-config-env.json`, against
the hashes taken when the campaign froze, not the files as they are at launch; the
server reports `build_server_from_config`'s arguments in
`runtime-config-policy.json` (entry `openwam_server`: checkpoint directory and file,
device, `deploy.yaml` path and its frozen hash, every other parsed flag, the loaded
deploy config) and stops before any weight is loaded when they differ from the
campaign. A difference, or a configuration the OEH policy refuses, is
`preflight_failed`; a pair whose server arguments or client reports (other than the
policy route) differ is `runtime_config_mismatch`. The campaign identity hashes the
`oeh_eval` modules an attempt executes (`robotwin.EXECUTION_MODULES`), not reporting. The evaluator's
`native_step_completed` rows must number the native steps and match condition 1's
proposals or OEH's executed actions one for one, else the attempt is
`invalid_evidence`. OpenWAM's client sends the server only `ping`, `reset` and
`obs` (images, prompt, state); no success or evaluator field crosses the wire.

On the pod (`source ops/pod/env.sh`; the RoboTwin env needs OpenWAM's client
dependencies `websockets` and `pyyaml` and the three OEH packages; `R=/workspace/oeh-campaign`,
`P=$R/campaign/robotwin-pilot`, `T=$OEH_ROOT/python/oeh-policy/examples`):

```bash
mkdir -p $P
python3 $OEH_ROOT/python/oeh-eval/ops/fingerprint_assets.py $R/robotwin-asset-fingerprint.json $R/RoboTwin/assets
"$OPENWAM_PY" -m oeh_policy.robotwin_freeze $T/robotwin-fast.template.json $P/fast.frozen.json
"$OPENWAM_PY" -m oeh_policy.robotwin_freeze $T/robotwin-hybrid.template.json $P/hybrid.frozen.json
sha256sum $R/robotwin-asset-fingerprint.json $OEH_ROOT/python/oeh-eval/examples/task-panel.json \
  $P/fast.frozen.json $P/hybrid.frozen.json
cp $OEH_ROOT/python/oeh-eval/examples/robotwin-campaign.json $P/campaign.json   # then fill every FILL_ value
echo $OEH_CODEX_HOME   # env.sh: $R/codex-home, which the quota gate probes; the hybrid's configuration.codex_home
"$OPENWAM_ENV/bin/oeh-eval" run --config $P/campaign.json --output $P/out   # --stop-after 1: one attempt at a time
"$OPENWAM_ENV/bin/oeh-eval" report --campaign $P/out
```

Start from [the example](examples/robotwin-campaign.json) and the two templates
`python/oeh-policy/examples/robotwin-{fast,hybrid}.template.json` (pod paths, the
pilot case; the hybrid's workspace bounds stay `READ_FROM_PINNED` and are derived
by the freeze). Fill every `FILL_` value from the pod's records: the asset
fingerprint's and task panel's sha256, each frozen config's sha256 as its
`configuration_ref`, and the driver, SAPIEN and env identities. The frozen OEH
config's `output` names where the OEH runtime keeps its kernel evidence; give each
campaign output its own. `oeh-eval matrix compile` (below) emits these configs filled, for every RoboTwin
panel case. RoboTwin's `_result.txt` aggregates the episodes of **that invocation**
only; it is not a post hoc summarizer for individually run attempts, and a
one-episode attempt is not a leaderboard score.

`report --official` currently applies only to RoboDojo, whose official
summarizer can consume a view of the campaign's native files. For the other
benchmarks, the OEH Eval report shows native per-attempt judgments and separate
diagnostics; it never manufactures official suite aggregation. A future
physical adapter can provide independent task evidence and site-specific
preflight checks; this package contains no real-robot control.

## Campaign matrix and result tables

The whole campaign (4 benchmarks × frozen panel cases × conditions 1/2/3) is one
YAML spec, [`examples/matrix/oeh-v1.yaml`](examples/matrix/oeh-v1.yaml), schema
`oeh.eval.matrix.v1`. It declares once: campaign id, panel, pod state directory,
defaults (split, wall and decision seconds, compute, evidence per condition kind),
the three conditions (id, role `direct` / `oeh_fast` / `oeh_hybrid`, display name),
the hybrid brain (Codex `gpt-6-sol`, reasoning `high`, 40 calls, 2048 tokens,
180 s per decision), the escalation thresholds, the comparisons (by role), and one
block per benchmark (roots, pins, simulator and policy envs, embodiment profile,
checkpoint, policy templates, benchmark settings). `${oeh}` and `${campaign}` are
roots; `--root name=path` overrides them. Needs the `matrix` extra (PyYAML).

**Compile** expands the spec, per selected panel case, into the exact config the
adapter's `load()` accepts, and freezes the OEH policy configs with oeh-policy's
own freezer. Every identity comes from a pod-recorded file, never from the spec:
checkpoint weight-set and normalizer hashes from `checkpoints/<name>.observed.json`
(cross-checked against `state/oeh-identity.json`, the pinned revision and the spec's
checkpoint dir); GPU model and driver from the compute host's record (below); simulator version and
environment identities from `state/pip-freeze-*.txt`; source heads from
`oeh-identity.json` *and* the live checkouts (both must equal the spec pins); the
RoboDojo asset manifest (written by `ops/pod/fill_pilot.py prepare`); the panel
layout hashes; each RoboDojo task's native step limit from
`task/RoboDojo/tasks/<task>.py`; and the provider declaration, which must freeze the
spec's reasoning effort. Per-case knobs: `case_overrides.<case_id>.native_step_limit`
must agree with the RoboDojo task file, or stands in where the file holds no single
literal (LIBERO's limit is the official per-suite `max_steps` and cannot change);
`first_decision_seconds` (benchmark-wide or per case; absent, the template's 300 s) and a
benchmark's `decision_seconds` go into that case's frozen OEH configs, with their spec
source. Compile refuses a `first_decision_seconds` below `decision_seconds`. For RoboDojo, it
refuses values that let the OEH Model's longest call (`oeh_policy.model`: a hybrid call may
hold 4 decisions, plus the first decision's extra, plus 15 s) exceed the time RoboDojo's
official client gives one call, read from the pinned sources (120 s: its eval_env never passes
the adapters' `request_timeout_s`), less a 10 s margin. Compiling needs
no prior attempt: the RoboDojo OEH configs' `openwam` block holds the template's
defaults with the case's `task_name`/`seed`, the checkpoint dir, and the OpenWAM root and
deploy config the adapter launches every condition with (`RoboDojoConfig.openwam_launch`;
compile checks the loaded config agrees). At run time the OEH Model hands OpenWAM the
launcher's own `model_cfg` with those defaults (`oeh_policy.model.official_arguments`),
as the direct condition gets it, and both report what OpenWAM received, so the 1-2 pair
compares the runtime-config reports. Optionally `openwam_reference` (or
`--openwam-reference robodojo=<dir>`) names a sealed **direct** attempt whose reported
arguments become the defaults instead (transport keys removed). Every benchmark's hybrid
condition carries `model.codex_weekly_quota_max_percent` (the spec's
`brain.quota_stop_percent`), which the campaign's Codex quota gate reads, and every case
config's `launch_environment` carries `OEH_CODEX_HOME`, the Codex login
`oeh-identity.json` records (a spec value may not contradict it, nor the adapter's own
OpenWAM variables). LIBERO and LIBERO-Plus cases become the `oeh.eval.campaign.v3`
config `oeh_eval.libero` loads: the client protocol is copied from the pinned
`benchmarks/<libero|libero-plus>/policy_config.yml`, the task, init state, category and
difficulty from the panel case (and checked against the pinned task map and
classification), and the fast and hybrid OEH configs are frozen from
`oeh-policy/examples/libero{,-plus}-{fast,hybrid}.template.json` with
`oeh_policy.libero_config` (the hybrid freeze locates robosuite's `osc_pose.json`
through the case's simulator interpreter); `configuration_ref` is the frozen config's
own `configuration_sha256`, and the hybrid's `codex_home` is the directory
`oeh-identity.json` records. RoboTwin cases become the `oeh.eval.campaign.v3` config
`oeh_eval.robotwin` loads: task, task config, seed and `instruction_type` from the panel
case; the step limit from the pinned `task_config/_eval_step_limit.yml` after OpenWAM's
`step_limits.yml` overrides (the panel case and a case knob must agree); the camera from
the task config's `camera` block and `_camera_config.yml`; `assets` the asset-tree
fingerprint (`ops/fingerprint_assets.py`, which must cover this checkout's `assets/`);
the checkpoint directory must hold exactly the one weight file the spec names; the fast
and hybrid OEH configs are frozen from `oeh-policy/examples/robotwin-{fast,hybrid}.template.json`
by `oeh_policy.robotwin_freeze` (the hybrid's workspace bounds derived from the pinned
files); `configuration_ref` is the frozen file's sha256, and the hybrid's
`configuration.codex_home` is the directory `oeh-identity.json` records, the same one
the case's `OEH_CODEX_HOME` names. Compile also runs each adapter's shared freeze
(pinned loop files, task identity, git heads, protocol drift; no checkpoint hashing).

**Uniform condition 3.** The slow brain, its limits and its triggers are the same on
every benchmark (plan section 1): compile refuses a frozen hybrid config whose
`decision_seconds` is not `brain.decision_seconds` (180 s), whose brain (provider,
model, calls, tokens) is not the spec's, or whose escalation thresholds are not the
spec's `escalation` block (`control_hz` is per benchmark). The episode's first decision,
which pays the VLA's warm-up, gets `first_decision_seconds` (300 s in every template:
the official clients' request timeouts); later ones `decision_seconds`. RoboTwin's VLA calls cross
OpenWAM's released client, so compile refuses a RoboTwin `decision_seconds` or
`first_decision_seconds` above its `request_timeout` (300 s), as it refuses RoboDojo budgets
beyond the adapters' `request_timeout_s`. **Runtime wall
rule:** every frozen OEH config's `wall_seconds` is the campaign attempt wall
(`defaults.wall_seconds`, 10800 s), which every condition's budgets carry too, and
compile refuses another. The runtime starts after the attempt does, so its equal limit
never ends an episode before the campaign's own, which all three conditions share; it
only bounds a runtime used outside the campaign.
Compile fails closed, listing every problem, when a
`FILL_` placeholder would reach an emitted file, an adapter refuses an emitted config,
or a comparison's `require_equal` path does not resolve in the sealed condition spec
(such a pair could never match). `require_equal` addresses the sealed spec, so a
policy field is `policy.policy_env` / `policy.policy_dir`, not the JSON key. The
output directory must be new: configs are final before any episode runs, so a resume
never needs a config edit. Each case config carries its `launch_environment` (the
spec's variables plus `OEH_CODEX_HOME`), so those variables are part of the campaign
identity; `matrix run` and plain `oeh-eval run` export them, `PYTHONPATH` in place of the
operator's. **Every benchmark's launch carries the plugin host:**
`matrix_emit.campaign_launch_environment` puts `<oeh root>/python/oeh-plugins` first on
`PYTHONPATH`, once, whatever the spec gives (a spec without `PYTHONPATH` gets that entry
alone). `oeh_policy` imports `oeh_plugins` on every `validate_config` and every
`validate_review` (the `decision.transport` registry), and the pod venvs install oeh-policy
without its dependencies; a lock compiled before this rule (B7b) lacks the entry on every
benchmark but RoboDojo, and its review launches stop with `ModuleNotFoundError` on the
plugin trunk: recompile it. `matrix.lock.json` records the spec,
panel and state, every emitted file's sha256, every input file read (including
RoboDojo's `robodojo.sh`, eval client, official deploy/model and every adapter
directory file), the pinned checkout heads with their tracked diffs (`diff_sha256` of
`git diff --binary HEAD`, and the `dirty` paths; `matrix run` refuses a checkout whose
tracked edits differ from the locked ones), each case's condition order, and a hash of the
lock itself.

**Condition order.** The spec's optional `condition_order` is `seeded` (default) or
`listed`. Seeded gives each case and seed a permutation ranked by sha256 of campaign id,
benchmark, case, seed and condition id, so no cache, warm-up or time effect lines up with
one arm and a recompile reproduces it; listed runs the emitted order (direct first). The
lock and each case's `case.json` record the order, and `matrix run` follows the record.
After the first attempt, a case finishes an open comparison before starting an independent
condition (the first such one in its order).

**Compute host.** Several pods mount one volume, so `ops/pod/00_system.sh` records each
pod's GPU in `state/hosts/<hostname>/nvidia-smi.txt` (and `pod.txt`: hostname, RunPod
pod id, boot time). Compile freezes the GPU model and driver from the compiling host's
record, or from `--host-state <dir>` (another pod's record, e.g.
`$STATE/hosts/<its hostname>`) to compile for a pod that will run the cases; a missing
record fails the compile. The record's `nvidia-smi.txt` is a locked source, the lock's
`compute_host` names it (with `pod.txt`'s fields, which change at every boot and are
not locked), and each locked case carries its `compute` (GPU model, driver). The spec
stays host-agnostic: the host is a compile flag, never a spec key. Before each case,
`matrix run` reads the running host's own record (`state/hosts/<hostname>/`) and skips
the case (exit code 2) when its GPU model or driver differs from the case's, or the
record is missing, unless nothing is left to run. Pods with the same GPU model and
driver can share one compiled matrix; a pod with another driver needs its own compile
(another `--out`). Plain `oeh-eval run` does not check the host.

```bash
source /workspace/oeh/python/oeh-eval/ops/pod/env.sh
# Once: a small env for PyYAML and matplotlib. Adding packages to envs/openwam would make it differ from the
# pip freeze its frozen identity hashes. oeh-policy's freezer then runs through envs/openwam's python.
python3 -m venv "$OEH_CAMPAIGN_ROOT/envs/report"
"$OEH_CAMPAIGN_ROOT/envs/report/bin/pip" install -q -e "$OEH_ROOT/python/oeh-eval[matrix,report]"
E=$OEH_CAMPAIGN_ROOT/envs/report/bin/oeh-eval M=$OEH_CAMPAIGN_ROOT/campaign/oeh-v1
"$E" matrix compile "$OEH_ROOT/python/oeh-eval/examples/matrix/oeh-v1.yaml" \
  --state "$STATE" --out "$M" --roles pilot,real          # [--benchmarks robodojo] [--openwam-reference robodojo=<attempt>]
"$E" matrix run --lock "$M/matrix.lock.json"             # in tmux; [--benchmark B] [--case C] [--condition X]
# Several pods on the same volume: give each a runner id and a disjoint share (or --cases-from <file>). Each pod
# must match the compiled GPU model and driver (matrix status prints them); compile on one of the pods, or pass
# --host-state "$STATE/hosts/<hostname>" to compile for another pod's record.
"$E" matrix run --lock "$M/matrix.lock.json" --runner-id pod-a --shard 1/2    # on pod A
"$E" matrix run --lock "$M/matrix.lock.json" --runner-id pod-b --shard 2/2    # on pod B
"$E" matrix status --lock "$M/matrix.lock.json"
"$E" tables --campaigns "$M" --lock "$M/matrix.lock.json" --out "$M/tables"   # [--deploy-commit <sha> --repo "$OEH_ROOT"]
```

Run `tables` on the pod (or wherever the complete sealed records are): validation
re-hashes every attached and observation file, which a metadata-only pull lacks.
For long-term local review, copy the full campaigns named by the final tables,
including `policy-observations/`, with
`bash .agents/skills/runpod-eval/scripts/archive_formal.sh <pod> /absolute/archive/path`.
The script also preserves freeze and incident metadata and writes `verification.json`;
`archive_complete: true` means all table-referenced campaign hashes, episode seals,
observation files and policy runtime file inventories verified locally. The archive
belongs outside Git. Model weights and simulator installations remain identified by
their frozen hashes and source pins, and are not included in this evidence copy.

**Run** re-verifies every lock hash and pinned checkout head before it starts and
again before each case (a changed config, template, state file, kernel, panel,
runner, adapter or moved checkout stops the run), then runs the cases in lock order
through `run_campaign` into `<out>/<benchmark>/<case_id>/`, each with a `case.json`
naming its case, roles and lock. Several runners (pods) may run one compiled matrix
from the same shared filesystem, each on its own selection (`--case`, `--cases-from
<file>`, `--benchmark`, `--shard i/n`: every n-th selected case in lock order from the
i-th). A runner (`--runner-id`, default the host name) runs a case only under its
claim, `<case>/.claim`, created with `O_EXCL` (no `flock`, which a network filesystem
may not honour across hosts) and holding its runner id, host, pid, start time and
lock hash. A case claimed by another runner, or one whose compute identity the running
host's GPU record does not match, is skipped (exit code 2 once the rest ran); a runner releases its claims when the case is done or it stops. A claim left by
a runner that died is never taken over automatically: once the operator has checked
that runner is gone, `--release-stale-claims` moves it to `<case>/claims-released/`
(a claim held by a live process on this host is never released). Each runner writes
`<out>/progress/<runner_id>.json`, and every attempt's `execution` event records the
runner (id, host, pid). Sealed attempts are reused and never re-run.
`--condition` (id or role) runs a subset without changing the campaign identity. The
first SIGINT/SIGTERM lets the running attempt seal and launches no further attempt;
a second aborts it, leaving its directory unsealed. The next run refuses unsealed
attempts until `--rerun-interrupted`, which moves them to `<case>/interrupted/` (kept;
the tables list them) and runs them again. Every execution has its own native run id
(the attempt id plus a nonce, recorded as an `execution` event), which names the
benchmark's result directory and the OEH runtime directory; preflight refuses a run
id that already names native output, so a rerun never reads an interrupted
execution's leftovers. A sealed split shows callers attempt statuses only until every
planned attempt is recorded. Every adapter's campaign identity hashes only the
`oeh_eval` modules an attempt executes (the Codex quota gate among them), so a reporting
fix never blocks a resume. All four emitters are final; `PROVISIONAL` in
`oeh_eval/matrix_emit.py` stays as the extension point for an emitter written ahead of
its loader, which `run` refuses without `--allow-provisional`.
A runner's progress file holds its selection, per-attempt sealed statuses (never outcomes), skipped cases and
the stop reason. **Status** prints the cases × conditions grid from the sealed attempts
and the claims (which runner holds which case), and lists each runner's last progress
state; it never reads outcomes from progress files.

**Tables** (`oeh-eval tables --campaigns <dir> [--campaigns <dir> ...] --out <dir>`)
walks every campaign directory under the given roots and reads each sealed attempt
through `campaign_report` (validation, evidence-aware status, parity pairs). Per
benchmark it writes one row per panel case with, for each condition, the native
outcome (✓/✗, RoboDojo's score) or the explicit status (`preflight_failed`,
`aborted`, `unjudged`, `invalid_evidence`, `missing`), native steps, wall seconds,
and for the hybrid escalations by reason and Codex calls/tokens; success rates with
Wilson 95% intervals on two denominators (judged = `completed`; all planned, where
every non-completed attempt counts as not-success); paired deltas 2−1, 3−2, 3−1 with
discordant pairs and the exact two-sided McNemar (sign) p on both bases; mean
RoboDojo score; a per-domain breakdown; and the parity diagnostics of both pairs, direct
vs fast (1↔2) and fast vs hybrid (2↔3), side by side in every case row: pair status,
whether both entry points reported effective OpenWAM arguments and, for a matched pair,
whether the initial camera images differed, the first proposal (0-based) whose action
hash differs and max |Δaction| (e.g. `matched; initial images differ; actions diverge at
proposal 32; max|Δa| 1.05 > tol`). Under each benchmark's table a determinism note says
how far a matched pair can agree there: RoboDojo's Isaac Sim renders the same state to
different pixels (pairs match on `initial_state_sha256`), RoboTwin's step is not
reproducible (two direct runs part from observation 1), LIBERO and LIBERO-Plus (MuJoCo)
are deterministic (exact parity expected). The hybrid summary adds Codex call time from
the runtime's `model_timing` rows (its `model_call` rows carry no duration): total and
mean per call over fully timed episodes, and the episodes with an untimed call; an
episode without a Codex call counts as neither untimed nor incomplete usage.
`--deploy-commit <sha> --repo <OEH git repo>` checks every file hash each
`campaign.json` froze (shared and per condition) under an OEH checkout's `python/` tree
(`/workspace/oeh` on the pods; mapped by the path after `/python/`) against that
commit's blob, per campaign in `tables.json` and as one line per benchmark in
`tables.md` ("all N recorded OEH source hashes equal deploy commit …" or the differing
paths); without the flags the tables say provenance was not checked. `--lock` adds
planned cases that never ran as `missing`; directories without `case.json` take their
case from the attempts' frozen panel case or `--panel`. Two directories for one case,
or an incomplete sealed-split campaign, are refused.
Outputs: `tables.md` (four benchmark tables and a cross-benchmark summary with a pooled
row), `tables.json`, `<benchmark>.csv` (one row per case; `parity_*` and
`parity_2_3_*` columns) and
`<benchmark>-attempts.csv`, and with the `report` extra (matplotlib) PNG + SVG figures:
success by condition with CI whiskers, a cases × conditions outcome map per
benchmark, a cross-benchmark summary and the hybrid escalation / Codex-call summary.
Without matplotlib the tables are written and the figures are skipped with a message.

## Shared OpenWAM serving

Every attempt used to load its own OpenWAM (24.8 GB checkpoint, 24.3-24.7 GB of an L40S) although the GPU computes
for it only part of the episode. `oeh_eval.shared_openwam` is one service per GPU that loads the engine once:

- the official `--port` is its control port: `ping` answers with the service identity (flavor, what
  `build_server_from_config` received, server.py's sha256, the GPU, the session cap) and its `identity_sha256`;
  `lease {"attempt": id}` binds a fresh official `PolicyServer` (own action buffer, own observation preprocessor) to
  one of the session ports (port+1 .. port+N); `release`, or closing the control connection, frees it;
- a session port speaks the official protocol (`ping`, `reset`, `obs`), so the official clients connect to it
  unchanged; a reconnect lands in the same session with its buffer, and a port without a lease answers `ping` only;
- every `engine.generate` runs on one engine thread, in arrival order, unbatched; `action` replies add `queue_ms`,
  `gpu_ms` and `generated`, and the per-session ledger keeps one line per generate;
- `--warmup-obs` runs one recorded `obs` on the engine thread before the ports open, so no attempt pays compilation;
  `--manifest` is written once the ports are open and removed when the service stops.

The design, and how each benchmark connects to it, is `docs/shared-openwam/eval-design.md`. RoboDojo uses the
`xpolicylab` flavor: the service loads XPolicyLab's official OpenWAM `Model` once (its own constructor, with its
correctness-first overrides) and a session request (`chunk`) carries the payloads the client's own copy of that
adapter encoded; the service runs `_conditions`, `generate_batch` and `_project_binary_dims` and returns the actions
as raw bytes, so the client-side adapter (`oeh_policy.openwam_protocol.remote_xpolicylab_model`) returns exactly what
the in-process adapter returns.

### Running a campaign on shared serving

A condition opts in through its card; no `serving` block (or `{mode: exclusive}`) is the old layout, one OpenWAM per
attempt and `concurrency: 1`:

```yaml
compute:
  concurrency: 4                 # attempts this pod runs at once (runners)
  serving: {mode: shared, sessions_per_gpu: 4, manifest_root: /workspace/oeh-campaign/serving}
```

```bash
# 1. one service per GPU, from any compiled case config of the lock (every case of a benchmark builds the same engine);
#    it writes <manifest_root>/<hostname>/gpu<k>.json once its ports are open and removes it when it stops
oeh-eval serve-openwam --config CASE/campaign-config.json --gpu 0 [--warmup-obs OBS.json] [--print]
# 2. RoboDojo only: the direct condition's adapter for a shared service (the card's direct policy dir points at it)
oeh-eval install-direct-adapter --xpolicylab-root "$XPL" --shared      # -> policy/OEHEvalOpenWAMShared
# 3. run the study or campaign as before
```

Preflight reads the host's manifest, pings the service and compares its identity with the campaign (flavor, session
cap, what the engine was built from, server source, GPU model and driver); a launcher leases a session for the whole
attempt and checks the identity hash once more. Each attempt seals `openwam-session.json` (lease, identity, release
summary) and a `serving` event whose `net_wall_seconds` is its wall time minus the time its calls queued behind other
sessions; an attempt that got no session is aborted as infrastructure. The OEH conditions' policy servers load no
weights: LIBERO's talks the official protocol to the session (`--openwam-address`), RoboDojo's builds the official
adapter around it (`OEH_OPENWAM_SESSION`, set by `oeh_eval.robodojo_launch`).

`oeh-eval openwam-load` measures a serving layout without simulators or a teacher: it replays recorded LIBERO
attempts' chunk requests (their `policy-events.jsonl` sidecars) over the official wire at the recorded pace.

```bash
# one shared engine, at most 6 sessions (control port 18848, sessions on 18849-18854), ledgers per session
oeh-eval openwam-load serve --openwam-root "$OW" --max-sessions 6 --ledger /workspace/load/ledger \
    --manifest /workspace/load/serving/gpu0.json --gpu 0 -- \
    --config "$DEPLOY" --ckpt-dir "$CKPT" --ckpt-name "$NAME" --device cuda:0 --host 127.0.0.1 --port 18848 \
    --denoise-steps 10 --denoise-mode sync --inference-mode sync --inference-horizon 10
# 4 streams at the recorded pace (--gap-scale 0: back to back, the most the layout can serve)
oeh-eval openwam-load replay --sidecar A/policy-events.jsonl --sidecar B/policy-events.jsonl \
    --url ws://127.0.0.1:18848 --streams 4 --stagger-seconds 30 --ledger /workspace/load/ledger \
    --out /workspace/load/l40s-shared-4
```

On a shared service each stream leases a session `load-<i>`; a single-tenant official server (one `--url` each, two
on one card, say) is used as it is, and the summary then reports client latency per server.

`capacity` asks how many attempts a layout carries at the speed of one L40S serving one attempt. Run the 1-stream
reference on an L40S, then, on a pod with 2 A100 80GB and two official servers per card (ports 18848-18851):

```bash
oeh-eval openwam-load replay --sidecar A/policy-events.jsonl --url ws://127.0.0.1:18848 --streams 1 \
    --out /workspace/load/l40s-1
oeh-eval openwam-load capacity --baseline /workspace/load/l40s-1/summary.json --sidecar A/policy-events.jsonl \
    --sidecar B/policy-events.jsonl --url ws://127.0.0.1:18848 --url ws://127.0.0.1:18849 --url ws://127.0.0.1:18850 \
    --url ws://127.0.0.1:18851 --stagger-seconds 60 --out /workspace/load/a100x2-4srv
```

It adds one stream per server at a time (4, 8, 12, ...) and stops at the first count whose median or p95 call latency
is more than 5% above the reference; `capacity.json` names the last count that passed. The answer depends on the
pace replayed: review sidecars give the review conditions' capacity, direct sidecars the direct condition's.

Measured 2026-10-08 (LIBERO-Plus dev-round sidecars, 20 calls per stream; tables and commands in PR #32): one A100
server is slower per call than one L40S after an idle gap (review pace 272 vs 223 ms median), so by the 5% latency rule
2×A100 with four servers carries no stream at all. Per-stream throughput is the more useful reading: at the review pace
64 streams over the four servers keep 99.3% of the L40S rate on average (worst stream 98.4%), at the direct pace
8 streams keep 95.9%.

## Local verification

```bash
EVAL_PYTHON=<venv>/bin/python scripts/test-eval.sh    # the gate: this package and oeh-policy, real kernel, skips capped
```

The campaign tests use a fake runner to exercise launch, native result parsing,
pairing, preflight failures, resume, four-condition configuration, sealed completion,
failure isolation, attempt-level invalid evidence classification, and evidence
tamper detection. A separate
boundary test installs the generated direct adapter, executes XPolicyLab's
unmodified OpenWAM `eval_one_episode` loop from the pinned source fixture, and
checks the observation received by `model_client.update_obs` and the action sent
to `TASK_ENV.take_action`. It also verifies that an evaluator-only field stops
before `update_obs`. The corresponding OEH adapter test checks the same actual
model-client boundary and confirms the external policy model is left untouched.
The fixture's hash is checked and was compared with the
upstream commit named above. These tests do not start XPolicyLab's WebSocket
server, the external OEH service, or a RoboDojo simulator episode; those boundaries
need live-host tests, including a server-side check at the internal model input.
Set `OEH_EVAL_XPOLICYLAB_ROOT` to an upstream checkout when running the tests to
also verify that its deployment file is byte-identical to the pinned fixture.

`test_libero.py` runs real LIBERO and LIBERO-Plus attempts: the launcher, a policy
server and the unmodified pinned `single_eval.py`, `OpenWAMLiberoPolicy`, transport
and EEF10 -> OSC7 conversion (`tests/fixtures/openwam_fa431ec`), against a stub
`libero` package and a fake OpenWAM server with deterministic actions
(`tests/fixtures/libero_fakes`). It checks sealing, the `results.json` judge, the
live sidecar, both runtime-config reports, refusal on a frozen-value mismatch, and
that direct and OEH fast produce identical action traces. A hybrid campaign test uses
a scripted `codex exec --json` stand-in and a simulator interpreter carrying a
robosuite 1.4.0 controller config: condition 3 escalates once, runs a slow primitive,
returns to the VLA, and seals `completed` with the escalation, Codex call and usage in
its sidecar and no evaluator-only data in the Codex prompt. The OEH conditions need a
kernel built from this tree (`cargo build -p oeh-cli`; the single-arm isolation lane
is in `oeh-brain`) in `OEH_TEST_KERNEL`; `OEH_TEST_SIM_PREFIX` runs the clients in
another environment (e.g. a py3.10 venv with the LIBERO envs' numpy 1.22.4). No test starts
MuJoCo, SAPIEN, RoboTwin, a model or an XPolicyLab server, and no fixture result is
a benchmark performance result.

`test_robotwin.py` runs RoboTwin attempts for real through the launcher, the
vendored pinned `eval_policy.py`, OpenWAM wrapper and official client
(`tests/fixtures/robotwin`, byte-checked against its manifest and, with
`OEH_TEST_ROBOTWIN_ROOT` / `OEH_TEST_OPENWAM_ROOT` / `OEH_TEST_ROBOTWIN_ASSETS`,
against checkouts) and a real WebSocket; only the task environment, the OpenWAM
server's model and the conda envs are fakes. Direct and OEH fast seal `completed`
and pair as `matched` with identical actions and wire traffic, and a hybrid
campaign with a scripted `codex exec --json` stand-in escalates, runs a slow
primitive one row per official callback, returns to the fast path and seals
`completed` with its escalation, Codex call and usage in the sidecar and no
evaluator-only data in the Codex prompt. OEH runs need `oeh_policy` and a kernel
(`OEH_TEST_KERNEL`); `OEH_TEST_ROBOTWIN_PYTHON` runs the client under another
interpreter, such as the RoboTwin env's Python 3.10.


## Local experiment console

`PYTHONPATH=python/oeh-eval python -m oeh_eval.experiment_console --config experiments/console/config.json` serves a loopback GPU/task dashboard, exports a standalone HTML page per experiment, and prepares reviewed native-step-balanced queues. It reads telemetry over SSH and streams existing local videos; it does not launch or interrupt remote jobs. See [setup, registration, planning and original UI screenshots](../../experiments/console/README.md).
