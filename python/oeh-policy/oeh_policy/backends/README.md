# oeh_policy.backends plugins

Plugins of L2 (base policy) that live in this package, under the Service Definition `oeh_policy.backends` (service key
`policy.backend`). One `## <id>` section per plugin id (docs/plugin-protocol.md R10.3). The class rows (`backend.wallx` and
any other backend class, module `backends.classes`) are described in `python/oeh-plugins/README.md` (A5) and
docs/plugin-protocol.md R1.8; this file has `backend.openwam` so far.

### The capability `per_step_head_frame` and the launch switch `OEH_ACK_HEAD_FRAME` (module C2)

The RoboDojo policy gateway (`oeh_policy.deploy.NativeGateway`) puts each native step's post-step head image into the
acknowledgement it sends the policy server, which hands it to the backend's `record_frame` (`oeh_policy.model`), when one
rule says so. The rule is the Service Definition's, `oeh_policy.backends.per_step_head_frame(cfg, environ)`; the gateway
only asks it (`deploy.backend_head_frame`) and no other `oeh_policy` module reads the variable. In this order
(coordinator ruling 2026-11-12):

| # | Condition | Head image every step |
|---|---|---|
| 1 | `OEH_ACK_HEAD_FRAME` is `"1"` in the environment | yes, whatever the row declares |
| 2 | otherwise, the selected row declares capabilities (a module row's `capabilities(cfg)`; a class row's manifest `capabilities`) | its `per_step_head_frame` (`backend.openwam`: no) |
| 3 | otherwise (no frozen configuration named; a class row declaring none, `backend.wallx` today) | no |

Only `"1"` is the switch, as the gateway always parsed it: `"0"`, `"true"`, an empty value and the rest fall through to
2, so the variable never turns a declared capability off. Every combination of the variable's value and the row's
declaration therefore acknowledges as before the rule moved (`tests/test_head_frame_capability.py` compares each with a
copy of the previous expression). Under the switch the rule reads no configuration, as before. The capability is the
source of truth wherever the launch does not set the switch: a backend that declares `per_step_head_frame: true` needs no
launch variable. The writer of the switch is RoboDojo's compile part, `oeh_eval.robodojo_emit._backend_launch_environment`
(in the compiler, `matrix_emit`, until B8), which sets it for every `benchmarks.robodojo.backend` block (WallX levels).

### Serving events by role (module C3)

When a backend's serving transport fails, the policy runtime writes rows into the attempt's event sidecar, and the
evaluator's campaign counts them (`oeh_eval.campaign._import_sidecar`) and decides the attempt's verdict from them. The
campaign counts them by role, never by a backend's event name (docs/plugin-protocol.md R2.2):

| Role (`EVENT_ROLES`, the Service Definition's) | `backend.openwam`'s kind (`EVENTS`) | What the campaign records | What it decides |
|---|---|---|---|
| `transport_retry` | `shared_openwam_retry` | `evidence_summary.shared_openwam_retries` (count, present in every summary) and `infrastructure_affected` (count >= 3) | nothing: a recovered attempt keeps its outcome |
| `transport_failure` | `shared_openwam_failure` | `evidence_summary.shared_openwam_failures` (the payloads; key absent without one) | without a valid native result: `aborted`, `infrastructure`, "shared OpenWAM inference transport failed" |

- The row declares the kinds (`oeh_policy.backends.openwam.EVENTS`, `{role: kind}`). The runtime emits them on the row's
  behalf (`Runtime._shared_retry_start`, `Runtime._shared_failed`); `runtime.py` is frozen until lane G, so the kinds keep
  their names. Its other shared kinds (`shared_openwam_recovered`, `shared_openwam_recovery_failed`,
  `shared_openwam_abort_error`) have no role: the campaign records them as they come and counts none.
- `oeh_eval` imports nothing of `oeh_policy`, so the evaluator keeps one copy of the table, `oeh_eval.serving.EVENTS`
  (`serving.py` is this row's `serving` part, C1), with `EVENT_ROLE` (its inverse) and the names the campaign writes for
  the roles and for the session record (`EVIDENCE`, `SESSION_ATTACHMENT = "openwam_session"`). A single source was not
  possible: `oeh_eval` is L1 (`bench.adapter`) and the table's definition is L2 (R1.4, the module graph's layer rule);
  importing the row would be a Consumer importing a Provider (R1.2); and a campaign's identity (`files_sha256`) covers only
  its adapter's `oeh_eval` `EXECUTION_MODULES` (`serving` among them), so a table read from `oeh_policy` would decide sealed
  verdicts from code outside the campaign's identity.
- `tests/test_backend_events.py` holds the two tables equal, checks that `runtime.py` emits the declared kinds (and lists
  the passed-through ones, so a new shared kind is noticed), and that no other module of either package spells them.
  `oeh-eval`'s `tests/test_serving_events.py` copies trunk's counting lines as an oracle (54 sequences) and runs the real
  campaign loop with literal names: a renamed kind, evidence key or attachment turns one of them red.
- The recorded names are bytes of every sealed attempt (and of the tables and CSVs built from seals), so they keep
  OpenWAM's spelling; a backend-neutral name could only come as a new key (R2.3). Another backend that declares `EVENTS`
  is counted under the same keys.

## backend.openwam

### Purpose

The default policy backend: XPolicyLab's official OpenWAM adapter (`XPolicyLab.policy.OpenWAM.model`), built by the row's
Provider module `oeh_policy.backends.openwam` (function form, R1.8), plus OpenWAM's serving. The row owns these parts
(module C1; W1 inventory L2, extraction step 3). Their files stay in their packages:

| Role (`PARTS`) | Module | What it is |
|---|---|---|
| `protocol` | `oeh_policy.openwam_protocol` | the session protocol and its clients: `SessionLease`, `remote_xpolicylab_model` (RoboDojo), `ProtocolPolicyClient` (LIBERO family, RoboTwin), the lease environment names |
| `serving` | `oeh_eval.serving` | how an attempt reaches OpenWAM (`compute.serving`: `exclusive`, `shared`; `external` belongs to class rows), manifests, the evaluator's lease, `serve-openwam` |
| `shared_service` | `oeh_eval.shared_openwam` | the shared multi-session OpenWAM service (`python -m oeh_eval.shared_openwam`) |

### Configuration

- Selected when the configuration has no `backend` block, or `backend.plugin: openwam`, or the plugin row `backend.openwam`
  (it lowers to `backend: {plugin: openwam}`). No `config`; the frozen `openwam` block is checked where it is used.
- Declared in the module, not in the manifest (the manifest row is unchanged: `backends.openwam`, `provide: [policy.backend]`):
  - `REPORT_ENTRY = "openwam_model"`: the entry of the `runtime-config-policy.json` the policy server writes through this row.
    `oeh_policy.model` reads `REPORT_ENTRY` from every row (`getattr(row module, "REPORT_ENTRY", "openwam_model")`, class
    rows included: `backends.classes.REPORT_ENTRY = "model_backend_plugin"`). The direct condition's official Model runs no
    row and reports under the same entry (`oeh_eval.runtime_config.report_policy`'s default).
  - `SERVING = {"exclusive": "openwam_server", "shared": "openwam_shared_session"}`: the entry each serving mode's
    runtime-config report carries, which `oeh_eval.runtime_config.load` expects.
  - `PARTS`: the table above.
  - `EVENTS = {"transport_retry": "shared_openwam_retry", "transport_failure": "shared_openwam_failure"}`: its event-sidecar
    kinds by role (module C3, "Serving events by role" above); the evaluator's copy is `oeh_eval.serving.EVENTS`.
- `oeh_eval` imports nothing of `oeh_policy` at module level (its only dependency is `oeh-plugins`; simulator clients and the
  direct condition import `runtime_config`), so `runtime_config` spells the three entry names as well
  (`OPENWAM_MODEL_ENTRY`, `OPENWAM_SERVER_ENTRY`, `OPENWAM_SHARED_ENTRY`). `tests/test_openwam_backend_parts.py` holds the
  two spellings equal and pins the report bytes.

### Extension points

- provide: `policy.backend`. inject: none. events: none (the `backend/after_action` emit is the host's). capabilities:
  `capabilities(cfg)` returns `chunk_steps = max_chunk_steps` and three `false`s.
- A Consumer reaches the row through `oeh_policy.backends` (`select`, `capabilities`) or `plugins.service(cfg,
  "policy.backend")`. The modules that still import a part directly are listed in `ALLOWED_IMPORTERS` of
  `tests/test_openwam_backend_parts.py`, each with its reason and the lane that removes it; a new direct import fails that
  test.

### Model Experience

#### What the model sees

None. The row declares names and owns files; no prompt, tool schema, packet field or action changes. The report entries are
evaluation evidence, never model input. The literal "OpenWAM" in prompt text (`teacher.py`, `review.py`,
`takeover_program.py`) is unchanged and stays outside phase one (it moves with L5 `decision.prompt`). G2 (R08 replay) proves
the model-visible bytes identical.

The head-frame rule (C2, above) decides what the gateway sends the policy server, never what the model sees: a head image
in an acknowledgement goes to the backend's `record_frame` and the `backend/after_action` event, and `oeh_policy.model`
removes it before the runtime's `after_action`. For this row the rule gives "no" without the switch, as before.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- The parts keep their files and their direct importers: `oeh_policy.runtime` (`SharedTransportError`, imported inside
  two runtime.py functions, frozen until lane G), `oeh_policy.libero_server` and `oeh_eval.robodojo_launch` (lane B,
  bench.libero and bench.robodojo), the evaluator host (`campaign`, `matrix`, `cli`, `study`) and every benchmark's adapter
  and launcher for `serving`. Taking them off needs `serving.py` split into an evaluator-side definition (modes, the session
  record, `summary`) and this row's lease and service code.
- `serving.MODES` still carries `external` (a resident model server for a class row, e.g. WallX): it is not an OpenWAM
  part, but it lives in the same module.
- `policy-fatal.json` always says `entry: openwam_model`, also for a class row: `oeh_policy.runtime` writes it without naming
  its row (runtime.py frozen). Nothing reads the field; the evaluator reads `provider_error`.
- **Serving events (C3):** the campaign counts by role, but the evaluator's table is a copy (`oeh_eval.serving.EVENTS`),
  held equal by a test rather than read from the row, for the layer and identity reasons above; a second backend that
  declares `EVENTS` needs its kinds in that copy too. The recorded names (`shared_openwam_retries`,
  `shared_openwam_failures`, `openwam_session`) and the campaign's three status reasons that say "OpenWAM" ("shared
  OpenWAM inference transport failed", "no shared OpenWAM session: ...", "the launcher recorded no shared OpenWAM
  session") are unchanged sealed bytes; the reasons stay in `campaign.py` until `serving.py` is split (the first item).
  The runtime's `cause: shared_openwam_recovery` hold rows (`runtime.py`, frozen) are not sidecar kinds and are untouched.
- **Head-frame precedence (C2):** the launch switch `OEH_ACK_HEAD_FRAME=1` comes first and overrides a row declaring
  `per_step_head_frame: false`; without it the capability decides (the rule and its table above). Switch first was chosen
  so that no combination of the variable and a declaration changes its acknowledgement; the price is that a launch can
  send head images to a backend that declares it does not take them (the policy server drops them when the backend
  object has no `record_frame`, as the OpenWAM adapter has none). There is no "off" value: the variable cannot turn a
  declared capability off.
- **`backend.wallx` declares no capabilities yet, so WallX still needs the switch.** Its `chunk_steps` follows
  `backend.replan` and has no fixed value, and a class row's manifest capabilities are the full locked key set with fixed
  values (A5, R1.8). Writing `class_row('wallx', capabilities=...)` at the end of `registry.BUILTIN` would fix
  `chunk_steps` to one `replan`, stop `validate_config` from refusing a configuration whose package is missing (the row
  would be known without importing the package, so the refusal would move to the policy server's construction), and make
  a machine with the `oeh-backend-wallx` entry point installed hold two `backend.wallx` rows (refused by R3.2). Either of
  two ways lets WallX declare: a class-level `capabilities(cfg)` that `backends.classes` reads (the protocol's v1 MAY,
  which no code reads yet), or a declaration in the WallX package itself. Both change the WallX package's sources, which
  every WallX frozen configuration lists in `identity_files` (a declared identity migration, R7.6), and the WallX lines
  edit that package, so it waits for a time the coordinator picks.
- **Retiring the switch:** once WallX declares `per_step_head_frame: true`, its launches no longer need
  `OEH_ACK_HEAD_FRAME`: `oeh_eval.robodojo_emit._backend_launch_environment` (lane B) can stop writing it, which changes
  the launch environment and so the case configs of newly compiled WallX campaigns (retained campaigns keep theirs, and
  the switch keeps working for them). When no launch writes it, `HEAD_FRAME_ENV` and step 1 of the rule can go.
- The row has no registrations of its own to undo: G7 (`test_the_host_serves_backend_openwam_with_its_parts_and_disposes_to_nothing`)
  activates the default and the plugin-row compositions and shows `Activation.dispose()` leaves nothing.
