# oeh_eval plugins

Plugins whose Provider module lives directly in this package. There is one `## <id>` section per plugin id
(docs/plugin-protocol.md R10.3). The host is `oeh_eval.plugins.HOST`, and every registered benchmark is a row of kind
`bench` there. Since B8 every registered benchmark has a Provider module of its own (`oeh_eval.plugins.PROVIDERS`), seven
in all: `bench.robotwin`'s, the LIBERO family's, which serves the three rows `bench.libero`, `bench.libero_plus` and
`bench.libero_pro`, `bench.robocasa365`'s, `bench.robocasa_gr1`'s, `bench.vlabench`'s, `bench.ebench`'s and
`bench.robodojo`'s. The shared `oeh_eval.plugins.bench` module would serve a benchmark registered before its Provider
module; none is today. The shared layer `bench_common/` has its own README.

## bench.robotwin

### Purpose

This is RoboTwin 2.0's `bench.adapter` Provider. Through it, the campaign and the matrix compiler reach RoboTwin
without importing any RoboTwin module.

- **Service Definition:** `oeh_eval.plugins`. It holds the service key `bench.adapter`, the locked `CAPABILITY_KEYS`,
  and `COMPILE_SURFACE` (the four members a Provider adds for the compiler, all or none).
- **Provider:** `oeh_eval.robotwin_provider`, in the function form of R1.8 (b). Its compile part,
  `oeh_eval.robotwin_emit`, is imported only when a compile asks for it. That part was moved unchanged out of
  `oeh_eval.matrix_emit`: `emit_robotwin`, `robotwin_spec_check`, the policy freezer (`freeze_robotwin`, formerly
  `_freeze_robotwin`), `_robotwin_step_limit`, `_robotwin_camera`, `_robotwin_assets`, `_robotwin_policy` and
  `_robotwin_kept_seed`.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Row:** id `bench.robotwin`, kind `bench`, module `robotwin_provider`. The row is derived on every call from the
  registry entry `oeh_eval.benchmarks.REGISTRY["robotwin"]`, which has status `wired`. It has no `config_schema` and
  no `validate`, and it is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` is true when the frozen campaign config's `adapter` (or a schema v2 `benchmark`) names
  `robotwin`. `registry.load_config` refuses a config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: robotwin`):**
  - Required keys are `robotwin_provider.REQUIRED`, the 17 keys `matrix_emit.REQUIRED["robotwin"]` held before.
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`) plus `kept_seeds`.
  - Both are checked by `matrix.load_spec` before any case compiles.
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened. The host declares `bench/launch_env` and `bench/judge`, but no listener exists yet.
- **capabilities:** `success_semantics` `official`, `scored` false, `review` true, `campaign_schema`
  `oeh.eval.campaign.v3`, `embodiment` `dual_arm_ee16`. These are declared facts of the registry entry, read through
  `plugins.capabilities`.
- **Members:**
  - `enabled`, `adapter_of` and `capabilities_of`, as every row has.
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)`,
    `spec_check(spec, block, declared, name)` and `block_keys(common)`.
- **Refusals:**
  - A Provider that declares only part of the surface is refused (`plugins.compiler`).
  - So is a benchmark that is both in the compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds RoboTwin's emitter, freezer, spec check and block keys, and
how the campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the review
block, the chunk length, the task, the teacher inputs and the teacher files they name. Those bytes are what the
compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_robotwin_review_spec.py::ReviewCompileTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity:** RoboTwin's `EXECUTION_MODULES` no longer lists `libero_openwam` and `libero_official`, as
  the `bench_common` README asked each Provider PR to do. Since B1, the server entry runs `bench_common`'s copy.
  - A fresh RoboTwin campaign freeze therefore hashes two files fewer, and `robotwin.py`'s own digest changed.
  - A campaign frozen on an earlier tree sees a different `files_sha256`, as it would after any edit to a listed
    module.
  - Policy `identity_files` and `configuration_sha256` do not change, because no `oeh_policy` file was edited.
- **Coupling to the compiler:** `robotwin_emit` imported private helpers of `matrix_emit`. Since B3, whose LIBERO
  emitter needs the same ones, they are public and listed in `matrix_emit.EMIT_KIT` (`condition_comparisons`,
  `compute_identity`, `campaign_launch_environment`, `hybrid_model_entry`, `review_model_entry`,
  `openwam_chunk_rows`, `pinned_yaml`, …), and a test holds every Provider's compile part to the kit. The kit still
  lives in the compiler (the Consumer), next to `EmitContext` and `freeze_policy`'s dispatch; moving it to a module
  the Service Definition owns is later work.
- **Policy side not moved:** RoboTwin's policy-side modules (`oeh_policy.robotwin*`, `oeh_policy/teacher/robotwin/`)
  are not part of this row. Moving or editing them changes `identity_files` for every new freeze, so they are left
  as they are.
- **Other benchmarks:** RoboDojo still compiles from `matrix_emit`'s tables (the LIBERO family left them with B3,
  RoboCasa365 with B4, RoboCasa GR1 with B5, which also removed `matrix.load_spec`'s branch on `robocasa_gr1`, R2.2,
  VLABench with B6 and EBench with B7, whose emitters left the compiler's own code). B8 gives it its own Provider
  module.
- **Shared registry data (R1.3):** until B3 this row's module imported `adapter_of`, `capabilities_of` and `named`
  from `oeh_eval.plugins.bench`, the module of other rows (A4's import finding). They now come from the definition,
  `oeh_eval.plugins`, as every row's module takes them.
- **Spec switch vs row switch:** the row's switch reads a campaign config. A spec block's own `enabled: false` is
  the compiler's switch (the block is skipped) and does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node
  is run as proof (G2).

## bench.libero

### Purpose

This is the `bench.adapter` Provider of the LIBERO family: LIBERO, LIBERO-Plus and LIBERO-Pro. The three benchmarks
run one adapter (`oeh_eval.libero:LiberoConfig`), one launcher and the same two entries: the official client loop
(`oeh_eval.libero_official`, OpenWAM's `benchmarks/<libero|libero-plus>/single_eval.py`) and the official OpenWAM
server (`oeh_eval.libero_openwam`). Through this Provider the campaign and the matrix compiler reach them without
importing any LIBERO module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`).
  Since B3 it also holds what every row's module serves from the registry's data: `named`, `adapter_of` and
  `capabilities_of` (R1.3), and `switch(name)`, the name of a row's switch on its module.
- **Provider:** `oeh_eval.libero_provider`, in the function form of R1.8 (b). One module serves the three rows. Its
  compile part, `oeh_eval.libero_emit`, is imported only when a compile asks for it. That part was moved unchanged out
  of `oeh_eval.matrix_emit`: `emit_libero`, `_libero_protocol`, `_libero_task`, `_libero_pro_task`, `_libero_policy`,
  `_libero_review`, `libero_review_task`, `libero_request_timeout`, `LIBERO_TEACHER_INPUTS` and the policy freezer
  (`freeze_libero`, formerly `_freeze_libero`). With it moved the two entries' emit-time constants, which the compiler
  no longer imports: `libero_official.FOLDERS` (the official loop's folder per benchmark) and
  `libero_openwam.OFFICIAL_SERVER_FLAGS` (the official server's flags), together with the adapter's
  `PROTOCOL_KEYS`, LIBERO-Plus's file rules and LIBERO-Pro's manifest checks.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Rows:** ids `bench.libero`, `bench.libero_plus`, `bench.libero_pro`, kind `bench`, module `libero_provider`. Each
  is derived on every call from its registry entry (`oeh_eval.benchmarks.REGISTRY`, status `wired`). They have no
  `config_schema` and no `validate`, and are not composed through a `plugins` key: a campaign config carries no row
  block.
- **Switches:** one per row, since one module serves three: `enabled_libero(cfg)`, `enabled_libero_plus(cfg)` and
  `enabled_libero_pro(cfg)`, each true when the frozen campaign config's `adapter` names that benchmark. A config
  therefore activates exactly one row and `bench.adapter` has one Provider (R3.2). `registry.load_config` refuses a
  config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: libero`, `libero_plus` or `libero_pro`):**
  - Required keys are `libero_provider.REQUIRED`, the 17 keys `matrix_emit.REQUIRED["libero"]` held before (the same
    for the three).
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`), no more.
  - `spec_check` adds nothing beyond the keys, as before the move; the pinned files, the panel case and the review
    bound are checked per case, in `emit`.
- **Lowering:** the rows lower to no flat key. The campaign and policy configs they emit are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the rows have no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:** `success_semantics` `official`, `scored` false, `review` true, `campaign_schema`
  `oeh.eval.campaign.v3`, `embodiment` `single_arm_eef`, for each of the three. Declared facts of the registry
  entries, read through `plugins.capabilities`.
- **Members:**
  - `enabled_libero`, `enabled_libero_plus`, `enabled_libero_pro`, and `adapter_of` and `capabilities_of` (the
    definition's, as every row has).
  - The compile surface: `emit(ctx, case)` (`ctx.benchmark` says which of the three), `freeze(template, output,
    python)` (the `libero` policy schema, which all three freeze with), `spec_check(spec, block, declared, name)` and
    `block_keys(common)`.
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark or policy
  schema both in the compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the rows change only where the compiler finds the LIBERO family's emitter, freezer, spec check and block
keys, and how the campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the
review block, the task and its source, the control rate, the chunk (`OFFICIAL_SERVER_FLAGS["inference_horizon"]`, 10
rows), the official client config (`benchmarks/<FOLDERS[benchmark]>/policy_config.yml`), the teacher inputs and the
teacher files they name. Those bytes are what the compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_libero_review_spec.py::LiberoCompileTest::test_g6_*`, with `test_libero_plus_review.py` and
  `test_libero_pro.py`'s G6 tests, pin them through the rows.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Identity:** no campaign identity changes. None of the edited files is in any adapter's `EXECUTION_MODULES` or any
  client's `EVALUATOR_MODULES` (the compiler and the rows' modules are compile-time code), and `libero_official.py`
  and `libero_openwam.py` are untouched: their constants are imported where they are. No `oeh_policy` file changes,
  so the LIBERO family's `configuration_sha256` and `identity_files` do not move either.
- **The emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names. The kit was promoted from
  private names in this PR (B2's deferred item) and still lives in the compiler; see `## bench.robotwin`.
- **Name tables reached through the kit:** `review_model_entry` names the teacher transport through
  `matrix_emit.TEACHER_PROVIDERS`, a table keyed by transport name outside the `decision.transport` registry (E5's
  finding), and `matrix.load_spec` checks `REVIEW_CREDENTIAL_KEYS` the same way. Both serve every benchmark, not the
  LIBERO family alone, and are left for the `decision.transport` lane: the clean form is a transport capability (a
  display name, the credential key), which would also need the Rust table's struct field.
- **Policy side not moved:** the policy half (`oeh_policy.libero_*`, `osc_controller`, `teacher/libero*/`) is not
  part of these rows. Moving or editing a top-level `oeh_policy/*.py` changes the LIBERO family's
  `configuration_sha256` (`libero_config.freeze` digests them), so it is left as it is.
- **The entries' modules:** no other benchmark's `EXECUTION_MODULES` lists `libero_openwam` any more, and only RoboCasa
  GR1's lists `libero_official` (`## bench.robocasa_gr1`: its review runner imports `split_argv` through it). Each
  Provider PR narrowed its own list: B2 for RoboTwin, B4 for RoboCasa365 (`## bench.robocasa365`), B5 for RoboCasa GR1,
  B6 for VLABench (`## bench.vlabench`) and B7 for EBench (`## bench.ebench`); this PR left them, so no identity moved.
- **Reporting text:** `oeh_eval.tables.DETERMINISM` keys a sentence per benchmark name, including the three LIBERO
  ids. It is report wording, not the compile or the campaign path, and is left.
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped)
  and does not touch the rows.
- **No online validation:** no model-visible byte changes, so these rows need no episode. The R08 replay on the node
  is run as proof (G2).

## bench.libero_plus

### Purpose

LIBERO-Plus's row. Its Provider is the LIBERO family's module, `oeh_eval.libero_provider`; everything in
`## bench.libero` holds for it. What differs is compiled by the same emitter on `ctx.benchmark == "libero_plus"`: the
official loop's folder is `benchmarks/libero-plus` (`FOLDERS`), a perturbed task name opens its base task's BDDL and
init states (`libero.plus_bddl_name`, `plus_init_states_file`), and the case's category, difficulty and base task are
frozen into the campaign settings.

### Configuration

Row `bench.libero_plus`, module `libero_provider`, switch `enabled_libero_plus`, the registry entry
`REGISTRY["libero_plus"]`. The spec block's keys are `## bench.libero`'s.

### Extension points

As `## bench.libero`: provide `bench.adapter`, no inject, no event listened, the same members and compile surface,
capabilities from the `libero_plus` registry entry.

### Model Experience

#### What the model sees

None, as for `## bench.libero`: the frozen review block (the base task's note, none for a Language Instructions case),
the 10-row chunk and the `libero_plus` teacher files are the bytes the compiler produced before the move
(`tests/test_libero_plus_review.py`'s G6 test, `g1_bench.py`).

#### Token effect

Zero.

#### Cache effect

None.

### Known Limitations and Deferred Work

See `## bench.libero`.

## bench.libero_pro

### Purpose

LIBERO-Pro's row. Its Provider is the LIBERO family's module, `oeh_eval.libero_provider`; everything in
`## bench.libero` holds for it. What differs is compiled by the same emitter on `ctx.benchmark == "libero_pro"`:
OpenWAM ships no folder for it, so its loop is `benchmarks/libero` (`FOLDERS`), and the perturbed suite's task files
are checked against the pod's `state/libero-pro-manifest.json` (`libero.check_pro_task`, `pro_task_files`).

### Configuration

Row `bench.libero_pro`, module `libero_provider`, switch `enabled_libero_pro`, the registry entry
`REGISTRY["libero_pro"]`. The spec block's keys are `## bench.libero`'s.

### Extension points

As `## bench.libero`: provide `bench.adapter`, no inject, no event listened, the same members and compile surface,
capabilities from the `libero_pro` registry entry.

### Model Experience

#### What the model sees

None, as for `## bench.libero`: the frozen review block, the 10-row chunk and the `libero_pro` teacher files are the
bytes the compiler produced before the move (`tests/test_libero_pro.py`'s G6 test, `g1_bench.py`).

#### Token effect

Zero.

#### Cache effect

None.

### Known Limitations and Deferred Work

See `## bench.libero`.

## bench.robocasa365

### Purpose

This is RoboCasa365's `bench.adapter` Provider: one Panda arm on the Omron mobile base (PandaOmron, robocasa `a07e365`
on robosuite `5ce6643`), run through the pinned OpenWAM's `benchmarks/robocasa365/single_eval.py` loop with its released
client. Through it, the campaign and the matrix compiler reach RoboCasa365 without importing any RoboCasa365 module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`, and
  `named`, `adapter_of`, `capabilities_of` that every row's module serves).
- **Provider:** `oeh_eval.robocasa365_provider`, in the function form of R1.8 (b). Its compile part,
  `oeh_eval.robocasa365_emit`, is imported only when a compile asks for it. That part already lived in its own module
  but registered itself into `matrix_emit`'s tables (`EMITTERS`, `FREEZERS`, `REQUIRED`, `OPTIONAL`) when the compiler
  imported it for that side effect. Now nothing registers: the compiler asks the row. Moved unchanged:
  `emit_robocasa365`, `robocasa365_spec_check`, the policy freezer (`freeze_robocasa365`, formerly
  `_freeze_robocasa365`); the block's required keys moved to `robocasa365_provider.REQUIRED`.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Row:** id `bench.robocasa365`, kind `bench`, module `robocasa365_provider`. The row is derived on every call from
  the registry entry `oeh_eval.benchmarks.REGISTRY["robocasa365"]` (status `wired`). It has no `config_schema` and no
  `validate`, and is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` (one module, one row) is true when the frozen campaign config's `adapter` names
  `robocasa365`. `registry.load_config` refuses a config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: robocasa365`):**
  - Required keys are `robocasa365_provider.REQUIRED`, the 17 keys `robocasa365_emit` put in
    `matrix_emit.REQUIRED["robocasa365"]` before (RoboTwin's plus `robosuite_root`, without `gpt_inputs`).
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`), no more, as its `OPTIONAL` entry
    was.
  - `spec_check` adds nothing beyond the keys, as before the move: the compiler never ran RoboCasa365's own check when
    the spec loaded. `robocasa365_spec_check` (direct and oeh_review only, the review template only, the review
    settings only RoboDojo implements refused) still runs per case, at the top of `emit`.
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:** `success_semantics` `official`, `scored` false, `review` true, `campaign_schema`
  `oeh.eval.campaign.v3`, `embodiment` `mobile_arm_eef12`. Declared facts of the registry entry, read through
  `plugins.capabilities`.
- **Members:**
  - `enabled`, and `adapter_of` and `capabilities_of` (the definition's, as every row has).
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)` (the `robocasa365` policy schema),
    `spec_check(spec, block, declared, name)` and `block_keys(common)`.
- **Emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names. It needed one name the kit lacked,
  `HEX40` (the 40-hex revision form); B4 added it to the kit rather than a local copy, since the compiler checks the pod
  state's pins against the same pattern and EBench's emitter uses it too (`ebench_emit`, B7).
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark both in the
  compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds RoboCasa365's emitter, freezer, spec check and block keys, and
how the campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the review
block (the spec's, plus the case's task and its source and `control_hz` 20), the 32-row chunk (one OpenWAM generation
through the released client), the teacher inputs (`robocasa365_emit.TEACHER_INPUTS`) and the teacher files they name
(`teacher/robocasa365/{SKILL.md, teacher_context.md, task_context.json}`, `teacher/gate_prompt.md`). Those bytes are what
the compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_robocasa365_review_spec.py::ReviewCompileTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity (R7.6, declared migration):** RoboCasa365's `EXECUTION_MODULES` no longer lists
  `robotwin_launch`, `libero_openwam` and `libero_official`, as the `bench_common` README asks each Provider PR to do.
  Since B1 the launcher helpers and the server entry run `bench_common`'s copies, which stay listed; no RoboCasa365
  module imports the three (`test_robocasa365s_campaign_identity_lists_no_other_benchmarks_module`, and
  `test_robocasa365.py`'s `ExecutionModulesTest` hashes exactly the list).
  - A fresh RoboCasa365 campaign freeze therefore hashes three files fewer, and `robocasa365.py`'s own digest changed:
    `files_sha256` differs from the trunk's.
  - A campaign frozen on an earlier tree and resumed on this one sees a different `files_sha256` and is refused, as
    after any edit to a listed module. No RoboCasa365 campaign was running on the node when this landed.
  - `evaluator_sha256` (`robocasa365_client.EVALUATOR_MODULES`), policy `identity_files` and `configuration_sha256` do
    not change: no `oeh_policy` file and no evaluator module was edited.
- **Load-time check:** `docs/benchmark-adapters/robocasa365.md` said the block's conditions were checked when the spec
  loads; the compiler in fact ran `robocasa365_spec_check` per case, in `emit`. The row keeps that (a load-time check
  would refuse a spec earlier, for instance one whose RoboCasa365 cases are not selected), and the doc now says so.
  Moving the check to load time is a behaviour change for a later PR to decide.
- **Copies of shared helpers:** `robocasa365.SERVER_DEFAULTS` is a copy of `bench_common.openwam_server`'s (bench_common
  README); dropping it edits the adapter again and is left.
- **Policy side not moved:** RoboCasa365's policy half (`oeh_policy.robocasa365*`, `teacher/robocasa365/`) is not part
  of this row. Editing a top-level `oeh_policy/*.py` changes the LIBERO family's `configuration_sha256` and every fresh
  freeze's `identity_files`, so it is left as it is.
- **The emit kit and the name tables:** as `## bench.libero` (the kit still lives in the compiler; `TEACHER_PROVIDERS`
  and `REVIEW_CREDENTIAL_KEYS` belong to the `decision.transport` lane).
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped) and
  does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node is
  run as proof (G2).

## bench.robocasa_gr1

### Purpose

This is RoboCasa GR1's `bench.adapter` Provider: the Fourier GR1 humanoid's arms, hands and waist (EEF33) on the 24
tabletop tasks of robocasa-gr1-tabletop-tasks `4840e67`, run through the pinned OpenWAM's
`benchmarks/robocasa_gr1/single_eval.py` loop with its released client. Through it, the campaign and the matrix compiler
reach RoboCasa GR1 without importing any RoboCasa GR1 module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`, and
  `named`, `adapter_of`, `capabilities_of` that every row's module serves).
- **Provider:** `oeh_eval.robocasa_gr1_provider`, in the function form of R1.8 (b). Its compile part,
  `oeh_eval.robocasa_gr1_matrix`, is imported only when a compile asks for it. That part already lived in its own
  module, but the compiler reached it in two places: two forwarding functions and four table entries in `matrix_emit`
  (`EMITTERS`, `FREEZERS`, `REQUIRED`, `OPTIONAL`), and a branch on the name `robocasa_gr1` in `matrix.load_spec` that
  ran its `spec_check` (R2.2, left by B2). Both are gone: the compiler asks the row. `emit`, `freeze` and `spec_check`
  are unchanged; the block's required keys moved to `robocasa_gr1_provider.REQUIRED`.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Row:** id `bench.robocasa_gr1`, kind `bench`, module `robocasa_gr1_provider`. The row is derived on every call from
  the registry entry `oeh_eval.benchmarks.REGISTRY["robocasa_gr1"]` (status `wired`). It has no `config_schema` and no
  `validate`, and is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` (one module, one row) is true when the frozen campaign config's `adapter` names
  `robocasa_gr1`. `registry.load_config` refuses a config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: robocasa_gr1`):**
  - Required keys are `robocasa_gr1_provider.REQUIRED`, the 16 keys `matrix_emit.REQUIRED["robocasa_gr1"]` held
    (RoboTwin's without `gpt_inputs`).
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`), no more, as its `OPTIONAL` entry
    was.
  - `spec_check` is `robocasa_gr1_matrix.spec_check`, run when the spec loads, as before: direct and oeh_review only,
    the GR1 EEF33 embodiment, a review template for oeh_review, and the review settings only RoboDojo implements
    (`guard`, `schedule: on_stall`, the brain channel) refused. `load_spec` calls it at the point where its own branch
    did (right after the keys are checked, before the case knobs), under the same condition (the block's `enabled`),
    so a spec is refused with the same text at the same time.
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:** `success_semantics` `official`, `scored` false, `review` true, `campaign_schema`
  `oeh.eval.campaign.v3`, `embodiment` `gr1_eef33`. Declared facts of the registry entry, read through
  `plugins.capabilities`.
- **Members:**
  - `enabled`, and `adapter_of` and `capabilities_of` (the definition's, as every row has).
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)` (the `robocasa_gr1` policy schema),
    `spec_check(spec, block, declared, name)` and `block_keys(common)`.
- **Emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names, and needed none the kit lacked. It
  used one private name, `_official_sources`, of which it ran only the half that hashes official files into the lock
  (it named no adapter directory). That half is now `robocasa_gr1_matrix._official_sources`, with the same refusal text
  and the same reads in the same order; the compiler's own helper stays for RoboDojo's emitter, which still uses both
  halves.
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark both in the
  compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds RoboCasa GR1's emitter, freezer, spec check and block keys, and
how the campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the review
block (the spec's, plus the case's task and its source and `control_hz` 20), the 32-row chunk (one OpenWAM generation
through the released client), the teacher inputs (`robocasa_gr1_matrix.TEACHER_INPUTS`) and the teacher files they name
(`teacher/robocasa_gr1/{SKILL.md, teacher_context.md, task_context.json}`, `teacher/gate_prompt.md`). Those bytes are
what the compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_robocasa_gr1_review_spec.py::ReviewCompileTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity (R7.6, declared migration):** RoboCasa GR1's `EXECUTION_MODULES` no longer lists
  `robotwin_launch`, `libero_openwam` and `robotwin_evidence`, and `robocasa_gr1_client.EVALUATOR_MODULES` no longer
  lists `robotwin_evidence.py`, as the `bench_common` README asks each Provider PR to do. Since B1 the launcher helpers,
  the server entry and the evidence log run `bench_common`'s copies, which stay listed; no RoboCasa GR1 module imports
  the three (`test_bench_common.py::test_robocasa_gr1s_campaign_identity_lists_no_other_benchmarks_module_*`).
  - A fresh RoboCasa GR1 campaign freeze therefore hashes three files fewer, and `robocasa_gr1.py`'s and
    `robocasa_gr1_client.py`'s own digests changed: `files_sha256` differs from the trunk's, and so does the evaluator
    digest set each attempt's client reports (`evaluator_sha256`, one key fewer).
  - A campaign frozen on an earlier tree and resumed on this one sees a different `files_sha256` and is refused, as
    after any edit to a listed module. No RoboCasa GR1 campaign was running on the node when this landed.
  - Policy `identity_files` and `configuration_sha256` do not change: no `oeh_policy` file was edited.
- **`libero_official` stays in both lists:** the review condition's client, `oeh_policy.robocasa_gr1_runner`, imports
  `split_argv` through `oeh_eval.libero_official` (the one entry of `test_bench_plugins.CROSS_FAMILY_ALLOWED`), so the
  module runs in a GR1 attempt and is hashed. Repointing the runner to `oeh_eval.bench_common.argv` edits a top-level
  `oeh_policy` file, which changes every fresh policy freeze's `identity_files` and the LIBERO family's
  `configuration_sha256` (`libero_config.freeze` digests `oeh_policy/*.py`). That is a declared identity migration of
  its own, left for a later PR; `libero_official` leaves the two lists in the same PR.
- **Copies of shared helpers:** `robocasa_gr1.SERVER_DEFAULTS` and its `deploy_device` are byte-identical copies of
  `bench_common.openwam_server`'s (bench_common README). This PR moved only the compile path and the identity lists;
  importing them from `bench_common` instead is a change to the adapter's own code, left for a later PR.
- **Policy side not moved:** RoboCasa GR1's policy half (`oeh_policy.robocasa_gr1*`, `teacher/robocasa_gr1/`) is not
  part of this row, for the same identity reason.
- **The emit kit and the name tables:** as `## bench.libero` (the kit still lives in the compiler; `TEACHER_PROVIDERS`
  and `REVIEW_CREDENTIAL_KEYS` belong to the `decision.transport` lane).
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped and
  its check does not run) and does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node is
  run as proof (G2).

## bench.vlabench

### Purpose

This is VLABench's `bench.adapter` Provider: one Franka Panda on dm_control/MuJoCo (VLABench `cf588fe`), an absolute
end-effector target per step that its Evaluator turns into joint targets by IK, run through the pinned OpenWAM's
`benchmarks/vlabench/single_eval.py` loop with its released client. Through it, the campaign and the matrix compiler
reach VLABench without importing any VLABench module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`, and
  `named`, `adapter_of`, `capabilities_of` that every row's module serves).
- **Provider:** `oeh_eval.vlabench_provider`, in the function form of R1.8 (b). Its compile part,
  `oeh_eval.vlabench_emit`, is imported only when a compile asks for it. Unlike RoboCasa365's and RoboCasa GR1's, that
  part was the compiler's own code: the "VLABench (review mode only)" section of `matrix_emit`, with four table entries
  (`EMITTERS`, `FREEZERS`, `REQUIRED`, `OPTIONAL`) and two function-level imports of `oeh_eval.vlabench` and
  `oeh_eval.vlabench_client`. B6 moved the section unchanged, as B2 moved RoboTwin's into `robotwin_emit`:
  `emit_vlabench`, its readers (`_vlabench_step_limit`, `_vlabench_episode`, `_vlabench_assets`,
  `vlabench_request_timeout`, `_vlabench_weights`, `_vlabench_policy`), the policy freezer (`freeze_vlabench`, formerly
  `_freeze_vlabench`), `TEACHER_INPUTS` (formerly `VLABENCH_TEACHER_INPUTS`) and `CLIENT_SETS` (formerly
  `VLABENCH_CLIENT_SETS`). The block's required keys moved to `vlabench_provider.REQUIRED`. The compiler now imports no
  VLABench module.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Row:** id `bench.vlabench`, kind `bench`, module `vlabench_provider`. The row is derived on every call from the
  registry entry `oeh_eval.benchmarks.REGISTRY["vlabench"]` (status `wired`). It has no `config_schema` and no
  `validate`, and is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` (one module, one row) is true when the frozen campaign config's `adapter` names
  `vlabench`. `registry.load_config` refuses a config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: vlabench`):**
  - Required keys are `vlabench_provider.REQUIRED`, the 16 keys `matrix_emit.REQUIRED["vlabench"]` held (RoboTwin's
    without `gpt_inputs`).
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`), no more, as its `OPTIONAL` entry
    was.
  - `spec_check` adds nothing beyond the keys, as before the move: the compiler ran no VLABench check when the spec
    loaded. The roles check (direct and oeh_review only) and the review template check still run per case, at the top
    of `emit_vlabench`; the review settings only RoboDojo implements (`guard`, the brain channel) are still refused by
    the policy freeze.
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:** `success_semantics` `official`, `scored` true (the Evaluator also reports a progress score),
  `review` true, `campaign_schema` `oeh.eval.campaign.v3`, `embodiment` `single_arm_ee`. Declared facts of the
  registry entry, read through `plugins.capabilities`.
- **Members:**
  - `enabled`, and `adapter_of` and `capabilities_of` (the definition's, as every row has).
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)` (the `vlabench` policy schema),
    `spec_check(spec, block, declared, name)` and `block_keys(common)`.
- **Emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names (`pinned_yaml`,
  `openwam_chunk_rows`, `check_first_decision`, `freeze_subprocess`, …), and needed none the kit lacked: the section
  used no private name of the compiler.
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark both in the
  compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds VLABench's emitter, freezer, spec check and block keys, and how
the campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the review block
(the spec's, plus the case's task and its source and `control_hz` 10), the 32-row chunk (one OpenWAM generation
through the released client), the teacher inputs (`vlabench_emit.TEACHER_INPUTS`) and the teacher files they name
(`teacher/vlabench/{SKILL.md, teacher_context.md, task_context.json}`, `teacher/gate_prompt.md`). Those bytes are what
the compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_vlabench_review_spec.py::ReviewCompileTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity (R7.6, declared migration):** VLABench's `EXECUTION_MODULES` no longer lists `robotwin_launch`,
  `libero_openwam` and `libero_official`, as the `bench_common` README asks each Provider PR to do. Since B1 the
  launcher helpers and the server entry run `bench_common`'s copies, which stay listed; no VLABench module imports the
  three, and the review condition's client (`oeh_policy.vlabench_runner`) imports only `vlabench_client` and
  `runtime_config` from `oeh_eval` (`test_bench_common.py::test_vlabenchs_campaign_identity_lists_no_other_benchmarks_module`).
  - A fresh VLABench campaign freeze therefore hashes three files fewer, and `vlabench.py`'s own digest changed:
    `files_sha256` differs from the trunk's.
  - A campaign frozen on an earlier tree and resumed on this one sees a different `files_sha256` and is refused, as
    after any edit to a listed module. No VLABench campaign was running on the node when this landed.
  - `evaluator_sha256` (`vlabench_client.EVALUATOR_MODULES`, which never listed another benchmark's file), policy
    `identity_files` and `configuration_sha256` do not change: no `oeh_policy` file and no evaluator module was edited.
- **Load-time check:** VLABench's own checks (the roles, the review template) still run per case, in `emit`. A
  load-time check would refuse a spec earlier (for instance one whose VLABench cases are not selected); moving it is a
  behaviour change for a later PR to decide.
- **Copies of shared helpers:** `vlabench.SERVER_DEFAULTS` and its `deploy_device` are copies of
  `bench_common.openwam_server`'s (bench_common README). This PR moved only the compile path and the identity list;
  importing them from `bench_common` instead edits the adapter's own code again and is left for a later PR.
- **Policy side not moved:** VLABench's policy half (`oeh_policy.vlabench*`, `teacher/vlabench/`) is not part of this
  row. Editing a top-level `oeh_policy/*.py` changes the LIBERO family's `configuration_sha256` and every fresh
  freeze's `identity_files`, so it is left as it is.
- **The emit kit and the name tables:** as `## bench.libero` (the kit still lives in the compiler; `TEACHER_PROVIDERS`
  and `REVIEW_CREDENTIAL_KEYS` belong to the `decision.transport` lane).
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped) and
  does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node is
  run as proof (G2).

## bench.ebench

### Purpose

This is EBench's `bench.adapter` Provider: GenManip's lift2 on Isaac Sim 4.1 (a mobile base, a fixed lift and two
six-joint R5a arms with two-finger grippers), one GenManip task instance per case, run through OpenWAM's released EBench
bridge (`benchmarks/ebench/openwam2ebench_interface.py`, XPolicyLab `fa431ec`) against GenManip's local evaluation
server, whose own result is the judge. Through it, the campaign and the matrix compiler reach EBench without importing
any EBench module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`, and
  `named`, `adapter_of`, `capabilities_of` that every row's module serves).
- **Provider:** `oeh_eval.ebench_provider`, in the function form of R1.8 (b). Its compile part, `oeh_eval.ebench_emit`,
  is imported only when a compile asks for it. As VLABench's, that part was the compiler's own code: the
  "EBench (oeh_eval.ebench)" section of `matrix_emit`, with four table entries (`EMITTERS`, `FREEZERS`, `REQUIRED`,
  `OPTIONAL`) and two function-level imports of `oeh_eval.ebench`. B7 moved the section unchanged: `emit_ebench`, its
  spec check (`ebench_spec_check`), its readers (`_ebench_task`, `_ebench_assets`, `_ebench_checkpoint`,
  `_ebench_policy`, `_ebench_review_model`), the policy freezer (`freeze_ebench`, formerly `_freeze_ebench`) and four
  constants (`ROLES`, `PINS`, `TEACHER_INPUTS`, `CASE_KEYS`, formerly prefixed `EBENCH_`). The block's required keys
  moved to `ebench_provider.REQUIRED`, its optional keys to `ebench_provider.block_keys`. The compiler now imports no
  EBench module.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`.

### Configuration

- **Row:** id `bench.ebench`, kind `bench`, module `ebench_provider`. The row is derived on every call from the
  registry entry `oeh_eval.benchmarks.REGISTRY["ebench"]` (status `wired`). It has no `config_schema` and no
  `validate`, and is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` (one module, one row) is true when the frozen campaign config's `adapter` names `ebench`.
  `registry.load_config` refuses a config whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: ebench`):**
  - Required keys are `ebench_provider.REQUIRED`, the 19 keys `matrix_emit.REQUIRED["ebench"]` held (GenManip's
    checkout and `client_root`, the bridge's env and freeze beside the simulator's and the policy's,
    `server_ready_seconds` and `sim_ready_seconds`; no `control_hz` and no `gpt_inputs`).
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`) without `control_hz` and
    `control_hz_source` (`PER_CASE`: the rate is 1 / the case's `physics_dt`, never a block value), plus
    `genmanip_environment` (`OPTIONAL`), as its `OPTIONAL` entry was.
  - `spec_check` adds nothing beyond the keys, as before the move: the compiler ran no EBench check when the spec
    loaded. `ebench_spec_check` (direct and oeh_review only, the review template, and through
    `oeh_policy.contracts.check_review_benchmark` the review settings only RoboDojo implements, such as `guard` and the
    brain channel) still runs per case, at the top of `emit_ebench`.
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:** `success_semantics` `official`, `scored` true (GenManip's server also reports a score), `review`
  true, `campaign_schema` `oeh.eval.campaign.v3`, `embodiment` `dual_arm_mobile_ee`. Declared facts of the registry
  entry, read through `plugins.capabilities`.
- **Members:**
  - `enabled`, and `adapter_of` and `capabilities_of` (the definition's, as every row has).
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)` (the `ebench` policy schema),
    `spec_check(spec, block, declared, name)` and `block_keys(common)`.
- **Emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names (`HEX40`, `pinned_yaml`,
  `openwam_chunk_rows`, `checked_pins`, `freeze_subprocess`, …). The section used one private name of the compiler,
  `_existing` (refuse a missing official source); `ebench_emit` has its own four-line copy with the same refusal text,
  as RoboCasa GR1's compile part took the half of `_official_sources` it used (B5), rather than the kit taking a private
  name. RoboDojo's emitter took the compiler's along with the rest of its section (B8).
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark both in the
  compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds EBench's emitter, freezer, spec check and block keys, and how the
campaign reaches the adapter class. Indirectly, the Model reads what the frozen configs carry: the review block (the
spec's, plus the case's task family, its source and `control_hz` = 1 / the case's `physics_dt`, 30 or 60), the 32-row
chunk (one OpenWAM generation through the released bridge), the teacher inputs (`ebench_emit.TEACHER_INPUTS`: the three
bridge views, the measured opening and the base pose among them) and the teacher files they name
(`teacher/ebench/{SKILL.md, teacher_context.md, task_context.json}`, `teacher/gate_prompt.md`). Those bytes are what the
compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_ebench_review_spec.py::ReviewCompileTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity (R7.6, declared migration):** EBench's `EXECUTION_MODULES` no longer lists `robotwin_launch`,
  `libero_openwam` and `libero_official`, as the `bench_common` README asks each Provider PR to do. Since B1 the
  launcher helpers and the server entry run `bench_common`'s copies, which stay listed; no EBench module imports the
  three, and the review condition's client (`oeh_policy.ebench_runner`) imports only `ebench_client` and
  `runtime_config` from `oeh_eval` (`test_bench_common.py::test_ebenchs_campaign_identity_lists_no_other_benchmarks_module`).
  - A fresh EBench campaign freeze therefore hashes three files fewer, and `ebench.py`'s own digest changed:
    `files_sha256` differs from the trunk's.
  - A campaign frozen on an earlier tree and resumed on this one sees a different `files_sha256` and is refused, as
    after any edit to a listed module. No EBench campaign was running on the node when this landed.
  - `evaluator_sha256` (`ebench_client.EVALUATOR_MODULES`, which never listed another benchmark's file), policy
    `identity_files` and `configuration_sha256` do not change: no `oeh_policy` file and no evaluator module was edited.
- **Load-time check:** `ebench_spec_check` still runs per case, in `emit`. A load-time check would refuse a spec earlier
  (for instance one whose EBench cases are not selected); moving it is a behaviour change for a later PR to decide.
- **A copied helper:** `ebench_emit._existing` duplicates the compiler's private `_existing`, which moved to
  `robodojo_emit` with RoboDojo's section (B8). The two copies can become one public helper of the kit.
- **Policy side not moved:** EBench's policy half (`oeh_policy.ebench*`, `teacher/ebench/`) is not part of this row.
  Editing a top-level `oeh_policy/*.py` changes the LIBERO family's `configuration_sha256` and every fresh freeze's
  `identity_files`, so it is left as it is.
- **The emit kit and the name tables:** as `## bench.libero` (the kit still lives in the compiler; `TEACHER_PROVIDERS`
  and `REVIEW_CREDENTIAL_KEYS` belong to the `decision.transport` lane).
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped) and
  does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node is
  run as proof (G2).

## bench.robodojo

### Purpose

This is RoboDojo's `bench.adapter` Provider: RoboDojo's two-arm robot on Isaac Lab (RoboDojo `ee67a14`, action space
`robodojo_ee`), one frozen panel case per attempt, run through RoboDojo's own official loop and client
(`scripts/robodojo.sh`, `src/eval_client/main.py`), whose result is the judge. It is the benchmark the
evaluator ran first and the only one on campaign schema v2. Through the row, the campaign, the matrix compiler, the
matrix runner and `oeh-eval report --official` reach RoboDojo without importing any RoboDojo module.

- **Service Definition:** `oeh_eval.plugins` (service key `bench.adapter`, `CAPABILITY_KEYS`, `COMPILE_SURFACE`, and
  `named`, `adapter_of`, `capabilities_of` that every row's module serves). B8 added three things to it, all shared:
  - `PROVIDER_DECLARED`: the two capability keys a Provider module declares itself (`unbounded_wall`, `gpu_binding`),
    which `capabilities_of` reads from the row's module (a module that declares neither has them false).
  - `declaring(key)`: the registered benchmarks whose row declares a capability true. An unknown key is refused.
  - `official_summary(name)`: the row's optional summarizer member, or `None`.
- **Provider:** `oeh_eval.robodojo_provider`, in the function form of R1.8 (b). Its compile part,
  `oeh_eval.robodojo_emit`, is imported only when a compile asks for it.
  - As VLABench's and EBench's, that part was the compiler's own code: the "RoboDojo (final)" section of `matrix_emit`,
    with four table entries (`EMITTERS`, `FREEZERS` under the schema name `openwam`, `REQUIRED`, `OPTIONAL`) and
    module-level imports of `oeh_eval.robodojo`, `direct_bridge`, `runtime_config` and `install`.
  - B8 moved the section unchanged: `emit_robodojo`, its readers (`_openwam_reference`, `robodojo_openwam_launch`,
    `_openwam_block`, `_backend_model`, `_backend_launch_environment`, `_robodojo_policy`, `robodojo_request_timeout`,
    `_step_limit`, `step_limit_override`), its constants (`BACKEND_KEYS`, `STEP_LIMIT_LABEL`,
    `DEFAULT_OBSERVATION_EVIDENCE`), and the four compiler helpers only this section used (`_fmt`, `_existing`,
    `_official_sources`, `check_providers`).
  - The policy freezer is `freeze_robodojo`, formerly the compiler's `_freeze_openwam`. It now makes the check that
    `freeze_policy` made for that freezer alone (the frozen file's hash is the reported `configuration_sha256`), with
    the same refusal. The block's keys moved to `robodojo_provider.REQUIRED` and `OPTIONAL`.
  - Three names of the section that other emitters use stay in the compiler's kit: `CLIENT_MARGIN_SECONDS`,
    `check_first_decision` and `model_call_seconds`.
  - The compiler's four tables are now empty, and it imports no benchmark module.
- **Consumers:**
  - `oeh_eval.registry.adapter_class(name, cfg)` (campaign load), through `plugins.adapter`.
  - `oeh_eval.matrix_emit`: `emitter_for`, `freezer_for`, `block_keys` and `spec_check_for`, through
    `plugins.compiler`.
  - `oeh_eval.matrix.load_spec`: the block's keys, and since B8 the null `defaults.wall_seconds` check, through
    `plugins.declaring("unbounded_wall")`.
  - `oeh_eval.matrix.check_gpu_binding` (`matrix run --gpu`), through `plugins.declaring("gpu_binding")`.
  - `oeh_eval.cli` `report --official`, through `registry.official_summary` and `plugins.official_summary`.

### Configuration

- **Row:** id `bench.robodojo`, kind `bench`, module `robodojo_provider`. The row is derived on every call from the
  registry entry `oeh_eval.benchmarks.REGISTRY["robodojo"]` (status `wired`). It has no `config_schema` and no
  `validate`, and is not composed through a `plugins` key: a campaign config carries no row block.
- **Switch:** `enabled(cfg)` (one module, one row) is true when the frozen campaign config names `robodojo`. A schema v2
  config names it in `benchmark`, which `plugins.named` reads when there is no `adapter`. Until B8 the shared
  `plugins.bench` served this row with the same predicate (`enabled_robodojo`). `registry.load_config` refuses a config
  whose row switch is off, before anything starts.
- **Spec block (`benchmarks.<name>` with `adapter: robodojo`):**
  - Required keys are `robodojo_provider.REQUIRED`, the 21 keys `matrix_emit.REQUIRED["robodojo"]` held.
  - Optional keys are the ones every block may set (`matrix_emit._COMMON_OPTIONAL`) plus `robodojo_provider.OPTIONAL`
    (`assets_revision`, `openwam_reference`, `step_limit`, `layout_selection`, `observation_evidence`, `backend`,
    `step_limit_override`), as its `OPTIONAL` entry was.
  - `spec_check` adds nothing beyond the keys, as before the move: the compiler ran no RoboDojo check when the spec
    loaded. RoboDojo's own refusals still run per case, in `emit_robodojo`: a layout other than 0 without
    `layout_selection`, a reference attempt that is not a sealed direct one, a model call longer than the official
    client allows, a `backend` block without its keys, and the rest.
- **Declared facts:** `UNBOUNDED_WALL` and `GPU_BINDING`, both true, in the Provider module (see capabilities below).
- **Lowering:** the row lowers to no flat key. The campaign and policy configs it emits are the bytes the compiler
  emitted before the move.

### Extension points

- **provide:** `bench.adapter`. The service value is the Provider module, since the row has no `apply`.
- **inject:** none.
- **events:** none listened (the host declares `bench/launch_env` and `bench/judge`, with no listener yet).
- **capabilities:**
  - From the registry entry: `success_semantics` `official`, `scored` true (RoboDojo's judge also reports a score),
    `review` true, `campaign_schema` `oeh.eval.campaign.v2`, `embodiment` `dual_arm_ee16`.
  - Declared by the Provider module: `unbounded_wall` true (a campaign may run an attempt without a wall-clock budget)
    and `gpu_binding` true (an attempt runs on the GPU a bound runner names, `compute.bound`). Every other row has them
    false.
  - All are read through `plugins.capabilities`. The matrix reads the two declared ones instead of RoboDojo's name
    (R1.7), with the refusal texts it had.
- **Members:**
  - `enabled`, and `adapter_of` and `capabilities_of` (the definition's, as every row has).
  - The compile surface: `emit(ctx, case)`, `freeze(template, output, python)` (the `robodojo` policy schema, which
    the compiler's table named `openwam`), `spec_check(spec, block, declared, name)` and `block_keys(common)`.
  - `official_summary(config, campaign)`, optional and RoboDojo's alone: RoboDojo's own aggregator over a campaign's
    sealed attempts (`oeh_eval.robodojo_summary`), imported only when the CLI asks for it.
- **Emit kit:** the compile part imports from `matrix_emit` only `EMIT_KIT` names (`campaign_launch_environment`,
  `freeze_policy`, `freeze_subprocess`, `checked_pins`, `review_model_entry`, …), and needed none the kit lacked. The
  compiler's private helpers it used were used by no other emitter, so they moved with it.
- **Launch environment order:** `emit_robodojo` still calls `campaign_launch_environment` (the kit's, which puts the
  `oeh-plugins` package on the path) and then `_backend_launch_environment`, so a `backend` block's package comes first
  and `oeh-plugins` second (`tests/test_wallx_backend_spec.py`).
- **Refusals:** a Provider that declares only part of the surface (`plugins.compiler`), and a benchmark both in the
  compiler's tables and in a row's surface (`matrix_emit._row_surface`).

### Model Experience

#### What the model sees

None, as the row changes only where the compiler finds RoboDojo's emitter, freezer, spec check and block keys, where the
matrix reads two facts about RoboDojo, and how the campaign and the CLI reach the adapter class and the summarizer.
Indirectly, the Model reads what the frozen configs carry. The review block holds the spec's settings plus the case's
task and its source and `control_hz` 25. The chunk is one 32-row OpenWAM generation. The teacher inputs are the
kit's `review_model_entry` list (the head and wrist views, the end-effector state, the gripper command ledger and the
rest), and the teacher files are `teacher/{SKILL.md, teacher_context.md, task_context.json, gate_prompt.md,
terminal_contract.md}`. Those bytes are what the compiler produced before the move:

- `scripts/plugin-gates/g1_bench.py` checks every compile of the compile test modules for byte equality.
- `tests/test_review_spec.py::ReviewSpecPodTest::test_g6_*` pins them through the row.

#### Token effect

Zero.

#### Cache effect

None. No prompt, tool schema or packet byte changes, so no Codex app-server or provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- **Campaign identity (R7.6, unchanged):** RoboDojo's `EXECUTION_MODULES` never listed another benchmark's module, so
  B8 trims nothing (`test_bench_common.py::test_robodojos_campaign_identity_lists_no_other_benchmarks_module`).
  - The row's modules (`robodojo_provider`, `robodojo_emit`, `robodojo_summary`) are not listed. They run at compile
    and report time, as the compiler and the CLI do.
  - The policy side imports from `oeh_eval` only `direct_bridge`, `runtime_config` and `install`, all listed.
  - No listed module, no `oeh_policy` file and no evaluator file was edited. `files_sha256`, policy `identity_files`
    and `configuration_sha256` therefore do not change, and a campaign frozen on an earlier tree resumes on this one.
- **Name branches outside this row:** two places still pick RoboDojo by name, and both are frozen for the G lane.
  - `oeh_policy/runtime.py` writes the readiness row `distill-arx-ledger` for RoboDojo and `distill-sim-ready` for the
    rest.
  - `python/oeh-eval/ops/campaigns/review-ladder/make_spec.py` builds RoboDojo's ladder specs.
  - Editing a top-level `oeh_policy/*.py` also changes every fresh freeze's `identity_files`.
- **Texts that name RoboDojo:** the refusal "null defaults.wall_seconds is supported only for RoboDojo-only specs", the
  `--official` help, its refusal and its "Official RoboDojo summary" line are kept byte-identical. They name the only
  row that declares the fact or has the member. A second such row would need new texts, which is a behaviour change.
- **The emit kit:** the kit still lives in the compiler (`matrix_emit.EMIT_KIT`). Moving it to the definition side is
  later work, as `## bench.libero` says (`TEACHER_PROVIDERS` and `REVIEW_CREDENTIAL_KEYS` belong to the
  `decision.transport` lane).
- **Two copies of `_existing`:** `robodojo_emit._existing` and `ebench_emit._existing` are the same four lines with the
  same refusal text. With both emitters out of the compiler, they can become one public helper of the kit.
- **The subprocess freeze's path:** when `oeh_policy` is not importable, `freeze_robodojo` freezes through the policy
  env's interpreter (`freeze_subprocess`), whose environment does not carry the lock's `PYTHONPATH`. This is unchanged
  from the compiler's freezer and left as it was.
- **`plugins.bench` serves no registered benchmark:** every registered benchmark now has its own Provider module. The
  shared module stays for a benchmark registered before its Provider.
- **Policy side not moved:** RoboDojo's policy half (`oeh_policy.deploy`, the teacher files under `teacher/`) is not
  part of this row, for the reason above.
- **Spec switch vs row switch:** a spec block's own `enabled: false` is the compiler's switch (the block is skipped) and
  does not touch the row.
- **No online validation:** no model-visible byte changes, so this row needs no episode. The R08 replay on the node is
  run as proof (G2).
