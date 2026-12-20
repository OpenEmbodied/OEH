# oeh_eval.bench_common

The common layer of the L1 service `bench.adapter` (plugin protocol R1.3). It is owned by the Service Definition
(`oeh_eval.plugins`: `SERVICE = "bench.adapter"`, `CAPABILITY_KEYS`), not by any benchmark, and it is not a plugin row
itself.

## Purpose

Each benchmark is one Provider of `bench.adapter` (row `bench.<name>`). Before this package, helpers that several
benchmarks use lived inside one of them, so splitting the benchmarks into their own Providers would have made them import
each other. This package holds those helpers, moved unchanged:

| Module | What | Moved from | Used by |
|---|---|---|---|
| `argv` | `split_argv` (`own options -- official arguments`) | `libero_official` | the OpenWAM server entry, LIBERO's official loop, RoboCasa GR1's client |
| `openwam_server` | `import_official_server`, `install_report`, `main` (the frozen OpenWAM WebSocket server entry); `SERVER_DEFAULTS`, `deploy_device` | `libero_openwam`; `robotwin` | `libero_openwam` and the five `<benchmark>_server` entries; RoboTwin and EBench adapters |
| `launch` | `HOST`, `Stopped`, `free_port`, `server_environment`, `probe`, `wait_ready`, `held_signals`, `spawn`, `stop_all`, `_lease` | `robotwin_launch` | the RoboTwin, VLABench, RoboCasa365, RoboCasa GR1 and EBench launchers |
| `evidence` | `EvidenceLog` (without a benchmark's `initial_layout`), `plain`, `action_value`, `policy_input_digest` | `robotwin_evidence` | RoboTwin's and RoboCasa GR1's evidence modules |

The old modules re-export every moved name, so old import paths keep working (`oeh_policy` and
`oeh_eval.shared_openwam` still import through them). Entry names do not change: `python -m oeh_eval.libero_openwam`,
`python -m oeh_eval.<benchmark>_server`, `python -m oeh_eval.robotwin_launch`, the `*_runner.py` and `*_entry.py`
policy names. Two strings keep their old bytes on purpose: `main`'s `--help` text (`DESCRIPTION`, the old
`libero_openwam` docstring) and the `[oeh_eval.robotwin_launch]` prefix of `_lease`'s refusal line in every launcher's
`runner.log`.

## Configuration

None. No row, no `config_schema`, no flat key, no environment variable. Nothing here reads a campaign config; the
callers pass what each function needs.

## Extension points

- Provides: no service and no event. It is code the `bench.adapter` Providers import.
- Injects: nothing. Imports only the standard library and the evaluator core (`oeh_eval.record`,
  `oeh_eval.runtime_config`; `oeh_eval.serving` lazily inside `launch._lease`). It imports no benchmark module
  (`test_the_common_layer_imports_no_benchmark_module`).
- Rule for additions: a helper moves here only when two or more benchmarks import it. One benchmark's helper stays in
  that benchmark's modules (R1.6). No benchmark module imports another benchmark's module
  (`test_no_benchmark_module_imports_another_benchmarks_module`; the allow-list there only shrinks).
- Identity: each module is in the campaign identity (`EXECUTION_MODULES`, hashed by `freeze_shared` into
  `files_sha256`) of every adapter that executes it, and `evidence.py` / `argv.py` are in the evaluator identity
  (`EVALUATOR_MODULES`) of the RoboTwin and RoboCasa GR1 clients. An edit here changes those campaign identities, as an
  edit to the modules it came from did.

## Model Experience

### Evaluation-side helpers

#### What the model sees

None, as everything here runs on the evaluation side: the launcher, the official OpenWAM server entry and the
evaluator's evidence sidecar. No prompt section, tool schema or packet field is built or changed here. The OpenWAM
server is the same frozen `openwam/deploy/server.py` with the same arguments; the sidecar rows are evaluator records,
never policy input.

#### Token effect

Zero.

#### Cache effect

None: no model-visible byte changes, so no Codex app-server or provider prefix cache is invalidated.

## Known Limitations and Deferred Work

- `oeh_policy.robocasa_gr1_runner` still imports `split_argv` through `oeh_eval.libero_official`. Repointing it edits an
  `oeh_policy` module: every fresh policy freeze hashes `oeh_policy/*.py` into `identity_files`, and the LIBERO family's
  `configuration_sha256` digests them too. It is on the G4 allow-list. B5 (`plugin/l1-bench-robocasa-gr1`) made no
  policy-side change and left it, so `libero_official` stays in RoboCasa GR1's `EXECUTION_MODULES` and
  `EVALUATOR_MODULES`; repointing it is a declared identity migration of its own (`oeh_eval/README.md`,
  `## bench.robocasa_gr1`).
- `oeh_eval.matrix_emit` (a Consumer) imported `libero_official.FOLDERS`, `libero_openwam.OFFICIAL_SERVER_FLAGS` and
  `robotwin.flat_int_yaml`. Those are single-benchmark emit-time constants, not shared helpers: `flat_int_yaml` left with
  B2 and the two LIBERO constants with B3, each to its bench row's emitter (`oeh_eval/README.md`, `## bench.robotwin`,
  `## bench.libero`).
- `oeh_eval.shared_openwam` (L2, `backend.openwam`) imports `import_official_server` and `split_argv` through the old
  modules. C1 moves it to this package or to `backend.openwam`.
- RoboCasa365, RoboCasa GR1 and VLABench keep their own copies of `SERVER_DEFAULTS`, and GR1 and VLABench their own
  `deploy_device`. They are identical to the ones here but were never imported across benchmarks. B4, B5 and B6 left
  RoboCasa365's, RoboCasa GR1's and VLABench's (their PRs moved only the compile path and the identity lists);
  dropping them edits each adapter's own code again and is later work.
- The campaign identities kept listing the old modules they listed before; only the `bench_common/*` entries were
  added. Each Provider PR trimmed its own list. RoboTwin's was trimmed in B2 (`libero_openwam` and `libero_official`
  removed), RoboCasa365's in B4 (`robotwin_launch`, `libero_openwam` and `libero_official` removed), RoboCasa GR1's in
  B5 (`robotwin_launch`, `libero_openwam` and `robotwin_evidence` removed, and `robotwin_evidence.py` from its client's
  `EVALUATOR_MODULES`; `libero_official` kept, see the first item), VLABench's in B6 and EBench's in B7 (each
  `robotwin_launch`, `libero_openwam` and `libero_official` removed). RoboDojo's (B8), the last, never listed another
  benchmark's module, so nothing was trimmed and its identity is unchanged (`oeh_eval/README.md`, `## bench.robodojo`).
- Nothing here is a plugin row, so the host does not load or dispose it (G7 does not apply).
