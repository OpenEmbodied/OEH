# oeh_policy.memory plugins

Plugins of L6 (context and memory) that live in this package. One `## <id>` section per plugin id
(docs/plugin-protocol.md R10.3). `memory.clock`, `memory.store` and `memory.spatial` are plugin rows so far.

## memory.clock

### Purpose

The one semantic clock of episode memory: finite, episode-relative simulation seconds. Service Definition
`oeh_policy.memory.clock_service` (service key `memory.clock`, the time-domain and clock-schema strings, the locked API names).
Provider `oeh_policy.memory.clock` re-exports `memory_time` (`seconds`, `validate_clock`, `EpisodeClock`) and `event_tree_time`
(`source_time`, `interval`, `begin`, `finish`, `leaf_history`) unchanged. Ticks are provenance only, never a query coordinate.

### Configuration

- Row id: `memory.clock`; no `config` (a row carrying one is refused before start); `config_schema` `registry.NO_CONFIG` (config absent, `null` or `{}`; A2).
- It lowers to no flat key. `plugins.composed` records the row; nothing else in the validated configuration changes.
- Without the row, behaviour and every identity digest are the same as before: the runtime reads the clock either way.

### Extension points

- provide: `memory.clock`. inject: none. events: none. capabilities: none.
- Consumers today import the time modules directly (the allow-list in `tests/test_memory_clock_plugin.py` gives each reason and
  the lane that removes it); `plugins.service(cfg, "memory.clock")` returns the Provider module when the row is composed.

### Model Experience

#### What the model sees

None, as the plugin rewrites no prompt, tool schema or packet field. Indirectly, through memory replies, the model sees
`start_time_s`, `end_time_s`, `interval_state`, `time_domain` and `interval` values stamped by these modules; this plugin
leaves them byte-identical (proved by G2 and `test_model_visible_time_bytes_are_the_same_through_the_host_*`).

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `runtime.py:1367` (`EpisodeClock`) stays a direct import: runtime.py is frozen until lane G.
- `robodojo_clock.py`, `oeh_eval/direct_bridge.py:142`, `event_tree_steps.py` and the memory siblings keep direct imports;
  each is whitelisted in the G4 test with the PR that removes it. `context/scene_images.py` imports `TIME_DOMAIN` from this
  definition since F10.
- The row has no registrations of its own to undo; G7 (`test_disposing_the_activation_leaves_no_registration_of_the_row`) activates the
  composition and shows `Activation.dispose()` leaves nothing of it.
- The root shims `oeh_policy.memory_time` and `oeh_policy.event_tree_time` are kept as they are.

## memory.store

### Purpose

Append-only, copy-isolated episode records and the non-spatial memory built on them. Service Definition
`oeh_policy.memory.store_service` (service key `memory.store`, the action-history stages, the decision-snapshot schema string,
the packet fields a snapshot leaves out, the locked API names). Provider `oeh_policy.memory.store` re-exports `RecordStore`
(`records`), `ActionHistory`, `StateRegistry` and the `EpisodeMemory` aggregate unchanged. Records are evidence stores, never a
dispatcher or an execution authority; unknown time is never filled from a wall clock.

### Configuration

- Row id: `memory.store`; no `config` (a row carrying one is refused before start); `config_schema` `registry.NO_CONFIG` (config absent, `null` or `{}`; A2).
- It lowers to no flat key. `plugins.composed` records the row; nothing else in the validated configuration changes.
- Without the row, behaviour and every identity digest are the same as before: the runtime builds an `EpisodeMemory` in
  `review-stmem` and `planner` modes either way.

### Extension points

- provide: `memory.store`. inject: none. events: none. capabilities: none.
- Consumers today import the store modules directly (the allow-list in `tests/test_memory_store_plugin.py` gives each reason and
  the lane that removes it); `plugins.service(cfg, "memory.store")` returns the Provider module when the row is composed.
- `memory_migration` now takes the clock through the Provider module `memory.clock` (F1 left it as a direct importer for this PR).

### Model Experience

#### What the model sees

None, as the plugin rewrites no prompt, tool schema or packet field. The records are files under the episode's `memory/`
directory; the model sees them only through memory queries and the Context projection, whose bytes this plugin leaves identical
(proved by G2 and `test_model_visible_store_bytes_are_the_same_through_the_host_*`).

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `runtime.py:603` (`EpisodeMemory`) stays a direct import: runtime.py is frozen until lane G. `runtime.py:1420` calls
  `memory.action_history.record(...)` on the object it built there.
- `teacher.py` does not import the store modules today; any future import waits for the lane E lock.
- `context/offline_check.py` and `memory/task_desc.py` keep direct imports; each is whitelisted in the G4 test with the PR that removes it.
- `MemoryFacade` (`memory/facade.py`) is a Consumer of several backends (episode, spatial, semantic) and stays out of this service;
  it moves with the last of F4/F5.
- `TaskDesc` and `ModuleDesc` are parts of an `EpisodeMemory` but not of the locked API yet.
- The row has no registrations of its own to undo; G7 (`test_disposing_the_activation_leaves_no_registration_of_the_row`) activates the
  composition and shows `Activation.dispose()` leaves nothing of it.

## memory.spatial

### Purpose

What perception's stmem code needs from spatial memory: the L6 half of the cut through the L3<->L6 stmem ring (W1 inventory
§5-5; the L3 half is `perception.stmem`, service `scene.memory_evidence`). Service Definition `oeh_policy.memory.spatial_definition`
(service key `memory.spatial`): the memory LLM contract (`INITIAL_PURPOSES`, `REJECTED_PURPOSES`, `MemoryLLMContractError`,
`authorize`, `ask`, moved here unchanged from `memory/stmem_llm_contract.py`, which re-exports the very objects), `rounded` (the
same code as `context.input_context.rounded`), the locked API and the registry functions. Its one import is the L3 definition
`perception.memory_evidence_definition`, for `MemoryLLMContractError`: the stmem worker refuses a model-call request with that
class too, so since F7b it lives in the lower layer and this definition re-exports it. Provider `oeh_policy.memory.spatial`
re-exports `COMPLETENESS_PROMPT` (`stmem_completeness`) and `semantic_object_input` (`stmem_images`) unchanged.

The Consumers are memory's stmem model-call helpers, which ask a model about the objects memory keeps and reach the Provider
with `spatial_definition.default(plugins.HOST)`. F7b moved them, code unchanged, out of perception (where they made the last
L3 -> L6 edge of the stmem ring, R1.4):

| Module | Class | Before F7b | Old paths that still work |
|---|---|---|---|
| `memory/stmem_confirmation.py` | `ObservationReviews` (initial scene audit, first-object confirmation) | `perception/stmem_confirmation.py` | `oeh_policy.perception.stmem_confirmation`, `oeh_policy.stmem_confirmation` (`sys.modules` aliases) |
| `memory/stmem_semantics.py` | `EntityDescriptions` (first-entity bbox description) | `perception/stmem_semantics.py` | `oeh_policy.perception.stmem_semantics`, `oeh_policy.stmem_semantics` (aliases) |
| `memory/stmem_semantic_client.py` | `SemanticClient` (the semantic channel's client: request, LLM cutoff, input ledger) | a class of `perception/stmem_perception.py` | none: that module keeps the worker (`PerceptionWorker`, `DA3SAM3`), so the class has one path |

In production only tests construct the three classes (`PerceptionWorker` owns no LLM client).

### Configuration

- Row id: `memory.spatial`; no `config` (a row carrying one is refused before start); `config_schema` `registry.NO_CONFIG`.
- The switch is the flat key `mode`: the row is active exactly when stmem runs (`review-stmem` or `planner`,
  `memory_evidence_definition.stmem_on`). It lowers to no flat key; `plugins.composed` records a composed row.
- Refused before start: the row disabled while stmem runs, the row composed while stmem does not run, and, while stmem runs, a
  registry with no `perception.stmem` row (the evidence it injects) or a Provider off its locked API or mixing the class form
  (`SPATIAL_MEMORY`, R1.8).
- Without the row, behaviour and every identity digest of a stmem configuration are the same as before: the row is active by
  the mode either way. The registry change itself moves the `identity_files` digest of `plugins/registry.py` (as every row PR).

### Extension points

- provide: `memory.spatial`. inject: `scene.memory_evidence` (the host refuses an active row with no evidence Provider).
  events: none. capabilities: none.
- A second spatial memory is a second Provider module of the same API and a second row; R3.2 refuses two active Providers.

### Model Experience

#### What the model sees

None, as the plugin rewrites no prompt, tool schema or packet field. The object-confirmation and description requests the stmem
helpers send are built from the same objects (`COMPLETENESS_PROMPT`, the foreground-only preview, the rounding) and are
byte-identical (G6, cross-tree, with stub segmenters and a PATH-stubbed `codex`; F7b repeated it through the new memory paths
and the old alias paths).

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `rounded` is a copy of `context.input_context.rounded`; `test_the_moved_code_is_the_code_it_replaced` pins the two to one
  syntax tree until `context.views` (F8+) owns the projections' rounding. `context/stmem_events.py` still imports
  `input_context.rounded` (an L6-internal import, F8+).
- `memory/stmem.py` asks the host for the evidence Provider at each box update (`_evidence()`): a manifest scan and a cached
  import per call, no change in what is computed.
- The context projections of spatial memory (`context_views`, `scene_images`, `state_context`, `semmem_context`,
  `memory_context`) are `context.views` (F8+; `context_views` since F8, `memory_context` since F9 as the view
  `spatial-snapshot`, `scene_images` since F10 as the view `frame-manifest`, `semmem_context` since F11 as the views
  `semantic-snapshot` and `observation-evidence`); `stmem_runtime.py` (package root) still imports
  `perception.stmem_geometry` and starts the worker as before.
- `memory/task_tree_runtime.source` (the provenance of a task-tree update or attempt) takes its evidence fields from the
  context.views view `observation-evidence` through the host (`views_service.view`, F11) instead of the memory alias
  `memory/semmem_context.py`: an import of the L6 definition `context.views_service`, same layer, not an R1.4 finding. The alias
  shell stays for old import paths.
- Since F7b no perception module imports an L6 module or definition (`tests/test_memory_stmem_helpers.py` scans the whole
  perception package; the two alias shells hold no code); memory imports only the L3 definition, and this definition imports
  it too, for `MemoryLLMContractError`. Both cross-layer edges point downward (R1.4).
- `SemanticClient` has no old path left: `from oeh_policy.stmem_perception import SemanticClient` (and the perception path)
  stopped working with F7b. No package code and no active task-line branch imported it (tests now import
  `oeh_policy.memory.stmem_semantic_client`).
- The rows have no registrations of their own to undo; G7 (`test_disposing_the_activation_leaves_no_registration_of_the_rows`)
  activates the composition and shows `Activation.dispose()` leaves nothing of it.
