# oeh_policy.context plugins

Plugins of L6 (context / memory / token) whose Provider module lives in this package. One `## <id>` section per plugin id
(docs/plugin-protocol.md R10.3). The Service Definitions here are `budget_service.py` (`context.budget`, whose two Providers
are top-level modules, documented in `oeh_policy/README.md`), `estimate_service.py` (`context.estimate`, below) and
`views_service.py` (`context.views`, below; its view Providers are `context.views.scene_metadata`,
`context.views.spatial_memory`, `context.views.scene_images` and `context.views.semantic_memory`).

## context.estimate.o200k

### Purpose

The estimate of one review-teacher call's input tokens, made before the call is sent: the first Provider of the Service
Definition `context.estimate` (`oeh_policy.context.estimate_service`, layer L6, F5), and its default (`DEFAULT`). It counts the
prompt, the tool schema and the request body's input with the `o200k_base` tokenizer (base64 images are left out and estimated
by 32-pixel patches, times 1.2), multiplies the sum by `tokenizer_multiplier` and adds `provider_reserve`. It is a proxy, never
billing: what a call cost is what the provider reports afterwards.

Provider module `oeh_policy.context.input_context` (function form, R1.8); `oeh_policy.input_context` is the same module object
(a compatibility alias that replaces itself in `sys.modules`, unchanged). The service's API is the module's own functions,
unchanged: `validate(block)` (the `review.teacher.input_context` block checked and completed with `DEFAULTS`; `validate({})` is
the default settings), `input_estimate(body, prompt, tool, settings)` and `text_tokens(value)`; plus `NAME` (`o200k`),
`enabled` and `validate_config`. The module's packet and spatial projections and the bounded prompt are not part of the service.

It is a service of its own, not a third Provider of `context.budget`, because it runs together with whichever budget runs: the
teacher estimates every call when `review.teacher.input_context` is given, and the input ledger (`context.budget.input`)
reserves that estimate; the LLM cutoff (`context.budget.llm`) estimates every attempt. One service takes one active Provider
(R3.2; coordinator ruling 2026-11-12).

### Configuration

- Row id: `context.estimate.o200k`; no `config` (a row carrying one is refused before start); `config_schema`
  `registry.NO_CONFIG`.
- The flat keys are the switch, as before: the estimate runs when `review.teacher.input_context` is given (the teacher's
  estimate) or `review.llm_token_budget` is set (the cutoff's). The row lowers to no key: it records the estimate in
  `plugins.composed`, and a row neither flat key turns on is refused before start.
- Settings: the teacher's estimate reads `tokenizer_multiplier` (default 1.15) and `provider_reserve` (default 7500) from its
  validated `review.teacher.input_context`; the cutoff's estimate uses the defaults (`validate({})`), whatever the configuration
  gives, as before. The block is validated where it was: `contracts.validate_review` calls the input ledger's `validate_block`,
  which now reaches `validate` through `estimate_service.default(host)`, with the same texts.
- The estimate is also on when the staged reset is (F6): `review.teacher.context_policy` as an object with `policy:
  reset-policy` (the legacy string estimates nothing by itself). A configuration with only that, no `input_context` and no
  `llm_token_budget`, can now compose the row; before F6 the row was refused there. `enabled` is read only by the row and by
  `plugins.service`, so a configuration without the row is byte-identical.
- Without the row, the validated configuration and every identity digest are what they were; `plugins.service(cfg,
  "context.estimate")` returns this module whenever the flat keys run the estimate, row or not.

### Extension points

- provide: `context.estimate`. inject: none. events: none. No capabilities: no Consumer branches on the estimate.
- Consumers, each through `estimate_service.default(host)`:
  - `oeh_policy.teacher.TeacherBrain._call`: with `review.teacher.input_context`, `input_estimate(...)` on every call (event
    `teacher_input_attribution`; reserved in the input ledger when that runs; an estimate that fails is `TeacherFatal`
    `input_estimator_unavailable`), and `text_tokens(...)` for the reply it adds to its history count.
  - `oeh_policy.llm_budget.BudgetedClient.create` (the LLM cutoff's client): `validate({})`, `input_estimate(...)` before every
    attempt, and `text_tokens(...)` for its history proxy.
  - `oeh_policy.input_budget.validate_block` (the input ledger's block check): `validate(...)`.
  - `oeh_policy.context.reset_capacity.estimate` (F6; the staged reset's capacity, used by `stage_reset` and
    `provider_reconstruction`): `input_estimate(...)` with the stage reset's own `context_policy` settings
    (`tokenizer_multiplier`, `provider_reserve`), which is all the estimate reads. Every number is what it was. It has no service
    key of its own: it has no second implementation and no other Consumer, so it becomes an internal module of F13
    (`context.compaction`) and moves with it (coordinator ruling 2026-11-12, R1.6).
- `estimate_service.keeps_thread(host, body)`: whether the transport that built the request body keeps the conversation
  (decision.transport capability `thread_history`, looked up by the body's own `transport` field). Both Consumers then add a
  proxy of the retained history to the estimate (`int(history * tokenizer_multiplier)`) and count each reply's raw function-call
  arguments into it, and the cutoff charges every native model turn. It replaces the name tests `body.get("transport") ==
  "codex_app_server"` (`teacher.py` twice, `llm_budget.py` three times) with the same truth values: only the Codex app-server
  keeps the thread; a Responses body has no `transport` field.
- Still importing the Provider module directly (listed with the reason and the PR that removes each in
  `tests/test_context_estimate.py`): the alias `oeh_policy/input_context.py`; `context_controller.py`, `state_context.py`,
  `stmem_events.py` (the projections and the bounded prompt, not the estimate); `reset_policy.py` (F13) and
  `token_attribution.py` (diagnostic counts), which estimate with the same functions under their own switches. Since F7
  the stmem semantic channel asks `estimate_service.default(host).input_estimate` and the object confirmation rounds with
  `memory.spatial_definition.rounded` (the same code, pinned by a test); F7b moved both from perception into memory
  (`memory/stmem_semantic_client.py`, `memory/stmem_confirmation.py`).

### Model Experience

#### What the model sees

Nothing changes. The estimate rewrites no prompt, tool schema or packet field: it is computed from the request body after the
body is built. It decides only, through a budget, whether a call is sent (the input ledger refuses a call whose estimate does
not fit its per-call cap; the cutoff reserves the estimate). Those decisions, the request bodies, the ledgers and the
attribution events are byte-identical to the trunk's (G2, G6).

#### Token effect

Zero added. The estimate is local; it sends nothing to the model.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- Two history counts, one rule: `TeacherBrain._input_history_tokens` (zeroed by the teacher's periodic context reset,
  `context/provider_reconstruction.py`, `context/reset_policy.py` and `context/stage_reset.py`) and
  `BudgetedClient.history_proxy` (zeroed by its `reset_context()`). Both add the same proxy (current input + image estimate +
  the reply's tokens) and both now test the thread through `keeps_thread`; F5 did not merge them (each is zeroed by a different
  path, so merging is not byte-identical by construction).
- Every Consumer estimates with the default estimate. Choosing an estimate by configuration needs a second Provider and a way
  to hand the choice to the cutoff's client, which has no configuration (`wrap(client, ledger, channel, prompt, tool)` is
  `context.budget`'s signature): a definition change.
- `keeps_thread` also decides that the cutoff installs the Codex client's per-turn hooks (`before_model_turn`,
  `model_usage_observer`): today the one transport that keeps the thread is the one that runs native turns inside `create`. A
  transport that keeps a thread without such hooks needs its own decision.transport capability (Python and the Rust
  `transport_table.rs` struct in one PR, lane E).
- `context/reset_policy.py` (F13) still
  calls `input_estimate` directly (`context/reset_capacity.py` no longer does, F6); `context/token_attribution.py` calls `text_tokens` for diagnostics.
- `context/input_context.py` is outside `source_sha256` and the frozen `identity_files` except in planner mode, as it was
  before F5 (protocol open question 4); the Consumers that call it (`teacher.py`, `llm_budget.py`, `input_budget.py`) are
  inside.
- `codex_teacher.py` builds the Codex request body (`"transport": "codex_app_server"`) and is a lane E lock file; untouched.

## context.views.scene_metadata

### Purpose

The model's view of scene metadata: the first Provider of the Service Definition `context.views`
(`oeh_policy.context.views_service`, layer L6, F8). A view is a projection a Consumer applies to data it already holds, named
in the definition's view table; the Consumer asks the host for it by name and puts the result where the packet always carried
it. This row provides both views of the table:

- `scene-frame`, `(frame) -> dict`: a scene frame's model metadata (`frame_id`, `sim_time`, each image's and each missing
  image's public fields `camera frame_id sim_time k size original_size status`, the entity references every image shares or,
  when they differ, per camera). Calibration, hashes and paths stay archived.
- `frames-query`, `(result) -> dict`: a frames query page for the model (every field but the two image lists as given, then
  each image's public fields and its entity references, per image).

Provider module `oeh_policy.context.context_views` (function form, R1.8): `VIEWS`, the listener `views(runtime)` on the
collect event `context/views`, `enabled`, `validate_config`. The projections are its two functions, unchanged;
`oeh_policy.context_views` is the same module object (a compatibility alias, unchanged).

### Configuration

- Row id: `context.views.scene_metadata`; no `config` (a row carrying one is refused before start); `config_schema`
  `registry.NO_CONFIG`.
- Active for every configuration: both views are required, and this row is their one Provider. The row lowers to no key: it
  records the Provider in `plugins.composed`; a configuration without it is byte-identical. A composition that turns the row
  off records nothing and changes nothing (the switch is not a flat key), as `decision.prompt.llm_contract` (E6).
- Its validator runs the definition's composition check (`views_service.check`) for every configuration: a listener of
  `context/views` that is no view Provider, a view claimed by two active rows, or a required view no active row provides is
  refused before start.

### Extension points

- provide: `context.views` (this first view row holds the key; a later view row listens on `context/views` and declares its
  `VIEWS` without providing the key, R3.2, open question 14). inject: none. events: `context/views → views` (collect,
  `(runtime) -> ((view, projection), ...)`, each declared view exactly once). No capabilities.
- The view table (`views_service.VIEWS`: name, signature, required) is the definition's; the order of the rows in the registry
  decides nothing (R6.3). A new view is a new table entry plus the Provider that answers it.
- Consumers:
  - `oeh_policy.context.context_controller.BaseContextController.model_view(name)` →
    `views_service.view(plugins.HOST, runtime, name)`: `scene-frame` for the packet field `stmem_scene_frame`, in
    `add_observation` (every observation with a scene frame) and in `prepare_turn` (a full recovery with a scene frame).
  - Still importing the Provider module directly: `oeh_policy/stmem_runtime.py` (`SpatialWorkerClient.query`,
    `frames-query` for memory_query `frames` and `snapshot` with `include_images`; package root, the runtime's wiring, lane
    G) and the alias `oeh_policy/context_views.py`. `tests/test_context_views_plugin.py` pins exactly these two.

### Model Experience

#### What the model sees

Nothing changes. The same functions project the same metadata into the same packet fields in the same places:
`stmem_scene_frame` in each observation packet and in a full recovery's state package, the frames query replies. The
observation and recovery packets, and the review teacher's whole request bodies on frozen review-stmem compositions (Responses
and Codex, k=4 and k=1, one and three cameras, a recovery whose images went missing), are byte-identical to the trunk's
under one Pillow (G6, `tests/views_matrix.py`; G2). The digests the tests pin read each scene image as its pixels: Pillow
builds encode the same pixels to different PNG bytes (context.scene_images re-encodes them, unchanged by this row).

#### Token effect

Zero. No field is added, removed or reordered.

#### Cache effect

None. The prompt, the tool schema and the packets are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- Where a view's result goes (the packet field `stmem_scene_frame`, its place among the other fields) stays the Consumer's
  until the packet's assembly moves (`decision.packet`, lane G); the definition names the views, not the fields.
- `stmem_runtime.py` (package root) calls `frames_query_model_view` directly: the runtime's stmem wiring moves with lane G,
  and a top-level change would be an identity migration (R7.6). It can ask `views_service.view(plugins.HOST, self.runtime,
  "frames-query")` then.
- The Consumer resolves the view at each packet (a manifest scan, each row's switch, the composition check): no state, nothing
  cached, the same projection every time.
- The other context projections the W1 inventory lists under `context.views` (`state_context`, `image_refs`, `state_refs`,
  `stmem_events`, `response_timing`, `endpoint_feedback`) are not views yet; each moves in its own PR (F12+).
  `memory_context` is the view `spatial-snapshot` since F9 (`context.views.spatial_memory`, below), `scene_images` the view
  `frame-manifest` since F10 (`context.views.scene_images`, below) and `semmem_context` the views `semantic-snapshot` and
  `observation-evidence` since F11 (`context.views.semantic_memory`, below). The first two also have Consumers in the frozen
  `runtime.py` (`:1693`, `:1612`), which stay direct until lane G; the third has none there.
- `memory/spatial_definition.rounded` and `context/input_context.rounded` are still two copies (pinned to one syntax tree by
  `tests/test_memory_spatial_plugin.py`): the scene metadata views round nothing; the copies merge in the PR whose view takes
  over the projections' rounding (`state_context` or `stmem_events`).

## context.views.spatial_memory

### Purpose

The model's view of spatial memory: the second Provider of the Service Definition `context.views`
(`oeh_policy.context.views_service`, layer L6, F9). It provides the view `spatial-snapshot`,
`(snapshot, *, max_entities=12, max_chars=24000, entity_ids=()) -> dict`: a stmem snapshot bounded for the model. The header
(`schema` `oeh.stmem.compact.v1`, `snapshot_time`, `status`, `description_states`, `pending_observations`,
`initial_review_status`, the query `history` hint) and at most `max_entities` entities, the `entity_ids` first, then the
visible ones, the youngest, by id; each entity keeps its public fields only (label to 100, description to 180 characters,
`label_validation` as `valid` and `label`), and the list stops before the first entity that would make the ASCII JSON longer
than `max_chars`; `total_entities` and `omitted_entities` count the rest. Geometry provenance and every other private field
stay in the archive.

Provider module `oeh_policy.context.memory_context` (function form, R1.8): `VIEWS`, the listener `views(runtime)` on the
collect event `context/views`, `enabled`, `validate_config`. The projection is its function `spatial_context`, unchanged;
`oeh_policy.memory_context` and `oeh_policy.memory.memory_context` are the same module object (compatibility aliases,
unchanged).

### Configuration

- Row id: `context.views.spatial_memory`; no `config` (a row carrying one is refused before start); `config_schema`
  `registry.NO_CONFIG`.
- Active for every configuration: the view is required, and this row is its one Provider. The row lowers to no key: it
  records the Provider in `plugins.composed`; a configuration without it is byte-identical. A composition that turns the row
  off records nothing and changes nothing (the switch is not a flat key), as `context.views.scene_metadata`.
- The bounds are the flat keys `stmem.context_max_entities` and `stmem.context_max_chars` (validated by `contracts.py`,
  read by the Consumers through `context.config.stmem_settings`), not row config: without `context_max_entities` no
  Consumer calls the view.
- Its validator runs the definition's composition check (`views_service.check`) for every configuration, as the scene
  metadata row's does: a second active row declaring `spatial-snapshot`, or none, is refused before start.

### Extension points

- provide: none (the scene metadata row holds `context.views`; this row listens on `context/views` and declares its `VIEWS`,
  R3.2, open question 14). inject: none. events: `context/views → views` (collect, `(runtime) -> ((view, projection), ...)`,
  here `(("spatial-snapshot", spatial_context),)`). No capabilities.
- The view's name, signature and what the model may see through it are the definition's (`views_service.VIEWS`); another
  row may answer the view in place of this one (this row off, that row on: one active Provider per view).
- Consumers:
  - `oeh_policy.context.context_controller.BaseContextController.add_legacy_query_reply` → `model_view("spatial-snapshot")`
    (`views_service.view(plugins.HOST, runtime, name)`): a legacy `memory_query` reply carrying a `spatial_context`, under
    a projection (`stmem.context_max_entities` set), replaces the review packet's `spatial_context` with the bounded
    snapshot; the reply itself is unchanged. The view is resolved inside the projection branch, where the import was.
  - Still importing the Provider module directly: `oeh_policy/runtime.py` (the review packet's leading `spatial_context`,
    every packet under `stmem.context_max_entities`; frozen until lane G) and the two aliases.
    `tests/test_memory_context_view_plugin.py` pins exactly these three.

### Model Experience

#### What the model sees

Nothing changes. The same function bounds the same snapshot into the same places: the leading `spatial_context` of every
review packet (`runtime.py`, untouched) and the review packet after a bounded legacy `memory_query` reply (the Consumer). The
projections over 60 snapshot and bound cases, the Consumer's replies (projection off and three bounds, four results, with
and without an image: texts, review packet, result) and four frozen review-stmem compositions (bounds 12 / 24000, 2 / 2000
and 3 / 3000 on Codex, and none; the teacher answers a snapshot query and a current query with an image) are byte-identical
to the trunk's: prompt, tool, every request body and the review packet (G6, `tests/memory_view_matrix.py`; G2).

#### Token effect

Zero. No field is added, removed or reordered.

#### Cache effect

None. The prompt, the tool schema and the packets are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `runtime.py` (frozen) projects every review packet's `spatial_context` by importing `spatial_context` directly
  (`runtime.py:1693`): it is the view's main Consumer and moves with lane G (R7.6 with g1_bench, as a top-level identity
  file). It can ask `views_service.view(plugins.HOST, self, "spatial-snapshot")` then.
- Where the bounded snapshot goes (the review packet's `spatial_context`, first among its fields) stays the Consumers' until
  the packet's assembly moves (`decision.packet`, lane G).
- The Consumer resolves the view at each bounded reply (a manifest scan, each row's switch, the composition check): no state,
  nothing cached.
- The view reads only what the snapshot carries: no `memory.spatial` or `perception` import. The projection rounds nothing,
  so the two `rounded` copies (`memory/spatial_definition.rounded`, `context/input_context.rounded`) stay for the
  `state_context` view.

## context.views.scene_images

### Purpose

The scene images the model is shown: the third Provider of the Service Definition `context.views`
(`oeh_policy.context.views_service`, layer L6, F10). It provides the view `frame-manifest`,
`(manifest, *, output_directory, k=4, limit=3, max_bytes=8388608) -> dict`: Memory's detached current-frame manifest
(`oeh.stmem.frame_manifest.v1`, from `SceneFrames.read_manifest`, metadata and references only) materialized for the model's
input. For the first `limit` cameras (`stmem_frames.CAMERAS` order) it reads each archived original, checks it against its
reference (inside `artifact_root`, sha256, size), converts it to RGB, reduces it by `k` (LANCZOS) and encodes it as PNG,
writes it once to `output_directory/<sha256>.png` and returns it as an `input_image` item under `_image_items` (the pixels the
model sees) beside its metadata, in a frames page (`oeh.stmem.frames.v2`: `images`, `missing_images`, `next_offset`,
`encoded_image_bytes`; it stops before the image that would pass `max_bytes`). A missing original is reported in
`missing_images`, never replaced by another frame; an unsupported manifest, a reference outside the archive or with other
content or size, and an argument out of range are refused (`ValueError`). No perception, no Memory query or mutation.

Provider module `oeh_policy.context.scene_images` (function form, R1.8): `VIEWS`, the listener `views(runtime)` on the
collect event `context/views`, `enabled`, `validate_config`. The projection is its function `materialize_scene_frame`,
unchanged. The module has no compatibility alias (no `oeh_policy/scene_images.py`, no `memory/scene_images.py`).

### Configuration

- Row id: `context.views.scene_images`; no `config` (a row carrying one is refused before start); `config_schema`
  `registry.NO_CONFIG`.
- Active for every configuration: the view is required, and this row is its one Provider. The row lowers to no key: it
  records the Provider in `plugins.composed`; a configuration without it is byte-identical. A composition that turns the row
  off records nothing and changes nothing (the switch is not a flat key), as the other view rows.
- `k` is the flat key `review.teacher.image_downsample_k` (default 4), read by the Consumer, not row config; the archive
  directory (`<output>/teacher/scene-images`) and the camera limit (3) are the Consumer's.
- Its validator runs the definition's composition check (`views_service.check`) for every configuration, as the other view
  rows' do: a second active row declaring `frame-manifest`, or none, is refused before start.

### Extension points

- provide: none (the scene metadata row holds `context.views`; this row listens on `context/views` and declares its `VIEWS`,
  R3.2, open question 14). inject: none. events: `context/views → views` (collect, `(runtime) -> ((view, projection), ...)`,
  here `(("frame-manifest", materialize_scene_frame),)`). No capabilities.
- The view's name, signature and what it may read, write and show are the definition's (`views_service.VIEWS`); another row
  may answer the view in place of this one (this row off, that row on: one active Provider per view).
- Consumers:
  - `oeh_policy.context.context_controller.BaseContextController._scene_images` → `model_view("frame-manifest")`
    (`views_service.view(plugins.HOST, runtime, name)`), resolved after the early return, where the import was: only a turn
    whose Memory scene frame has a snapshot asks the host. It returns the image items, their metadata (which the scene
    metadata view `scene-frame` then projects into `stmem_scene_frame`) and the missing images. Its callers: `add_observation`
    (every observation), `prepare_turn` (a full recovery), and the reset seeds `stage_reset`, `reset_seed`, `reset_policy`
    and `provider_reconstruction` (on a controller). `offline_check.ArchivedContextController` overrides `_scene_images`
    with the archived images and never asks for the view.
  - Still importing the Provider module directly: `oeh_policy/runtime.py` (`_review_wake`, the review wake packet's images
    under stmem; frozen until lane G). `tests/test_scene_images_view_plugin.py` pins it as the one importer.

### Model Experience

#### What the model sees

Nothing changes. The same function materializes the same originals into the same image items, metadata and archive files:
the images of every observation packet and of a full recovery's state package (the Consumer), and of the review wake packet
(`runtime.py`, untouched). Over 12 manifests and 16 argument sets (192 materializations: pages, image items, archive files,
errors), the Consumer under four configurations and eight manifests (`_scene_images`, the packets and images of
`add_observation` with and without images and of a full recovery) and five frozen review-stmem compositions (k 4, 2, 1 and 3,
one to three cameras, RGB, RGBA, grayscale and palette originals, Responses and Codex; the observation, a call, a full
recovery and a recovery whose head image went missing), the prompt, the tool, every request body and every image's pixels
are the trunk's (G6, `tests/scene_images_matrix.py`; G2). Under one Pillow the PNG bytes are the trunk's too. The pinned
digests name each image by its decoded pixels (the fixture original and the k it is the LANCZOS rendition of), not by
Pillow's PNG bytes, which differ between Pillow builds for the same pixels.

#### Token effect

Zero. No field, image or image size changes.

#### Cache effect

None. The prompt, the tool schema, the packets and the images are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `runtime.py` (frozen) materializes the review wake packet's images by importing `materialize_scene_frame` directly
  (`runtime.py:1612`): it moves with lane G (R7.6 with g1_bench, as a top-level identity file) and can ask
  `views_service.view(plugins.HOST, self, "frame-manifest")` then.
- Where the images go (the packet's image items, after its text) and the archive directory, k and camera limit stay the
  Consumers' until the packet's assembly moves (`decision.packet`, lane G).
- The Consumer resolves the view at each turn with a scene frame (a manifest scan, each row's switch, the composition
  check): no state, nothing cached.
- The view writes its renditions into the directory the Consumer names: unlike the other views it has a side effect (the
  archive the context image references resolve against), stated in the definition's table.
- The camera order is memory's constant `stmem_frames.CAMERAS`, imported as before (a constant, not a Memory read; the
  `memory.spatial` definition does not carry it). The time domain now comes from the `memory.clock` definition
  (`clock_service.TIME_DOMAIN`, the same string `memory_time` re-exports), which removes `context/scene_images.py` from the
  memory-time importers `tests/test_memory_clock_plugin.py` lists.
- The view rounds nothing: the two `rounded` copies stay for the `state_context` view.

## context.views.semantic_memory

### Purpose

The model's view of semantic memory (SemMem, the task-tree plan): the fourth Provider of the Service Definition
`context.views` (`oeh_policy.context.views_service`, layer L6, F11). It provides two views.

- `semantic-snapshot`, `(runtime, packet, *, full=False, include_partial=True, evidence=None, fetched=None) -> dict`: the
  state package's `semantic_context`. The policy name (`semmem.policy`, `task-tree` written `hierarchical-policy`), the
  episode id and the decision's evidence slot without its reference times; with a task-tree snapshot (`fetched["semantic"]`,
  Memory's committed state) the tree's planning projection (`memory.facade.semantic_context`: revision, the current node and
  task, the last departure; the partial tree and the event queue when `include_partial` or `full`; the whole tree and its
  queues when `full`) and the current leaf's residence (`context.leaf_dwell`); without one, `oeh.semmem.base.v2` with the
  packet's instruction as the current node. A node's sources and per-action audits stay in the archive.
- `observation-evidence`, `(runtime, packet, *, fetched=None) -> dict`: the decision's evidence slot, from its packet and the
  STMem bundle supplied with it (`fetched["spatial"]`, else the packet's `spatial_context`), not a new measurement or search:
  the references the model may cite (observation id, scene frame id, each entity's evidence; once each, in that order) with
  their times, the latest numeric time, the provision and observation time (the scene frame's, else the packet's), the
  bundle's status, the current leaf of the task-tree snapshot (`owner_node_id`) and whether the slot is later than its last
  departure (`usable_for_departure`).

Provider module `oeh_policy.context.semmem_context` (function form, R1.8): `VIEWS`, the listener `views(runtime)` on the
collect event `context/views`, `enabled`, `validate_config`. The projections are its functions `model_context` and
`evidence_slot`, unchanged; `oeh_policy.semmem_context` and `oeh_policy.memory.semmem_context` are the same module object
(compatibility aliases, unchanged).

### Configuration

- Row id: `context.views.semantic_memory`; no `config` (a row carrying one is refused before start); `config_schema`
  `registry.NO_CONFIG`.
- Active for every configuration: both views are required, and this row is their one Provider. The row lowers to no key: it
  records the Provider in `plugins.composed`; a configuration without it is byte-identical. A composition that turns the row
  off records nothing and changes nothing (the switch is not a flat key), as the other view rows.
- The policy is the flat key `semmem` (`policy`, `max_depth`; validated by `memory.task_tree.validate_config` through
  `contracts.py`), not row config: without `semmem` the controller calls neither view. `full` and `include_partial` are the
  controller's delivery state (recovery, pruning, a restored tree, the delivered revision).
- Its validator runs the definition's composition check (`views_service.check`) for every configuration, as the other view
  rows' do: a second active row declaring either view, or none, is refused before start.

### Extension points

- provide: none (the scene metadata row holds `context.views`; this row listens on `context/views` and declares its `VIEWS`,
  R3.2, open question 14). inject: none. events: `context/views → views` (collect, `(runtime) -> ((view, projection), ...)`,
  here `(("semantic-snapshot", model_context), ("observation-evidence", evidence_slot))`). No capabilities.
- The views' names, signatures and what the model may see through them are the definition's (`views_service.VIEWS`); another
  row may answer them in place of this one (this row off, that row on: one active Provider per view).
- Consumers:
  - `oeh_policy.context.context_controller.BaseContextController.prepare_turn` → `model_view("observation-evidence")` and
    `model_view("semantic-snapshot")` (`views_service.view(plugins.HOST, runtime, name)`), resolved inside the semmem branch
    (the module-level import is gone): the slot it keeps (`evidence`, the teacher's `semmem_evidence`) and the state
    package's `semantic_context`. After the view, the stage-reset seed's `reset_seed.current_plan` still drops retired
    subgoals (the controller's, as before).
  - `oeh_policy.memory.task_tree_runtime.source` → `views_service.view(plugins.HOST, runtime, "observation-evidence")`,
    resolved wherever a runtime is given (where it imported `evidence_slot` through the memory alias), used when no slot is
    given: the provenance of a task-tree update (`memory_routes.task_update`, with the controller's slot) or attempt.
  - No other module imports the Provider; no frozen file does. `tests/test_semmem_context_view_plugin.py` pins the two
    aliases as the only importers.

### Model Experience

#### What the model sees

Nothing changes. The same functions project the same snapshots into the same places: the `semantic_context` of every state
package under semmem, and the evidence slot whose references and times the task tree records with each update. The views
over 2128 cases (eight packets, five spatial bundles, four fetch shapes, eight task-tree states and three tree fragments for
the slot; four policy spellings, four packets, eight tree states and six option sets for the snapshot, and the snapshot
without `fetched`), the controller's `prepare_turn` (two modes, three policy spellings, eight tree states, seven deliveries:
packet texts, the kept slot, events, the prepared delivery), `source` (six runtimes, five packets, three slots) and four
frozen review-stmem compositions with semmem (hierarchical on Responses, on Codex and with input-context bounds, and base;
the model decomposes, prepares, records an event, completes and queries; then a full recovery) are byte-identical to the
trunk's: prompt, tool, every request body, the review packet, the task tree's committed state with each node's source, and
the semmem events (G6, `tests/semmem_view_matrix.py`). The R08 replay (G2) and the ladder's frozen configurations (G1)
run without semmem: they show the paths this row leaves untouched, not the views.

#### Token effect

Zero. No field is added, removed or reordered.

#### Cache effect

None. The prompt, the tool schema and the packets are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- Where the semantic plan goes (the state package's `semantic_context`, after `state_context` and `memory_status`) and the
  stage-reset filtering (`reset_seed.current_plan`) stay the Consumer's until the packet's assembly moves (`decision.packet`,
  lane G).
- `semantic-snapshot` computes its own slot with the module's `evidence_slot` when no `evidence` is given; the controller
  always gives the one it resolved, so a row that replaces only `observation-evidence` reaches the model through the
  controller, not through a direct call of the snapshot without `evidence`.
- Each Consumer resolves the views at each call (a manifest scan, each row's switch, the composition check): no state, nothing
  cached. `source` resolves even when a slot is given, as it imported before.
- The views read only what the packet and Memory's fetched turn carry: no `memory.spatial`, `stmem` or `perception` import.
  They round nothing, so the two `rounded` copies (`memory/spatial_definition.rounded`, `context/input_context.rounded`) stay
  for the `state_context` view.
- The inherited defect `test_semmem_policies.py` marks `xfail` (a completion dated by the packet time, not the delivered
  STMem slot's) is unchanged: that test hands `source` a slot, and where the Consumer gets the view does not touch it.
