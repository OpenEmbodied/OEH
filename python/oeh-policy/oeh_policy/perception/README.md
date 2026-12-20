# oeh_policy.perception plugins

Plugins of L3 (perception) that live in this package. One `## <id>` section per plugin id (docs/plugin-protocol.md R10.3).
`perception.locate` is the service `scene.locate`'s definition layer so far; the per-task locators (D2 to D9) and the pose
provider (D10) follow. `perception.stmem` (F7) provides `scene.memory_evidence`, the stmem worker's evidence spatial memory keeps.
`perception.public_geometry_query` (D11) provides `scene.geometry_query`, planner's cached public geometry query.

## perception.locate

### Purpose

One object's observation between actions: `api.locate(label, cameras, near, crops)` answered from the public observation alone.
Service Definition `oeh_policy.perception.locate_definition` (service key `scene.locate`, the wire literal
`oeh.perception-locate.v1`, the reading fields `pos, yaw, confidence, views, note`, the locator methods `begin` / `finish`, the
mask-source methods `masks` / `image`, and the classes every per-task locator service shares: `LiveMasks`, `ImagesOnly`,
`sam3_candidates`). Provider `oeh_policy.perception.locate` exports those names unchanged and `make(spec)`, the constructor of
the locator provider (`rescue_locate.make`, lazily). The shared classes used to live in `pose_provider`; it re-exports them, so
every old import path returns the same objects. Since D4 the definition also holds the mask source of the services that ask a
SAM3 served elsewhere (`SharedSam3`, `box_mask`, `whole_box`, `png_request`, `_ask`; a copy of `toast_locate_service`'s) and
`look_name`, the saved frame's name; they are the services' helpers, not part of the Provider API (see `perception.locate.garment`;
the block service uses them since D5; the store service, since D6, all but `SharedSam3` and `whole_box`; the fasten service (D7)
asks no SAM3 and uses none of them; the digit readout (D8) has no service of its own: the arrange service serves it; the arrange
service, since D10 (`perception.locate.arrange`), takes `png_request`, `_ask` and the two constants but keeps its own `SharedSam3`
and `box_mask`; the hang service, since D9 (`perception.locate.hang`), takes `box_mask`, `png_request`, `_ask` and the two constants
but keeps its own `SharedSam3`).

Locate runs as a socket service on the node (`oeh_policy.perception.locate_service` and the per-task `*_locate_service.py`).
Skills reach it over RPC, not by import; its wire protocol and bytes are unchanged.

### Configuration

- Row id: `perception.locate`; its config is the flat `review.rescue_skills.locate` block (`provider: perception`, `socket`,
  `prime_label`, `exclude_text`), lowered by `plugins.bundles.SWITCHES` and validated by `rescue_skills`. The row has no
  `config_schema` yet (A2).
- Without the row, behaviour and every identity digest are as before. The row's module changed from `perception.providers`
  to `perception.locate`; `perception.providers.locate_enabled` and `.locate` stay and forward to it.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- A per-task locator service imports `locate_definition` for the shared classes, never `pose_provider`. The allow-list in
  `tests/test_locate_definition_plugin.py` (G4) names each import that remains and the D-PR that removes it.
- `plugins.service(cfg, "scene.locate")` returns the Provider module when the row is composed.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading, identical before and after this module (G6 asserts the same reply for a fixture frame through the old and the
new import paths). The module rewrites no prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `rescue_locate.py` (`PerceptionClient`, `make`, the dev stubs) stays whole: its split is lane G; `make` here only forwards.
- `runtime.py:1717` still imports `rescue_locate.prime_once` (frozen until lane G).
- `review_locate` (pack/unpack and the socket framing) stays a shared helper of every locate service; it moves with D2 to D9.
- `fasten_locate_service` still reaches `ImagesOnly` as `locate_service._ImagesOnly` (the alias), and the protocol, the request
  check, `Episodes`, `plain`, `SECONDS` and the socket frame through `locate_service` and `review_locate`: D7 left the file
  byte-unchanged because exp/precision-fasten-r1d adds the same file (an edit is an add/add conflict there). All of them are the
  definition's objects (pinned in `tests/test_locate_definition_plugin.py`). Once that branch is retired, a D-lane PR switches it
  to the definition, with `ImagesOnly` in place of `core._ImagesOnly` (see `perception.locate.fasten`).
- The per-task services not yet migrated import `locate_service` helpers (`Episodes`, `plain`, `validate_request`, `SECONDS`);
  each D-PR moves its own. `pour_locate` no longer imports `pose_locate` (D3): its Provider hands it the default Locator.
- `pose_locate`, `pose_still` and `pose_compare` stay with the default provider (D10).

## perception.locate.ttt

### Purpose

The play_tic_tac_toe board locator as a Provider of `scene.locate` (D2). `oeh_policy.perception.locate_ttt` exports everything
`perception.locate` exports, plus `TASK` (`play_tic_tac_toe`), `locator()` (`ttt_locate.TttLocator`: the board, its nine cells,
the rings and crosses, from colour and shape on the head image; no SAM3) and `service_module`
(`oeh_policy.perception.ttt_locate_service`). `make(spec)` is the generic client constructor (`locate.make`): the client speaks
the same wire to whichever service listens at the socket.

The shared helpers the service used to import from `locate_service` (`Episodes`, `plain`, `validate_request`, `SECONDS`) and from
`review_locate` (the socket frame: `_send`, `_receive`, `unpack`) now live in the definition (`locate_definition.Episodes`,
`plain`, `validate_request`, `send`, `receive`, `unpack`, ...). `locate_service` and `review_locate` re-export them under the
old names; the wire literal and every byte on the wire are unchanged. `ttt_locate.py` and `ttt_locate_service.py` import no
other locator, no `pose_*` module, no `locate_service` and no `review_locate` (G4 asserts it).

### Configuration

- Row id: `perception.locate.ttt`; no config (`config_schema=registry.NO_CONFIG`: a row that carries one is refused by the host before start). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.ttt}` composes it, and it needs the row `perception.locate` as well, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- The row is appended after `perception.locate` in `registry.BUILTIN`. A service takes one active provider (R3.2, A3): with this row composed,
  `perception.locate.enabled` is false, so `plugins.service(cfg, "scene.locate")` returns this module and the generic row only
  lowers the socket config. Composed alone, the row is refused before start (it needs the generic row's config).
- `locate_definition.check_task_provider(module)` is the check every per-task Provider (D2 to D9) passes.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading. The module rewrites no prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row's `config_schema` is `NO_CONFIG`; its socket is the generic row's (`perception.locate` still has no schema: its config is the flat `rescue_skills.locate` block).
- The task row does not change which service the client talks to: that stays the socket. It records which task's locator
  the socket serves and which Provider module answers `scene.locate`.
- `rescue_locate.py` (`PerceptionClient`, `make`) and `runtime.py:1717` are untouched (lane G).
- `locate_service` (the default service) and the other per-task services still import `locate_service` helpers and `review_locate`
  frames until their D-PR moves them; the definition-layer names are ready for them.

## perception.locate.pour

### Purpose

The pour_liquid_into_cup locator as a Provider of `scene.locate` (D3). `oeh_policy.perception.locate_pour` exports everything
`perception.locate` exports, plus `TASK` (`pour_liquid_into_cup`), `locator()`, `service_module`
(`oeh_policy.perception.pour_locate`), `register()` and `main()`. `make(spec)` is the generic client constructor (`locate.make`).

Pour's locator is the default Locator with two labels added: `PourLocator` reads the bottle and the cup standing on the table
(SAM3's best mask in each camera, the template upright at its resting height, searched in x, y, a mug's yaw and, when `near`
says it was lifted, height), and leaves every other label to the default Locator. So, unlike the ttt row, the Provider is where
pour meets the default provider:

- `pour_locate.py` is the locator's body only. `locator_class(Locator, confidence_of)` builds `PourLocator` on the base class and
  the confidence rule it is given; the module imports no `pose_locate`, no `locate_service` (G4 asserts it; D1's three allow-list
  entries for it are gone).
- `locate_pour.locator()` hands it `pose_locate.Locator` and `pose_locate.confidence_of` and keeps the class; `register()` adds
  `bottle` and `cup` to `pose_library.CLASS_OF` and to the default service's SAM3 prompts (`locate_service.PROMPTS`); `main()`
  runs the default locate service with those labels and `PourLocator`. All three import the default provider only when called,
  so loading the Provider imports neither OpenCV nor SAM3.
- `pour_locate.register`, `pour_locator` and `main` forward to the Provider: `python -m oeh_policy.perception.pour_locate`
  (the service the H100's pour socket runs) and the review-ladder scripts (`pour_fit.py`, `h100_equiv.py`) are unchanged.

### Configuration

- Row id: `perception.locate.pour`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.pour}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.ttt` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the ttt row does. Composing two task rows at once (ttt and pour) is two active providers of one service and is
  refused before start: one socket serves one task's locator.
- The switch and the validator are the definition's shared per-task checks, `locate_definition.task_row_enabled(cfg, row)` and
  `check_task_row(cfg, row)` (D3; the ttt row uses them too).

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading: for synthetic frames through the real service, the reply bytes are the trunk's (G6). The module rewrites no
prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- `locate_pour` imports `pose_locate` and `locate_service` (lazily): pour's service is the default service with two more labels,
  and its locator subclasses the default Locator. Both imports are listed in G4 (`PROVIDER_ALLOWED`) with that reason; they move
  only if the default provider (D10) offers the Locator and the service's label table through the definition.
- `register()` still writes into two module-level tables of the default provider (`CLASS_OF`, `PROMPTS`), as before.
- The row does not change which service the client talks to: that stays the socket (`make_spec.py`'s pour levels name
  `/root/wrs/h100-locate/pour.sock` under the generic row's flat block; no level composes this row).
- `rescue_locate.py` and `runtime.py:1717` are untouched (lane G).

## perception.locate.garment

### Purpose

The fold_clothes garment locator as a Provider of `scene.locate` (D4). `oeh_policy.perception.locate_garment` exports everything
`perception.locate` exports, plus `TASK` (`fold_clothes`), `locator()` (`garment_locate.GarmentLocator`: a SAM3 mask of the
garment on the head image, back-projected onto the cloth plane; per side its reach and cuff, the hem corners, the axes fixed at
the attempt's first sure reading) and `service_module` (`oeh_policy.perception.garment_locate_service`, the command
`python -m oeh_policy.perception.garment_locate_service --socket S --sam3-socket T --looks DIR`). `make(spec)` is the generic
client constructor (`locate.make`).

The garment service asked SAM3 through make_toast's `SharedSam3` (in `toast_locate_service`) and named each saved frame with
stack_blocks' `look_name` (in `block_locate_service`): it imported two other tasks' services. D4 gives the definition both:

- `look_name` moves from `block_locate_service` to the definition; the block service imports it back under the old name.
- `SharedSam3`, with what it calls (`box_mask`, `whole_box`, `png_request`, `_ask`, `BORDER_PX`, `UNLIKE_LAB`), is copied from
  `toast_locate_service` unchanged, except that OpenCV is imported inside `box_mask` and `SharedSam3.masks`, so loading the
  definition or a Provider still needs no OpenCV. It is a copy, not a move: `toast_locate_service.py` stays byte-unchanged,
  because the open make_toast line (`exp/toast-wallx`) edits that very region of the file, and a move would conflict with it
  when develop next syncs into the trunk. Two tests pin the copies to each other: as syntax trees (docstrings included; only the
  lazy `import cv2` and `core.SECONDS` may differ) and by behaviour.

The toast and block services answer byte for byte as before (G6). The review-ladder fold, stack and toast scripts that import
`box_mask`, `_ask`, `png_request` or `SharedSam3` from the toast service are untouched. `garment_locate.py`, `garment_locate_service.py` and `locate_garment.py` now import no other
locator, no `pose_*` module, no `locate_service` and no `review_locate` (G4 asserts it).

### Configuration

- Row id: `perception.locate.garment`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.garment}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.pour` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the ttt and pour rows do; composing it with another task row is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.
- A later SAM3-over-socket service (the block service, D5; toast's own, in the toast D-PR) imports `SharedSam3` and
  `look_name` from the definition.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading: for synthetic frames through the real garment, block and toast services with a SAM3 stand-in, the reply
bytes, the saved frames and the requests sent to SAM3 are the trunk's (G6). The module rewrites no prompt, tool schema or
packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket (no `make_spec.py` level composes this row).
- The definition layer and `toast_locate_service` each hold one `SharedSam3` (with `box_mask`, `whole_box`, `png_request`,
  `_ask` and the two constants). The toast D-PR (the D lane's toast row) must switch the toast service to the definition's and
  delete its own copy; until then `test_the_definitions_sam3_copy_is_the_toast_services_code` goes red if either copy changes
  (for instance a toast-line edit that a develop sync brings in), and the change must be carried into the definition.
- `SharedSam3` keeps make_toast's bread rule (a bread candidate whose box mask fails is kept as its whole box): copied
  unchanged. A task-neutral mask source would take that rule as an argument; not done.
- The toast service builds its own frame name on the trunk (the attempt and step cut to 120 characters, the bug `look_name`
  fixed for the block and garment services); the make_toast line fixes it with its own `look_name` (`exp/toast-wallx`
  c746cc3b2, same code), which the toast D-PR can replace with the definition's.
- `hang_locate_service` takes `box_mask`, `png_request`, `_ask` and the two constants from the definition since D9 but keeps its own
  `SharedSam3`, the definition's code without the bread fallback (see `perception.locate.hang`).
  `arrange_locate_service` takes `png_request`, `_ask` and the two constants from the definition since D10 but keeps its own
  `SharedSam3` and `box_mask`, which differ from the definition's (see `perception.locate.arrange`). `store_locate_service` takes `box_mask`, `png_request`, `_ask` and `look_name` from the definition
  since D6 but keeps its own `SharedSam3`, which picks the mask by label (see `perception.locate.store`).
- `block_locate_service` imported `SharedSam3` from `toast_locate_service` (toast's copy) until D5, which switched it to the
  definition's (see `perception.locate.block`).
- `rescue_locate.py` and `runtime.py:1717` are untouched (lane G).

## perception.locate.block

### Purpose

The stack_blocks block locator as a Provider of `scene.locate` (D5). `oeh_policy.perception.locate_block` exports everything
`perception.locate` exports, plus `TASK` (`stack_blocks`), `locator()` (`block_locate.BlockLocator`: SAM3 boxes for "block" on
the head image, each box's pixels back-projected onto the table and measured across the camera ray; a box of a block's width is
a block, a box where an arm's light cap projects is that arm's) and `service_module`
(`oeh_policy.perception.block_locate_service`, the command
`python -m oeh_policy.perception.block_locate_service --socket S --sam3-socket T --looks DIR`). `make(spec)` is the generic
client constructor (`locate.make`).

The block service took its helpers from three places: `locate_service` (`core`: the protocol, the request check, `Episodes`,
`plain`, `SECONDS`), `review_locate` (the socket frame: `_receive`, `_send`, `unpack`) and make_toast's `toast_locate_service`
(`SharedSam3`). D5 takes all of them from the definition, as D4 did for the garment service: `core` is `locate_definition`, and
`SharedSam3`, `receive`, `send`, `unpack` come from it (`look_name` already did since D4, and keeps its old name
`block_locate_service.look_name`). They are the same objects the old modules gave, except `SharedSam3`: the definition's is the
copy D4 made of toast's, pinned to the same code by a test, so the block service answers as before. `block_locate.py` is
unchanged; `toast_locate_service.py` is untouched (the open make_toast line edits it).

`block_locate.py`, `block_locate_service.py` and `locate_block.py` now import no other locator, no `pose_*` module, no
`locate_service` and no `review_locate` (G4 asserts it).

### Configuration

- Row id: `perception.locate.block`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.block}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.garment` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading: for synthetic frames through the real block, garment and toast services with a SAM3 stand-in, the reply
bytes, the saved frames and the requests sent to SAM3 are the trunk's (G6). The module rewrites no prompt, tool schema or
packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket (`make_spec.py`'s stack levels name
  `/root/wrs/ladder/locate-s/service.sock` under the generic row's flat block; no level composes this row).
- The block service now uses the definition's `SharedSam3`, a copy of `toast_locate_service`'s pinned by
  `test_the_definitions_sam3_copy_is_the_toast_services_code`; the toast D-PR retires toast's copy (see `perception.locate.garment`).
- `SharedSam3` carries make_toast's bread rule; `block_locate.PROMPTS` has no `bread` label, so the rule never applies here.
- The review-ladder stack scripts (`experiments/review-ladder/L3N/stack-s1/`) are untouched.
- `rescue_stack.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G).

## perception.locate.store

### Purpose

The store_laptop_and_headphones locator as a Provider of `scene.locate` (D6). `oeh_policy.perception.locate_store` exports
everything `perception.locate` exports, plus `TASK` (`store_laptop_and_headphones`), `locator()` (`store_locate.StoreLocator`:
the rack from its published outline fitted to the head camera's mask and refined by its wall lines, the slot from a wrist camera's
lines, the laptop and where it is, the headphones, their stand and the stand's post) and `service_module`
(`oeh_policy.perception.store_locate_service`, the command
`python -m oeh_policy.perception.store_locate_service --socket S --sam3-socket T --looks DIR`, or
`CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.store_locate_service --socket S --sam3-checkpoint C`). `make(spec)`
is the generic client constructor (`locate.make`).

The store service took its helpers from two places and kept copies of others: `locate_service` (`core`: the protocol, the request
check, `Episodes`, `plain`, `SECONDS`), `review_locate` (the socket frame: `_receive`, `_send`, `unpack`), and its own copies of
`BORDER_PX`, `UNLIKE_LAB`, `box_mask`, `png_request`, `_ask` and `look_name`. D6 takes all of them from the definition: `core` is
`locate_definition`, and the frame functions and the six helpers come from it under their old names
(`store_locate_service.look_name`, `.box_mask`, `._ask`, `.png_request` stay: `test_store_locate.py` and
`experiments/review-ladder/store/tools/sam3_calib.py` use them). The protocol, the frame and `Episodes` are the same objects the old
modules gave; the six copies were the definition's code (the same syntax trees under D4's two allowed differences, the lazy
`import cv2` and `core.SECONDS` for `SECONDS`; `look_name` with another docstring), so the service answers as before.

`SharedSam3` stays in the service, with `box_unlike`, `box_filled` and `BOX_FILLED`: it picks each candidate's mask by label (the
rack: every pixel unlike the border, `box_unlike`; the post and the headphones: the filled box, `box_filled`; the rest: `box_mask`),
and it has no bread fallback, where the definition's (toast's copy) takes `box_mask` for every label and falls back to the whole box
for `bread`. Apart from that one statement the two classes are the same code
(`test_the_store_sam3_is_the_definitions_code_but_for_the_mask_choice` pins it). `store_locate.py` is unchanged.

`store_locate.py`, `store_locate_service.py` and `locate_store.py` import no other locator, no `pose_*` module, no `locate_service`
and no `review_locate` (G4 asserts it).

### Configuration

- Row id: `perception.locate.store`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.store}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.block` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading: for synthetic store scenes through the real store service (socket mode) with a SAM3 stand-in, every label's
reply bytes and detail, the saved frames and the requests sent to SAM3 are the trunk's, and so are, in process, the helpers through
their old names, the three mask branches of the store's `SharedSam3`, and `answer()` without SAM3 and with a local segmenter (G6).
The module rewrites no prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket (`make_spec.py`'s store levels name
  `/root/wrs/ladder/locate-sl*/service.sock`, one per round's tree, under the generic row's flat block; no level composes this row).
- The store service keeps its own `SharedSam3` (mask by label). After the toast D-PR has switched the toast service to the
  definition's `SharedSam3` and deleted toast's copy, the definition can take a label-to-mask argument (the bread fallback
  becoming one such rule) and the store's variant can merge into it; until then the drift test above goes red if either class
  changes elsewhere than in the mask choice.
- `box_mask` is now the definition's, which `test_the_definitions_sam3_copy_is_the_toast_services_code` pins to toast's copy: a
  toast-line change to `box_mask` carried into the definition would reach the store service too (and the block and garment
  services). `test_store_locate.py` and the store G6 test would show it.
- The `--sam3-checkpoint` mode loads SAM3 (pyrualean's `LocalSam3`) on a GPU: not run in the gates; its `answer()` path with
  `LiveMasks` is covered with a local stand-in segmenter.
- `locate_sl_up.sh` (the review-ladder start script) and `experiments/review-ladder/store/` are untouched; the command is unchanged.
- `rescue_store.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G).

## perception.locate.fasten

### Purpose

The fasten_screws locator as a Provider of `scene.locate` (D7). `oeh_policy.perception.locate_fasten` exports everything
`perception.locate` exports, plus `TASK` (`fasten_screws`), `locator()` (`fasten_locate.FastenLocator`: the bolts and nuts by
colour through one table-plane homography on the head camera, a bolt kept from the attempt's first clear frame; `parts`, every
colour's bolt and nut from the first head frame; `seat_<colour>`, a held nut over its bolt from that arm's wrist camera, and
`lying_<colour>`, a nut lying under a hand, both read by `fasten_wrist`, which the locator imports only for those labels) and
`service_module` (`oeh_policy.perception.fasten_locate_service`, the command
`python -m oeh_policy.perception.fasten_locate_service --socket S`, CPU only: no SAM3, no saved frames). `make(spec)` is the
generic client constructor (`locate.make`).

The fasten service is left byte-unchanged. It imports `locate_service as core` (the protocol, the request check, `Episodes`,
`plain`, `SECONDS`, and `ImagesOnly` under its alias `_ImagesOnly`) and the socket frame from `review_locate` (`_receive`,
`_send`, `unpack`). All of these are re-exports of the definition's objects, so the service answers as one importing the
definition would; `test_the_fasten_service_reaches_only_the_definitions_objects_through_its_old_imports` pins every name it
uses through them. The switch to the definition waits because exp/precision-fasten-r1d (commits on 2026-11-11) adds the same
file: its merge-base with the trunk (`ca04e52ca`) predates the fasten files, so both sides add the file and any edit here is an
add/add conflict there (`branch_conflicts.sh`). `fasten_locate.py` and `fasten_wrist.py` are unchanged.

`fasten_locate.py` and `locate_fasten.py` import no other locator, no `pose_*` module, no `locate_service` and no `review_locate`;
the service's four old imports are listed with their reason in `SERVICE_PENDING` (G4). `fasten_wrist.py` is not in G4's file
table (it is imported lazily): it imports the standard library, OpenCV and numpy only, and a test pins that.

### Configuration

- Row id: `perception.locate.fasten`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.fasten}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.store` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`), whose bytes are the
service's reading: the fasten service is byte-unchanged, and for synthetic head and wrist frames through the real fasten service
every label's reply bytes and detail are the trunk's (G6). The module rewrites no prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket (`make_spec.py`'s fasten levels name
  `/root/wrs/ladder/locate-pf/service.sock` (L3PF and the levels built from it) or `locate-pf2/service.sock` (the WallX round-2
  levels) under the generic row's flat block; no level composes this row).
- `fasten_locate_service.py` still imports `locate_service` and `review_locate` (above). After exp/precision-fasten-r1d is retired
  (no commits for 24 hours and the line closed), a D-lane PR switches it to the definition: `core` becomes `locate_definition`,
  `core._ImagesOnly` becomes `core.ImagesOnly` (the definition has no `_ImagesOnly`), the frame comes from the definition, and
  `SERVICE_PENDING` and the alias line under `perception.locate` go.
- `rescue_fasten.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G). The precision trial helper
  `experiments/precision/fasten_screws/skills/trial_hand.py` loads `fasten_locate.py` and `fasten_wrist.py` by file path; both
  are unchanged.

## perception.locate.digit

### Purpose

arrange_largest_number's digit readout as a Provider of `scene.locate` (D8). `oeh_policy.perception.locate_digit` exports
everything `perception.locate` exports, plus `TASK` (`arrange_largest_number`), `LABEL` (`digit values`, the readout's label),
`locator()`, `readout()` and `service_module`. `make(spec)` is the generic client constructor (`locate.make`).

The readout is two modules. `digit_locate` fits every digit-coloured region of the head image to the published glyph outlines
(`arrange_glyphs.json`), face up and down, and reads the pads as discs: `DigitReader`, which `locator()` returns. `digit_read`
letters those fits on the head image (the image enlarged twice, a red capital over each shape, and under it each shape again in a
tile of its own) and asks a model which digit each letter marks: `readout()` returns that module. Every read is a fresh, ephemeral,
read-only `codex exec` session (`-m gpt-6-astra`, `model_reasoning_effort="xhigh"`, `-i <lettered PNG>`, the fixed prompt
`digit_read.PROMPT`) on one of the service's `--read-accounts` logins under `/root/codex-accounts`. The image is read up to three
times, and a letter gets the digit at least two reads give it.

The readout has no service of its own. The arrange service (`python -m oeh_policy.perception.arrange_locate_service --socket S
--sam3-socket T --looks DIR --read-accounts A,B`) answers the label `digit values` (a request with `judge`). It builds one
`ArrangeLocator` per attempt, whose `reader` is a `DigitReader`, and calls `digit_read.lettered` and `digit_read.read`. So
`service_module` names that service, and the row and the arrange row (`perception.locate.arrange`, D10) both name it. The ownership is split by
file:

- This row's files: `digit_locate.py`, `digit_read.py`, `locate_digit.py`.
- The arrange row's files: `arrange_locate.py`, `arrange_locate_service.py` and the service's own copies of `SharedSam3` and
  `box_mask`.

`tests/test_locate_definition_plugin.py` lists `digit` in `MIGRATED` (its files import no service, no other task's locator and no
part of the default provider) and in `NO_SERVICE_MODULE` (there is no `digit_locate_service.py`). The arrange row (D10) migrated
the arrange service; D8 changed none of the readout's files and not the arrange service either.

`digit_read` is not in G4's file table, so a test walks the readout's whole import closure in the package. At load and lazily, it is
`digit_read`, `digit_locate`, `pose_shape_fit` and `pose_geometry`. None of them is a service, another task's locator or part of
the default provider.

### Configuration

- Row id: `perception.locate.digit`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.digit}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- The readout's logins and image folder are the arrange service's command-line flags (`--read-accounts`, `--read-dir`), not
  configuration: the row does not change them.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.fasten` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row (the arrange row too: the two name one service) is refused
  before start.
- `locator()` is a reader, not a per-attempt locator: it takes the glyphs and the learned colours, so `Episodes` cannot build it
  (the arrange service builds `ArrangeLocator`, which holds one).

### Model Experience

#### What the model sees

Two models are involved. Neither sees a changed byte.

- The decision model (the packets): nothing changes. A reading enters a packet only as a skill's return value
  (`rescue_cell.last_result`; `rescue_arrange` asks `api.locate("digit values", judge=True)`). Its bytes are the arrange service's
  reply, and D8 did not change that service, `digit_read.py` or `digit_locate.py` (D10 changed only where the service imports
  the definition's objects from; the reply bytes are the same, G6 of both PRs). The module rewrites no prompt, tool schema
  or packet field.
- The readout's own model call. This is a **service-internal model call**: the arrange service starts `codex exec` itself, outside
  the decision loop and its packets. The model is given the prompt `digit_read.PROMPT`, the lettered PNG, the model
  `gpt-6-astra` and the effort `xhigh`, in a read-only, ephemeral session with no history. This PR changes no byte of it: the
  prompt, the argv, the image's lettering and tiles, the logins' folder and the voting are in files this PR does not touch. G6
  runs the real arrange service on both trees with a stand-in `codex` on PATH, the process boundary. No real Codex login is
  reached. The stand-in recorded, call by call, the same argv (prompt included), the same `CODEX_HOME` and the same PNG sha256
  on both trees.

#### Token effect

Zero. The readout's call costs what it cost before: one image and the fixed prompt per read, two reads when they agree, three
when they do not. Its usage is summed in the reading's `judge.usage`. It is not counted by `review.llm_token_budget` (unchanged,
see below).

#### Cache effect

None. The decision model's prompt prefix and tool schemas are unchanged; the readout's sessions are ephemeral and unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket. `make_spec.py`'s arrange levels name the
  arrange service's socket under the generic row's flat block (`/root/wrs/ladder/locate-a/service.sock`, and
  `/root/wrs/scratch/arrange-20261102/wallx/locate-wx.sock` for the WallX levels); no level composes this row.
- The arrange service is the arrange row's (`perception.locate.arrange`, D10): since D10 it takes `core` and the frame from the
  definition, not from `locate_service` and `review_locate`, and keeps its own `SharedSam3` (head camera only, one file per look
  written at construction) and `box_mask` (no `int()` on the box, unlike the definition's copy). Both rows name the same
  `service_module`, and the two rows are never active together (R3.2).
- The readout's model call is outside `context.budget`: `review.llm_token_budget` (lane F, `context.budget.llm`) does not count
  `codex exec` sessions the arrange service starts. Whether a perception service's model calls should enter that ledger is not
  decided here.
- `digit_read` reads the logins from the fixed folder `ACCOUNTS_DIR = /root/codex-accounts` (`CODEX_HOME` per login) and never
  refreshes one. A host-level credential seam is not part of this row.
- `rescue_arrange.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G).

## perception.locate.arrange

### Purpose

The arrange_largest_number locator as a Provider of `scene.locate` (D10). `oeh_policy.perception.locate_arrange` exports
everything `perception.locate` exports, plus `TASK` (`arrange_largest_number`), `locator()` (`arrange_locate.ArrangeLocator`: the
digits fitted to their published outlines, face up and down, and the pads as a row of discs, behind the default Locator's calls,
`observe` once per observation and then `locate`; colours are learned at an attempt's first look, from SAM3's masks) and
`service_module` (`oeh_policy.perception.arrange_locate_service`, the command
`python -m oeh_policy.perception.arrange_locate_service --socket S --sam3-socket T --looks DIR [--read-accounts A,B --read-dir R]`
that `python/oeh-eval/ops/campaigns/review-ladder/locate_a_up.sh` starts, or
`CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.arrange_locate_service --socket S --sam3-checkpoint C`). `make(spec)`
is the generic client constructor (`locate.make`).

This row owns `arrange_locate.py` and `arrange_locate_service.py`. The digit readout's row (`perception.locate.digit`, D8) names
the same service: it answers the readout's label `digit values` besides the arrange labels, with the arrange locator's reader
(`ArrangeLocator.reader` is `digit_locate.DigitReader`) and `digit_read`. The two rows are one service and are never active
together (R3.2 refuses the composition before start). The arrange locator imports the readout's reader (`digit_locate`): the one
import of another row's locator that G4 allows, listed with its reason in `ROW_SHARED` in `tests/test_locate_definition_plugin.py`.

The arrange service took its helpers from two places and kept copies of others: `locate_service` (`core`: the protocol, the
request check, `Episodes`, `plain`, `SECONDS`), `review_locate` (the socket frame: `_receive`, `_send`, `unpack`), and its own
copies of `BORDER_PX`, `UNLIKE_LAB`, `png_request`, `_ask`, `box_mask` and `SharedSam3`. D10 takes the first two groups and four of
the copies from the definition: `core` is `locate_definition`, and the frame functions, `BORDER_PX`, `UNLIKE_LAB`, `png_request` and
`_ask` come from it under their old names. The protocol, the frame and `Episodes` are the same objects the old modules gave; the
four copies were the definition's code (the same syntax trees under D4's two allowed differences, the lazy `import cv2` and
`core.SECONDS` for `SECONDS`; `png_request` with another docstring), so the service answers as before.

`SharedSam3` and `box_mask` stay in the service; they differ from the definition's:

- `box_mask` takes the box as given (`r0, c0, r1, c1 = box`); the definition's casts each value to `int`. For integer boxes (what
  sam3_serve sends) the two give the same mask; a box with a float makes this one raise `TypeError` where the definition's
  answers.
- `SharedSam3` reads the head camera only (`masks` returns `[]` for any other camera), writes that frame as `<name>.png` when it is
  built (one first look per attempt) and caches by label; the definition's writes `<name>_<camera>.png` on first use, caches by
  label and camera, and falls back to the whole box for `bread`.

Apart from those differences the shared code is the same (`image`, the SAM3 request and its error check, and the candidate loop
of `masks`); `test_the_arrange_sam3_and_box_mask_are_the_definitions_code_but_for_their_differences` pins it, so a change on either
side outside the differences goes red. `arrange_locate.py` is unchanged.

`arrange_locate.py`, `arrange_locate_service.py` and `locate_arrange.py` import no `pose_*` module of the default provider, no
`locate_service` and no `review_locate`, and no other task's locator but the readout's reader (G4 asserts it).

### Configuration

- Row id: `perception.locate.arrange`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.arrange}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- The SAM3 socket, the looks folder and the readout's logins are the service's command-line flags, not configuration.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.digit` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row, the digit row included, is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.

### Model Experience

#### What the model sees

Two models are involved. Neither sees a changed byte.

- The decision model (the packets): nothing changes. A reading enters a packet only as a skill's return value
  (`rescue_cell.last_result`; `rescue_arrange` asks the arrange labels and `digit values`). Its bytes are the arrange service's
  reply: for synthetic arrange scenes through the real arrange service (with a SAM3 stand-in) every label's reply bytes and
  detail, the saved first looks and the requests sent to SAM3 are the trunk's, and so are, in process, the helpers through their
  old names, the service's own `SharedSam3` and `box_mask`, and `answer()` without SAM3, with a local segmenter and after the
  colours are learned (G6). The module rewrites no prompt, tool schema or packet field.
- The readout's own model call (a **service-internal model call**, see `perception.locate.digit`): the service starts it for
  `digit values`. This row changes none of its bytes; G6 runs the service on both trees with a stand-in `codex` on PATH (no real
  Codex login is reached) and records the same argv, `CODEX_HOME` and PNG sha256 call by call.

#### Token effect

Zero.

#### Cache effect

None. The decision model's prompt prefix and tool schemas are unchanged; the readout's sessions are ephemeral and unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket. `make_spec.py`'s arrange levels name
  `/root/wrs/ladder/locate-a/service.sock` (L3A and the levels built from it) and
  `/root/wrs/scratch/arrange-20261102/wallx/locate-wx.sock` (the WallX levels) under the generic row's flat block; no level
  composes this row.
- The service keeps its own `SharedSam3` and `box_mask` (above). After the toast D-PR has switched the toast service to the
  definition's `SharedSam3` and deleted toast's copy, the definition could take the camera set, the frame's naming and the
  integer cast as arguments and the arrange copies could merge into it; until then the drift test above goes red if either side
  changes outside the documented differences.
- `png_request`, `_ask`, `BORDER_PX` and `UNLIKE_LAB` are now the definition's, which
  `test_the_definitions_sam3_copy_is_the_toast_services_code` pins to toast's copy: a toast-line change to them carried into the
  definition would reach the arrange service too (and the block, garment and store services).
- The `--sam3-checkpoint` mode loads SAM3 (pyrualean's `LocalSam3`) on a GPU: not run in the gates; its `answer()` path with
  `LiveMasks` is covered with a local stand-in segmenter.
- The readout's model call is outside `context.budget` and reads its logins from `/root/codex-accounts` (see
  `perception.locate.digit`).
- `locate_a_up.sh`, `rescue_arrange.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G); the command is unchanged.

## perception.locate.hang

### Purpose

The hang_mugs locator as a Provider of `scene.locate` (D9). `oeh_policy.perception.locate_hang` exports everything
`perception.locate` exports, plus `TASK` (`hang_mugs`), `locator()` (`hang_locate.HangLocator`: the mug tree fitted to the two
published trees' outlines with its six pegs, and each mug fitted upright on the table, hanging at a peg, or read in a hand, behind
the default Locator's calls, `observe` once per observation and then `locate`; the outlines come from `hang_assets.json`) and
`service_module` (`oeh_policy.perception.hang_locate_service`, the command
`python -m oeh_policy.perception.hang_locate_service --socket S --sam3-socket T --looks DIR` that
`python/oeh-eval/ops/campaigns/review-ladder/locate_h_up.sh` starts, CPU only, or
`CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.hang_locate_service --socket S --sam3-checkpoint C`). `make(spec)` is
the generic client constructor (`locate.make`).

This row owns `hang_locate.py`, `hang_assets.json` and `hang_locate_service.py`. Unlike the digit and T locates, the hang service
asks SAM3 at every observation it reads (one request per observation, camera and prompt group) and rebuilds each candidate's mask
from its box (`box_mask`).

The hang service took its helpers from two places and kept copies of others: `locate_service` (`core`: the protocol, the request
check, `Episodes`, `plain`, `SECONDS`), `review_locate` (the socket frame: `_receive`, `_send`, `unpack`), and its own copies of
`BORDER_PX`, `UNLIKE_LAB`, `box_mask`, `png_request`, `_ask` and `SharedSam3`. D9 takes the first two groups and five of the copies
from the definition: `core` is `locate_definition`, and the frame functions, `BORDER_PX`, `UNLIKE_LAB`, `box_mask`, `png_request` and
`_ask` come from it under their old names (`hang_locate_service.box_mask` is the definition's `box_mask`). The protocol, the frame
and `Episodes` are the same objects the old modules gave; the five copies were the definition's code (the same syntax trees,
docstrings included, under D4's two allowed differences, the lazy `import cv2` and `core.SECONDS` for `SECONDS`), so the service
answers as before.

`SharedSam3` stays in the service. It is the definition's code but for one block: the definition keeps a `bread` candidate whose
box mask fails as its whole box (make_toast's rule); the hang copy has no such fallback. No hang label is `bread` (`PROMPTS` has
`mug` and `rack`), so for the hang labels the two give the same requests, masks and saved frames
(`test_the_hang_mask_source_answers_as_the_definitions_for_the_hang_labels`); the hang branches also edit this class (a record of
SAM3's raw boxes and `boxes()`). `test_the_hang_sam3_is_the_definitions_code_but_for_the_bread_fallback` pins it, so a change on
either side outside the fallback goes red.

The switch was made only because a merge probe found it adds no conflict to the open hang branches (`exp/hang-wallx`,
`exp/hang-mugs`, `exp/hang-online` and their origin twins, last commits 11-04 to 11-11; the line is paused, the branches are kept)
or to any branch with commits in the last 72 hours. Removing the now-unused `import base64`, `import json` and `import socket` would
conflict with the hang branches, which add `import hashlib` beside them and use `json`, so those three imports stay. `hang_locate.py`
and `hang_assets.json` are unchanged: the hang branches rewrite the locator (`exp/hang-wallx` +488 lines).

`hang_locate.py`, `hang_locate_service.py` and `locate_hang.py` import no `pose_*` module of the default provider, no
`locate_service`, no `review_locate` and no other task's locator (G4 asserts it). Their whole import closure in the package, lazy
imports included, is the definition, the locator and the shared camera geometry `pose_geometry`, which imports nothing of the
package.

### Configuration

- Row id: `perception.locate.hang`; no config (`config_schema=registry.NO_CONFIG`). Selectable, never on by default: only a
  `plugins.rows` entry `{id: perception.locate.hang}` composes it, and it needs the row `perception.locate`, whose flat
  `review.rescue_skills.locate` block holds the socket (refused before start otherwise). `disabled: true` turns it off.
- The SAM3 socket and the looks folder are the service's command-line flags, not configuration.
- Without the row, behaviour and every identity digest are as before.

### Extension points

- provide: `scene.locate`. inject: none. events: none. capabilities: none.
- Appended after `perception.locate.arrange` in `registry.BUILTIN`. Composed, it takes `scene.locate` over from the generic row
  (R3.2), as the other task rows do; composing it with another task row is refused before start.
- The switch and the validator are the definition's `task_row_enabled(cfg, row)` and `check_task_row(cfg, row)`.

### Model Experience

#### What the model sees

Nothing changes. A reading enters a packet only as a skill's return value (`rescue_cell.last_result`; `rescue_hang` asks `rack`,
`mugs` and `mug`). Its bytes are the hang service's reply: for synthetic hang scenes through the real hang service (with a SAM3
stand-in) every label's reply bytes and detail, the saved frames and the requests sent to SAM3 are the trunk's, and so are, in
process, the helpers through their old names, the service's own `SharedSam3` and `answer()` without SAM3 and with a local
segmenter (G6). The module rewrites no prompt, tool schema or packet field.

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged.

### Known Limitations and Deferred Work

- The row does not change which service the client talks to: that stays the socket. `make_spec.py`'s L3HG level names
  `/root/wrs/ladder/locate-h/service.sock` under the generic row's flat block; no level composes this row.
- The service keeps its own `SharedSam3` (above). After the toast D-PR has switched the toast service to the definition's
  `SharedSam3` and deleted toast's copy, the definition could take the bread fallback as an argument and the hang copy could merge
  into it; until then the drift test above goes red if either side changes outside the fallback. The hang branches' edits to the
  class (the raw boxes, `boxes()`) would then have to be carried into the definition's.
- `box_mask`, `png_request`, `_ask`, `BORDER_PX` and `UNLIKE_LAB` are now the definition's, which
  `test_the_definitions_sam3_copy_is_the_toast_services_code` pins to toast's copy: a toast-line change to them carried into the
  definition would reach the hang service too (and the arrange, block, garment and store services).
- `import base64`, `import json` and `import socket` stay in the service unused until the hang branches are retired or merged; then
  a D-lane PR can drop them.
- The service still names a saved frame by the attempt and step cut to 120 characters (the bug `look_name` fixed for the block and
  garment services); the hang branches fix it with their own `look_name`. Not changed here: the frame names are part of what the
  service writes, and the hang branches edit those lines.
- The `--sam3-checkpoint` mode loads SAM3 (pyrualean's `LocalSam3`) on a GPU: not run in the gates; its `answer()` path with
  `LiveMasks` is covered with a local stand-in segmenter.
- `locate_h_up.sh`, `rescue_hang.py`, `rescue_locate.py` and `runtime.py:1717` are untouched (lane G); the command is unchanged.

## perception.stmem

### Purpose

What spatial memory needs from perception: the L3 half of the cut through the L3<->L6 stmem ring (W1 inventory §5-5; the L6 half
is `memory.spatial`). Service Definition `oeh_policy.perception.memory_evidence_definition` (service key
`scene.memory_evidence`): `GEOMETRY_UNAVAILABLE` (the reason memory admits a `geometry_unavailable` batch by; it is
`perception.errors.MetricScaleUnavailable.code`), the switch both rows follow (`MODES`, `stmem_on`), the locked API and the
registry functions, and since F7b `MemoryLLMContractError` (the worker refuses a request that carries `llm_request` with it, and
memory's LLM contract raises the very class, which `memory.spatial_definition` re-exports). It imports nothing of the package.
Provider `oeh_policy.perception.stmem_evidence` re-exports the box geometry of `stmem_geometry` unchanged (`rotation`,
`align_box`, `angular_velocity`). `memory/stmem.py` applies it through
`memory_evidence_definition.default(plugins.HOST)`, and `memory/spatial_service.py` takes the reason from the definition; memory
imports no perception module. The worker (DA3 + SAM3, `stmem_perception`), its process and its batches are unchanged.

### Configuration

- Row id: `perception.stmem`, kind `perception`; no `config` (refused); `config_schema` `registry.NO_CONFIG`.
- Active exactly when stmem runs (mode `review-stmem` or `planner`); it lowers to no flat key.
- Refused before start: the row disabled while stmem runs, the row composed while stmem does not run, and, while stmem runs, a
  registry with no `memory.spatial` row, a Provider off its locked API or mixing the class form (`EVIDENCE`, R1.8), or a second
  active Provider of `scene.memory_evidence` (R3.2).
- Without the row, behaviour and every identity digest of a stmem configuration are the same as before.

### Extension points

- provide: `scene.memory_evidence`. inject: none. events: none. capabilities: none.
- Another evidence source (other segmenters, other depth) is another Provider module exporting the same box geometry and
  another row; spatial memory applies whichever is active to the boxes it tracks.

### Model Experience

#### What the model sees

None, as the plugin rewrites no prompt, tool schema or packet field. The evidence memory tracks, and so the spatial context the
model reads, is computed by the same functions (G6, cross-tree, with stub DA3 and SAM3).

#### Token effect

Zero.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- F7b moved the memory-side model-call helpers out of perception, code unchanged: `ObservationReviews` and
  `EntityDescriptions` (the whole modules `stmem_confirmation`, `stmem_semantics`, now in `memory/`; their perception paths are
  `sys.modules` alias shells that hold no code) and `SemanticClient` (from `stmem_perception.py` to
  `memory/stmem_semantic_client.py`; the worker stays here). No perception module imports an L6 module or definition any more
  (`tests/test_memory_stmem_helpers.py` scans the whole package, lazy imports included). `SemanticClient` still imports
  `teacher` and `codex_teacher` and dispatches on `cfg["api"]` (lane E, decision.transport), now from memory.
- `stmem_crossview.py` (perception) and `stmem_runtime.py` (package root: the runtime's wiring that starts the worker and
  builds the memory service) import `stmem_geometry` directly; neither is a memory module, so the cut stands. The runtime
  wiring moves with lane G.
- The rows have no registrations of their own to undo (G7, in `tests/test_memory_spatial_plugin.py`).

## perception.public_geometry_query

### Purpose

Planner mode's cached public geometry query (`query_geometry`): for one to four ORIGINAL RGB pixels on named public cameras, the
predicted surface point under each pixel from the cached depth of the current observation, its local spread and its projection
into the other cameras. CPU only: no model call, no motion, no memory write. Service Definition
`oeh_policy.perception.geometry_query_definition` (service key `scene.geometry_query`): the row id, the locked API
(`query_schema`, `query_geometry`; lifecycle `enabled`, `validate_config`, `validate_row`), the reserved class entry and the
registry functions (`default(host)`, `offered(host, cfg)`); it imports nothing of the package. Provider
`oeh_policy.perception.public_geometry_query`, its query code unchanged. The three Consumers in context (L6) import the
definition and take the Provider through the host, inside the same functions that imported the module before (D11): the tool
(`context/action_contract.py`, the action variant), the prompt (`context/context_controller.py`, the geometry section of
`llm_interaction_contract.md`, whose wording stays the prompt's) and the call (`context/action_executor.py`). Before D11 these
were the module graph's three R1.4 findings "L6 imports an L3 module that is not a Service Definition" (A6, #158).

### Configuration

- Row id: `perception.public_geometry_query`, kind `perception`; no `config` (refused); `config_schema` `registry.NO_CONFIG`.
- The switch is the flat key `review.query_geometry` (boolean, default off; RoboDojo planner with stmem only, as
  `validate_config` has always required). The row is active exactly when it is true and lowers to no flat key;
  `plugins.composed` records a composed row.
- Refused before start: the row composed while `review.query_geometry` is not true, the row disabled while it is true (the row's
  validator `validate_row`, on the configuration as given); with the key true, a registry without the row or a Provider off its
  locked API or mixing the class form (`GEOMETRY_QUERY`, R1.8) (`validate_config`, at its old place in
  `contracts.validate_config`, after the key's own checks); a second active Provider of `scene.geometry_query` (R3.2).
- Without the row, behaviour, error classes and texts, and every identity digest are the same as before. `enabled` now
  answers any configuration (an absent or malformed review block is off), since the host asks every row's switch; for a
  mapping with a mapping or no review block it is the same predicate.

### Extension points

- provide: `scene.geometry_query`. inject: none. events: none. capabilities: none.
- Another geometry source (another depth model, a calibrated stereo pair) is another Provider module exporting the locked API,
  under another row; until a second Provider exists the definition names one row (R1.6), and `default(host)` returns it.

### Model Experience

#### What the model sees

Unchanged bytes. With `review.query_geometry` true: one more action variant in the tool (`kind: query_geometry`, the schema
`query_schema()` returns), the geometry section in planner's prompt, and after a query the reply `geometry_query_response` in
the next request. With it false or absent: none of these. D11 changes where the Consumers find the Provider, not what it
returns (G6, cross-tree: the tool.schema matrix, prompt and tool over the stub runtimes, frozen planner compositions with and
without the row, the configuration refusals, and a staged-reset episode's dispatch, reply and request bodies with the query on
and off).

#### Token effect

Zero change. With the query on, the prompt section is about 340 o200k tokens and the action schema about 300, as before.

#### Cache effect

None. The prompt prefix and the tool schemas are the same bytes, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- Two package-root modules still import the Provider directly: `contracts.validate_config` (`validate_config`, among the
  review validators) and `stmem_runtime.SpatialWorkerClient` (`enabled`, `GeometryStore`: the cache the worker's frames
  publish into). Package-root modules have no layer, so these are not R1.4 findings; moving them through the definition is
  lane G's (`contracts.py` is a frozen identity file, R7.6, and g1_bench applies).
- The action kind (`query_geometry`) and the reply key (`geometry_query_response`) are still literals in the action executor;
  they are the model's vocabulary and move with `decision.packet` / the Consumer, not with this definition.
- The row has no registrations of its own to undo (G7, in `tests/test_geometry_query_plugin.py`).
