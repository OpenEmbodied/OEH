"""Service Definition `context.views`: the model views of context, the projections that turn what memory and the runtime
hold into what a decision packet shows the model.

Owns the service key, the collect event the views answer (EVENT, `context/views` of oeh_policy.plugins.EVENTS), the view
table (each view's name, the signature its projection has, whether a composition must provide it) and the composition check
that refuses an ambiguous or incomplete set of views before start (docs/plugin-protocol.md R1.1, R6.1-R6.4). It holds no
projection.

A view is a function a Consumer applies to data it already holds, named by the table: the Consumer asks the host for the
view (view(host, runtime, name), which is resolve(host, runtime.cfg, host.collect(runtime.cfg, EVENT, runtime))[name]) and
puts what it returns where the packet always carried it. Which function answers a name is a Provider's; the name, the
signature and what the model may see through it are this definition's. Where the result goes (the packet field, its place
among the other fields) stays the Consumer's until the packet's assembly moves (decision.packet, lane G).

The Consumers today:
  oeh_policy.context.context_controller.BaseContextController
      `scene-frame`, the packet field stmem_scene_frame: add_observation (every observation with a scene frame) and
      prepare_turn (a full recovery with a scene frame)
      `spatial-snapshot`, the review packet's spatial_context: add_legacy_query_reply (a memory_query reply carrying a
      spatial_context, when stmem.context_max_entities bounds the projection)
      `frame-manifest`, the images of the packet: _scene_images (a turn whose Memory scene frame has a snapshot), which
      add_observation (every observation), prepare_turn (a full recovery) and the reset seeds (stage_reset, reset_seed,
      reset_policy, provider_reconstruction) call
      `observation-evidence` and `semantic-snapshot`, the evidence slot it keeps (BaseContextController.evidence, the
      teacher's semmem_evidence) and the state package's semantic_context: prepare_turn (every call under semmem)
  oeh_policy.memory.task_tree_runtime.source
      `observation-evidence`: the provenance of a task-tree update or attempt (evidence time, available references, their
      times, the owner leaf) when it is given a runtime; it computes the slot when no delivered one is given
  oeh_policy.stmem_runtime.SpatialWorkerClient.query
      `frames-query`: the memory_query reply of operation frames, and `scene_frames` of a snapshot with include_images. It
      still imports the Provider module directly: stmem_runtime.py (package root) is the runtime's wiring, which moves with
      lane G (tests/test_context_views_plugin.py pins it and the root alias oeh_policy/context_views.py as the importers)
  oeh_policy.runtime.Runtime (the review packet)
      `spatial-snapshot`: every review packet's spatial_context under stmem.context_max_entities. It still imports the
      Provider module directly: runtime.py is frozen until lane G (tests/test_memory_context_view_plugin.py pins it and the
      aliases oeh_policy/memory_context.py and oeh_policy/memory/memory_context.py as the importers)
      `frame-manifest`: the images of the review wake packet (_review_wake, every wake under stmem). It still imports the
      Provider module directly, for the same reason (tests/test_scene_images_view_plugin.py pins it as the one importer)

A view Provider (function form, R1.8) is a module a manifest row lists under `on={EVENT: <function>}`, exporting PROVIDER_API:
  VIEWS                       the view names (of VIEWS) it provides, a non-empty tuple without repeats
  <the row's EVENT listener>  (runtime) -> ((view, projection), ...): each of its VIEWS exactly once, with a callable that
                              has the view's signature
plus the row's switch and validator. A module that also exports CLASS_ENTRY mixes the two forms and is refused (R1.8, G5).

Who provides the key: the first view row (context.views.scene_metadata, F8) provides SERVICE. A later view row listens on
EVENT and declares VIEWS without providing SERVICE (a service takes one active Provider, R3.2; whether such contributors share
a key is the protocol's open question 14), as decision.prompt's and tool.schema's later rows do.

Before start (check: every view row's validator runs it, and so does resolve): every listener of EVENT exports PROVIDER_API,
every view it declares is in the table, no view is declared by two active rows, and every required view is declared by an
active row. At resolve, each active row answers exactly the views it declares, each once and with a callable.

This module imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST).
"""
from __future__ import annotations

from collections import namedtuple
from collections.abc import Sequence

SERVICE = "context.views"
ROW_PREFIX = SERVICE + "."
EVENT = "context/views"  # collect: (runtime) -> ((view, projection), ...)

View = namedtuple("View", "name signature required")
# Required: a composition with no active row declaring the view is refused (its Consumer would have nothing to call).
VIEWS = (
    # A scene frame's model metadata: frame_id and sim_time, each image's and each missing image's public fields (camera,
    # frame_id, sim_time, k, size, original_size, status), the entity references every image shares (or, when they differ,
    # per camera). Never calibration, hashes or paths; never changes its argument.
    View("scene-frame", "(frame) -> dict", True),
    # A frames query page for the model: every field but images and missing_images as given, then each image's public fields
    # and its entity references, per image (historical pages hold several times per camera). Never changes its argument.
    View("frames-query", "(result) -> dict", True),
    # A spatial memory (stmem) snapshot for the model, bounded: the header (snapshot_time, status, description_states,
    # pending_observations, initial_review_status) and at most max_entities entities, the entity_ids first, then the visible
    # ones, the youngest, by id, each with its public fields only (label to 100, description to 180 characters); it stops
    # before the first entity that would make the ASCII JSON longer than max_chars; total_entities and omitted_entities
    # count them. Never geometry provenance or other private fields; never changes its argument.
    View("spatial-snapshot", "(snapshot, *, max_entities=12, max_chars=24000, entity_ids=()) -> dict", True),
    # The current scene frame's images for the model's input, from a detached frame manifest (oeh.stmem.frame_manifest.v1):
    # the first `limit` cameras' archived originals, each checked against its reference (inside artifact_root, sha256,
    # size), converted to RGB, reduced by k (LANCZOS) and encoded as PNG; each written to output_directory/<sha256>.png (the
    # caller's archive) and returned as an input_image item under _image_items (the pixels the model sees) beside its
    # metadata (camera, frame_id, sim_time, time_domain, k, size, original_size, calibration, entity_state_refs, hashes,
    # artifact) in a frames page (status, missing_images, offsets, encoded_image_bytes; it stops at max_bytes of encoded
    # images). A missing original is reported missing, never substituted; an unsupported manifest, a reference outside the
    # archive or one whose content or size differs, and an argument outside its range are refused (ValueError). It reads
    # only the originals the manifest names: no perception, no Memory query or mutation; never changes its argument.
    View("frame-manifest", "(manifest, *, output_directory, k=4, limit=3, max_bytes=8388608) -> dict", True),
    # The semantic plan (SemMem) for the model, from the decision's packet and Memory's fetched turn: the policy name
    # (semmem.policy, task-tree written hierarchical-policy), the episode id and the decision's evidence slot (`evidence`, else
    # the slot of packet and fetched) without its reference times; with a task-tree snapshot (fetched["semantic"]) the tree's
    # planning projection (revision, the current node and task, the last departure; the partial tree and the event queue
    # when include_partial or full; the whole tree and its queues when full) and the current leaf's residence; without one,
    # the base schema with the packet's instruction as the current node. Never a node's sources or per-action audits; never
    # changes its arguments.
    View("semantic-snapshot", "(runtime, packet, *, full=False, include_partial=True, evidence=None, fetched=None) -> dict",
         True),
    # The evidence slot of one decision, from its packet and the STMem bundle supplied with it (fetched["spatial"], else the
    # packet's spatial_context), not a new measurement or search: the references the model may cite (the observation id,
    # the scene frame id, each entity's evidence, once each, in that order) and each one's time, the latest numeric time
    # (measurement_time), the scene frame's time else the packet's (provided_at, observation_time_s), the bundle's status, the
    # current leaf of a task-tree snapshot (fetched["semantic"]) and whether the slot is later than its last departure. Reads
    # no Memory; never changes its arguments.
    View("observation-evidence", "(runtime, packet, *, fetched=None) -> dict", True),
)
VIEW_NAMES = tuple(view.name for view in VIEWS)

PROVIDER_API = ("VIEWS",)  # and the function the row names under `on[EVENT]`
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "VIEW"  # reserved: this definition takes the function form only


def _check_table():
    if len(set(VIEW_NAMES)) != len(VIEW_NAMES):
        raise ValueError(f"{SERVICE}: a view name is declared twice in VIEWS")
    for view in VIEWS:
        if not (isinstance(view.name, str) and view.name and isinstance(view.signature, str) and view.signature
                and type(view.required) is bool):
            raise ValueError(f"{SERVICE}: malformed view {view!r}")


_check_table()


def listeners(host) -> list:
    """Every row that listens on EVENT, in registry order (the host's dispatch order). Manifest data only."""
    return [row for row in host.plugins() if EVENT in row.on]


def check_provider(module, row):
    """Refuse a view row whose module lacks PROVIDER_API or the listener its row names, declares a view outside the table or
    twice, or also exports the class form (before start, not at the first packet)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in PROVIDER_API if not hasattr(module, key)]
    listener = row.on[EVENT]
    if not callable(getattr(module, listener, None)):
        missing.append(listener)
    if missing:
        raise ValueError(f"plugin {row.id} listens on {EVENT} but {label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a view class ({CLASS_ENTRY}) and the function form; a view Provider exports "
                         f"one form")
    views = module.VIEWS
    if not isinstance(views, tuple) or not views or any(not isinstance(name, str) for name in views):
        raise ValueError(f"plugin {row.id}: VIEWS is a non-empty tuple of view names, not {views!r}")
    unknown = [name for name in views if name not in VIEW_NAMES]
    if unknown:
        raise ValueError(f"plugin {row.id} declares views {unknown} that {SERVICE} does not define; its views are "
                         f"{list(VIEW_NAMES)}")
    if len(set(views)) != len(views):
        raise ValueError(f"plugin {row.id} declares a view twice: {list(views)}")
    return module


def active(host, cfg) -> list:
    """The view rows active for `cfg` (their switch is on), in the host's dispatch order: the rows whose answers
    host.collect(cfg, EVENT, ...) returns, one answer each, in this order."""
    return [row for row in listeners(host) if host.attr(row, row.enabled)(cfg)]


def owners(host, rows) -> dict:
    """View name -> the ids of the rows (active view rows) declaring it, for every view one of them declares."""
    found = {}
    for row in rows:
        for name in check_provider(host.module(row), row).VIEWS:
            found.setdefault(name, []).append(row.id)
    return found


def check(host, cfg) -> list:
    """Refuse a composition whose views would be ambiguous or incomplete: a listener that is no view Provider, a view claimed
    by two active rows, a required view no active row provides. Returns the active view rows (active())."""
    rows = active(host, cfg)
    claimed = owners(host, rows)
    for name in VIEW_NAMES:
        ids = claimed.get(name, [])
        if len(ids) > 1:
            raise ValueError(f"{SERVICE}: view {name} is claimed by {len(ids)} active providers {ids}; a view takes one "
                             f"active provider")
    missing = [view.name for view in VIEWS if view.required and view.name not in claimed]
    if missing:
        raise ValueError(f"{SERVICE}: no active provider provides the required views {missing}")
    return rows


def _pairs(row, answer, declared):
    if not isinstance(answer, Sequence) or isinstance(answer, (str, bytes)):
        raise ValueError(f"plugin {row.id}: {EVENT} answers a sequence of (view, projection) pairs, not "
                         f"{type(answer).__name__}")
    for pair in answer:
        if not (isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) == 2):
            raise ValueError(f"plugin {row.id}: {EVENT} answers (view, projection) pairs, not {pair!r}")
        name, projection = pair
        if name not in declared:
            raise ValueError(f"plugin {row.id} answered view {name!r}, which it does not declare ({list(declared)})")
        if not callable(projection):
            raise ValueError(f"plugin {row.id}: the projection of view {name} is callable, not {type(projection).__name__}")
        yield name, projection


def resolve(host, cfg, answers) -> dict:
    """View name -> projection: `answers` (host.collect(cfg, EVENT, runtime)) checked against the active rows, each row
    answering exactly the views it declares. Checks the composition first (check)."""
    rows = check(host, cfg)
    answers = list(answers)
    if len(answers) != len(rows):
        raise ValueError(f"{EVENT}: {len(answers)} answers for {len(rows)} active view providers {[row.id for row in rows]}")
    found = {}
    for row, answer in zip(rows, answers):
        declared = host.module(row).VIEWS
        answered = []
        for name, projection in _pairs(row, answer, declared):
            if name in found:
                raise ValueError(f"{SERVICE}: view {name} answered twice (by {found[name][0]} and {row.id})")
            found[name] = (row.id, projection)
            answered.append(name)
        unanswered = [name for name in declared if name not in answered]
        if unanswered:
            raise ValueError(f"plugin {row.id} declares views {unanswered} but did not answer them")
    return {name: projection for name, (_, projection) in found.items()}


def view(host, runtime, name):
    """The projection of the view `name` for this runtime: what the active row providing it answers on EVENT."""
    if name not in VIEW_NAMES:
        raise ValueError(f"{SERVICE} defines no view {name!r}; its views are {list(VIEW_NAMES)}")
    found = resolve(host, runtime.cfg, host.collect(runtime.cfg, EVENT, runtime))
    if name not in found:
        raise LookupError(f"{SERVICE}: no active provider provides the view {name}")
    return found[name]
