"""Service Definition `scene.memory_evidence` (L3): what spatial memory needs from perception.

The stmem perception worker (perception.stmem_perception: DA3 + SAM3 on one camera, in a process of its own) measures the
visible surface of each object as a metric box and hands the runtime one observation batch per sample; spatial memory
(memory.stmem, behind memory.spatial_service) admits each batch and tracks the boxes. Before F7, memory imported the worker's
geometry module (memory/stmem.py) and its error class (memory/spatial_service.py) while perception imported memory's modules:
the L3<->L6 stmem ring (W1 inventory §5-5). This definition is the L3 half of the cut; memory.spatial
(oeh_policy.memory.spatial_definition, L6) is the other. Memory imports this definition and reaches the Provider through the
host; it imports no perception module.

This module owns the service key, the vocabulary memory checks a batch against, the switch both rows of the cut follow, the
API a Provider exports and the registry functions. It imports nothing of the package (the worker's own process imports
perception.errors, which takes GEOMETRY_UNAVAILABLE from here):

  GEOMETRY_UNAVAILABLE  the reason of a batch whose metric scale was rejected (status geometry_unavailable); it is
                        perception.errors.MetricScaleUnavailable.code, and memory.spatial_service admits such a batch only
                        with this reason
  MODES, stmem_on(cfg)  stmem runs in the policy modes review-stmem and planner (contracts.validate_config validates the stmem
                        block there and runtime.Runtime starts the worker and the memory there); both rows are active exactly
                        then
  MemoryLLMContractError
                        the error of a request for a model call that memory's LLM contract does not allow. The worker raises
                        it for a request that carries `llm_request` (it accepts observe and close only); memory's contract
                        (memory.spatial: authorize, ask) raises the very class, which memory.spatial_definition re-exports.
                        It lives in this definition, the lower layer of the two, so that neither layer imports upward (R1.4,
                        F7b); before F7b the worker imported it from memory.spatial_definition

A Provider is the function form of docs/plugin-protocol.md R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and
PROVIDER_API, the box geometry of the evidence. A box is the convention of the perception that measured it (box-local axes in
the named world frame, any of the 24 equivalent axis/sign frames), so memory applies the Provider's geometry to every box it
tracks:
  rotation(value) -> the 3x3 rotation as a float array; ValueError unless it is a finite proper SO(3) matrix
  align_box(R, dimensions, reference) -> (R', dimensions', q): the equivalent box frame closest to `reference`
  angular_velocity(previous, current, dt) -> the angular velocity (rad/s, world frame) between two box rotations
A module that also exports CLASS_ENTRY (an evidence class) mixes the two forms and is refused (R1.8, G5).

The registry: the rows that provide SERVICE in oeh_policy.plugins.registry, read from manifest data. One exists, ROW
(perception.stmem, module perception.stmem_evidence); default(host) is its checked module. A Consumer passes the host
(oeh_policy.plugins.HOST).
"""
from __future__ import annotations

SERVICE = "scene.memory_evidence"
ROW = "perception.stmem"  # the default (and only) Provider: the DA3 + SAM3 worker's evidence
STORE = "memory.spatial"  # the service that keeps this evidence (L6) and the id of its row; named here, never imported

GEOMETRY_UNAVAILABLE = "multiview_metric_scale_inconsistent"
MODES = frozenset({"review-stmem", "planner"})


class MemoryLLMContractError(ValueError):pass


PROVIDER_API = ("rotation", "align_box", "angular_velocity")
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "EVIDENCE"  # reserved: this definition takes the function form only


def stmem_on(cfg) -> bool:
    """Whether the policy configuration `cfg` runs stmem (the worker and spatial memory): its mode is one of MODES."""
    return isinstance(cfg, dict) and cfg.get("mode") in MODES


def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API or also exports the class form (before start, not at the
    first box)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both an evidence class ({CLASS_ENTRY}) and the function form; an evidence module "
                         f"exports one form")
    return module


def registered(host) -> list:
    """The manifests of every row that provides SERVICE, in registry order. Manifest data only: nothing is imported."""
    return list(host.providers(SERVICE))


def default(host):
    """The checked Provider module of the row ROW, the evidence memory tracks. LookupError when the registry has no such row."""
    for row in registered(host):
        if row.id == ROW:
            return check_provider(host.module(row))
    raise LookupError(f"no {SERVICE} provider {ROW}: the registry has no row for the stmem evidence")
