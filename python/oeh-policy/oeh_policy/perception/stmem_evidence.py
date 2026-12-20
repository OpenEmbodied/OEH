"""Provider of the Service Definition `scene.memory_evidence` (oeh_policy.perception.memory_evidence_definition), row
`perception.stmem`: the box evidence of the stmem perception worker (DA3 + SAM3, perception.stmem_perception).

Function form (docs/plugin-protocol.md R1.8). It re-exports the box geometry of perception.stmem_geometry unchanged
(`rotation`, `align_box`, `angular_velocity`), so memory, which reaches them through the host, applies the very functions the
worker's geometry module defines. The worker, its process and its batches are unchanged; stmem_runtime still starts it as
before.

The switch is the flat key: the row is active exactly when stmem runs (mode review-stmem or planner, stmem_on). It lowers to
no key: a composition that names it records it in `plugins.composed`; one that names it while stmem does not run, or disables
it while stmem runs (spatial memory would track no evidence), is refused before start, and so is a registry with no row for
the memory that keeps the evidence (memory.spatial).
"""
from .memory_evidence_definition import ROW, SERVICE, STORE, default, stmem_on
from .stmem_geometry import align_box, angular_velocity, rotation

__all__ = ["rotation", "align_box", "angular_velocity", "enabled", "validate_config"]


def _row(cfg):
    spec = cfg.get("plugins") if isinstance(cfg, dict) else None
    rows = [row for row in (spec.get("rows", []) if isinstance(spec, dict) else []) if isinstance(row, dict) and row.get("id") == ROW]
    return rows[-1] if rows else None


def enabled(cfg) -> bool:
    """stmem runs: the worker measures the evidence spatial memory tracks."""
    return stmem_on(cfg)


def validate_config(cfg):
    """A composed row needs stmem to run; a disabled row would leave spatial memory without its evidence while stmem runs.
    While stmem runs, the registry's evidence row must honour the definition and some row must provide memory.spatial."""
    row, on = _row(cfg), stmem_on(cfg)
    if row is not None and row.get("disabled") and on:
        raise ValueError(f"plugin {ROW} provides {SERVICE}, which stmem needs in mode {cfg['mode']}: a composition cannot leave "
                         f"it without its Provider; drop the disabled row")
    if row is not None and not row.get("disabled") and not on:
        raise ValueError(f"plugin {ROW} records the stmem worker's evidence, but stmem does not run (mode {cfg.get('mode')!r}): "
                         f"run mode review-stmem or planner, or drop the row")
    if on:
        from .. import plugins
        try:
            default(plugins.HOST)
        except LookupError as error:
            raise ValueError(f"stmem runs in mode {cfg['mode']}: {error}") from None
        if not any(row.id == STORE for row in plugins.HOST.providers(STORE)):
            raise ValueError(f"stmem runs in mode {cfg['mode']}, but no plugin {STORE} provides {STORE}, the memory that "
                             f"keeps {SERVICE}")
