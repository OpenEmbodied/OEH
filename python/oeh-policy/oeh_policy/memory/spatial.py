"""Provider of the Service Definition `memory.spatial` (oeh_policy.memory.spatial_definition), row `memory.spatial`: what
perception's stmem code asks of spatial memory.

Function form (docs/plugin-protocol.md R1.8). It re-exports, unchanged, the completeness wording (memory.stmem_completeness)
and the preview a model call is given for one observation (memory.stmem_images), so a Consumer that asks the host for the
service gets the very objects the direct imports gave. The memory LLM contract and the rounding are the definition's own.

The switch is the flat key: the row is active exactly when stmem runs (mode review-stmem or planner). It injects the evidence
it keeps (scene.memory_evidence): the host refuses before start a configuration in which this row is active and no row
provides the evidence. It lowers to no key: a composition that names it records it in `plugins.composed`; one that names it
while stmem does not run, or disables it while stmem runs, is refused before start.
"""
from ..perception import memory_evidence_definition as evidence
from .spatial_definition import ROW, SERVICE, default
from .stmem_completeness import COMPLETENESS_PROMPT
from .stmem_images import semantic_object_input

__all__ = ["COMPLETENESS_PROMPT", "semantic_object_input", "enabled", "validate_config"]


def _row(cfg):
    spec = cfg.get("plugins") if isinstance(cfg, dict) else None
    rows = [row for row in (spec.get("rows", []) if isinstance(spec, dict) else []) if isinstance(row, dict) and row.get("id") == ROW]
    return rows[-1] if rows else None


def enabled(cfg) -> bool:
    """stmem runs: spatial memory keeps the worker's evidence."""
    return evidence.stmem_on(cfg)


def validate_config(cfg):
    """A composed row needs stmem to run; a disabled row would leave stmem without its memory. While stmem runs, the registry's
    rows of both halves of the cut must honour their definitions."""
    row, on = _row(cfg), evidence.stmem_on(cfg)
    if row is not None and row.get("disabled") and on:
        raise ValueError(f"plugin {ROW} provides {SERVICE}, which stmem needs in mode {cfg['mode']}: a composition cannot leave "
                         f"it without its Provider; drop the disabled row")
    if row is not None and not row.get("disabled") and not on:
        raise ValueError(f"plugin {ROW} records spatial memory, but stmem does not run (mode {cfg.get('mode')!r}): run mode "
                         f"review-stmem or planner, or drop the row")
    if on:
        from .. import plugins
        try:
            default(plugins.HOST)
            evidence.default(plugins.HOST)
        except LookupError as error:
            raise ValueError(f"stmem runs in mode {cfg['mode']}: {error}") from None
