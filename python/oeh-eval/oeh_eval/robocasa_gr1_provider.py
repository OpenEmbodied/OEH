"""RoboCasa GR1's `bench.adapter` Provider: the module of the row `bench.robocasa_gr1` (oeh_eval.plugins), in the
function form of plugin protocol R1.8 (b). Its contract (Model Experience, Known Limitations) is `## bench.robocasa_gr1`
in oeh_eval/README.md.

What the evaluator asks of RoboCasa GR1 goes through this row, never through an import of a RoboCasa GR1 module:

    enabled(cfg)                              the row's switch: on for the campaign config that names robocasa_gr1
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities, from the
                                              benchmark registry's entry (the definition's, oeh_eval.plugins, as every
                                              row's)
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.robocasa_gr1_matrix.emit)
    freeze(template, output, python)          the policy freezer for the `robocasa_gr1` policy schema
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads
                                              (robocasa_gr1_matrix.spec_check, the check matrix.load_spec ran itself
                                              before B5)
    block_keys(common)                        the spec block's (required, optional) keys

Importing this module imports no RoboCasa GR1 module and not the compiler: the campaign loads it to reach the adapter
class, and only a compile imports oeh_eval.robocasa_gr1_matrix (and through it oeh_eval.matrix_emit,
oeh_eval.robocasa_gr1 and oeh_eval.robocasa_gr1_client).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARK = "robocasa_gr1"
# The keys a RoboCasa GR1 spec block must declare (beyond adapter/enabled), checked before any case is compiled: the
# tuple trunk's matrix_emit.REQUIRED["robocasa_gr1"] held (RoboTwin's keys without gpt_inputs, read only by an
# oeh_hybrid condition, none here).
REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
            "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds", "asset_fingerprint", "templates",
            "control_hz", "inputs")


def enabled(cfg) -> bool:
    return named(cfg) == BENCHMARK


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign config and frozen OEH policy config (matrix_emit.Emitted)."""
    from .robocasa_gr1_matrix import emit as emit_robocasa_gr1
    return emit_robocasa_gr1(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .robocasa_gr1_matrix import freeze as freeze_robocasa_gr1
    return freeze_robocasa_gr1(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """RoboCasa GR1's own check of its block (direct and oeh_review only, the GR1 EEF33 embodiment, a review template,
    the review settings only RoboDojo implements refused), run when the spec loads, as matrix.load_spec ran it before
    the move: the compiler calls it at the same point, under the same `enabled` condition."""
    from .robocasa_gr1_matrix import spec_check as check
    check(spec, block, declared, name)


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`), no more."""
    return REQUIRED, common
