"""RoboCasa365's `bench.adapter` Provider: the module of the row `bench.robocasa365` (oeh_eval.plugins), in the function form
of plugin protocol R1.8 (b). Its contract (Model Experience, Known Limitations) is `## bench.robocasa365` in
oeh_eval/README.md.

What the evaluator asks of RoboCasa365 goes through this row, never through an import of a RoboCasa365 module:

    enabled(cfg)                              the row's switch: on for the campaign config that names robocasa365
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities, from the
                                              benchmark registry's entry (the definition's, oeh_eval.plugins, as every
                                              row's)
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.robocasa365_emit)
    freeze(template, output, python)          the policy freezer for the `robocasa365` policy schema
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads: none beyond its
                                              keys (RoboCasa365's own check, robocasa365_emit.robocasa365_spec_check,
                                              runs per case in emit, as it did before the move)
    block_keys(common)                        the spec block's (required, optional) keys

Importing this module imports no RoboCasa365 module and not the compiler: the campaign loads it to reach the adapter
class, and only a compile imports oeh_eval.robocasa365_emit (and through it oeh_eval.matrix_emit, oeh_eval.robocasa365
and oeh_eval.robocasa365_client).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARK = "robocasa365"
# The keys a RoboCasa365 spec block must declare (beyond adapter/enabled), checked before any case is compiled: the tuple
# trunk's matrix_emit.REQUIRED["robocasa365"] held (RoboTwin's keys plus the robosuite checkout, without gpt_inputs, read
# only by an oeh_hybrid condition, none here).
REQUIRED = ("root", "robosuite_root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator",
            "policy_env", "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds", "asset_fingerprint",
            "templates", "control_hz", "inputs")


def enabled(cfg) -> bool:
    return named(cfg) == BENCHMARK


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign.v3 config and frozen OEH policy config (matrix_emit.Emitted)."""
    from .robocasa365_emit import emit_robocasa365
    return emit_robocasa365(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .robocasa365_emit import freeze_robocasa365
    return freeze_robocasa365(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """Nothing beyond the block's keys: the compiler checked none for RoboCasa365 when the spec loaded. The block's
    conditions and template (robocasa365_emit.robocasa365_spec_check) are checked per case, in emit, as before the move;
    running them here would refuse a spec earlier than the compiler did."""


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`), no more."""
    return REQUIRED, common
