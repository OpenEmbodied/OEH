"""RoboTwin's `bench.adapter` Provider: the module of the row `bench.robotwin` (oeh_eval.plugins), in the function form of
plugin protocol R1.8 (b). Its contract (Model Experience, Known Limitations) is `## bench.robotwin` in oeh_eval/README.md.

What the evaluator asks of RoboTwin goes through this row, never through an import of a RoboTwin module:

    enabled(cfg)                              the row's switch: on for the campaign config that names robotwin
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities, from the
                                              benchmark registry's entry (the definition's, oeh_eval.plugins, as every
                                              row's: no Provider imports another, R1.3)
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.robotwin_emit)
    freeze(template, output, python)          the policy freezer for the `robotwin` policy schema
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads
    block_keys(common)                        the spec block's (required, optional) keys

Importing this module imports no RoboTwin module and not the compiler: the campaign loads it to reach the adapter class,
and only a compile imports oeh_eval.robotwin_emit (and through it oeh_eval.matrix_emit).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARK = "robotwin"
# The keys a RoboTwin spec block must declare (beyond adapter/enabled), checked before any case is compiled.
REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
            "policy_freeze", "checkpoint", "endpoint", "server_ready_seconds", "asset_fingerprint", "templates",
            "control_hz", "inputs", "gpt_inputs")
# L14: a RoboTwin block may name the kept-seed pre-pass's record, whose seed every condition of a case runs.
OPTIONAL = frozenset({"kept_seeds"})


def enabled(cfg) -> bool:
    return named(cfg) == BENCHMARK


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign.v3 config and frozen OEH policy configs (matrix_emit.Emitted)."""
    from .robotwin_emit import emit_robotwin
    return emit_robotwin(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .robotwin_emit import freeze_robotwin
    return freeze_robotwin(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    from .robotwin_emit import robotwin_spec_check
    robotwin_spec_check(spec, block, declared, name)


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`) and OPTIONAL."""
    return REQUIRED, common | OPTIONAL
