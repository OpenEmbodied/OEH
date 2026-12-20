"""EBench's `bench.adapter` Provider: the module of the row `bench.ebench` (oeh_eval.plugins), in the function form of
plugin protocol R1.8 (b). Its contract (Model Experience, Known Limitations) is `## bench.ebench` in oeh_eval/README.md.

What the evaluator asks of EBench goes through this row, never through an import of an EBench module:

    enabled(cfg)                              the row's switch: on for the campaign config that names ebench
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities, from the
                                              benchmark registry's entry (the definition's, oeh_eval.plugins, as every
                                              row's)
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.ebench_emit)
    freeze(template, output, python)          the policy freezer for the `ebench` policy schema
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads: none beyond its
                                              keys (EBench's own check, ebench_emit.ebench_spec_check, runs per case at
                                              the top of emit, as it did in the compiler before the move)
    block_keys(common)                        the spec block's (required, optional) keys

Importing this module imports no EBench module and not the compiler: the campaign loads it to reach the adapter class,
and only a compile imports oeh_eval.ebench_emit (and through it oeh_eval.matrix_emit; oeh_eval.ebench when a case is
emitted).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARK = "ebench"
# The keys an EBench spec block must declare (beyond adapter/enabled), checked before any case is compiled: the tuple
# trunk's matrix_emit.REQUIRED["ebench"] held (GenManip's checkout and its genmanip-client, the bridge's env and freeze
# beside the simulator's and the policy's, the two ready bounds; no control_hz, which is per case).
REQUIRED = ("root", "openwam_root", "client_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator",
            "bridge_env", "bridge_freeze", "policy_env", "policy_freeze", "checkpoint", "endpoint",
            "server_ready_seconds", "sim_ready_seconds", "asset_fingerprint", "templates", "inputs")
# EBench's control rate is per case (1 / the task file's physics_dt), never a block value: of the keys every block may
# set, these two are not optional here. GenManip's own launch variables are, beside them.
PER_CASE = frozenset({"control_hz", "control_hz_source"})
OPTIONAL = frozenset({"genmanip_environment"})


def enabled(cfg) -> bool:
    return named(cfg) == BENCHMARK


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign.v3 config and frozen OEH policy config (matrix_emit.Emitted)."""
    from .ebench_emit import emit_ebench
    return emit_ebench(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .ebench_emit import freeze_ebench
    return freeze_ebench(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """Nothing beyond the block's keys: the compiler checked none for EBench when the spec loaded. The block's roles
    (direct and oeh_review only), its review template and the review settings only RoboDojo implements
    (ebench_emit.ebench_spec_check) are checked per case, at the top of emit, as before the move; running them here
    would refuse a spec earlier than the compiler did."""


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`) without PER_CASE,
    and OPTIONAL, as trunk's matrix_emit.OPTIONAL["ebench"] was."""
    return REQUIRED, (common - PER_CASE) | OPTIONAL
