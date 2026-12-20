"""The LIBERO family's `bench.adapter` Provider: the module of the rows `bench.libero`, `bench.libero_plus` and
`bench.libero_pro` (oeh_eval.plugins), in the function form of plugin protocol R1.8 (b). Its contract (Model Experience,
Known Limitations) is `## bench.libero` in oeh_eval/README.md, with `## bench.libero_plus` and `## bench.libero_pro`.

The three benchmarks run one adapter (oeh_eval.libero:LiberoConfig), one launcher and the same two entries: the official
client loop (oeh_eval.libero_official, `benchmarks/<libero|libero-plus>/single_eval.py`) and the official OpenWAM server
(oeh_eval.libero_openwam). What the evaluator asks of them goes through these rows, never through an import of a LIBERO
module:

    enabled_libero(cfg), enabled_libero_plus(cfg), enabled_libero_pro(cfg)
                                              each row's switch: on for the campaign config that names its benchmark
                                              (one module serves three rows, so each has its own; R3.2)
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities, from the
                                              benchmark registry's entry (the definition's, oeh_eval.plugins, as every
                                              row's)
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.libero_emit; ctx.benchmark says
                                              which of the three)
    freeze(template, output, python)          the policy freezer for the `libero` policy schema (all three)
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads: none beyond its
                                              keys (the case-level checks run in emit)
    block_keys(common)                        the spec block's (required, optional) keys

Importing this module imports no LIBERO module and not the compiler: the campaign loads it to reach the adapter class,
and only a compile imports oeh_eval.libero_emit (and through it oeh_eval.matrix_emit, oeh_eval.libero and the two
entries' emit-time constants, libero_official.FOLDERS and libero_openwam.OFFICIAL_SERVER_FLAGS).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARKS = ("libero", "libero_plus", "libero_pro")
# The keys a LIBERO-family spec block must declare (beyond adapter/enabled), checked before any case is compiled: the
# tuple trunk's matrix_emit.REQUIRED["libero"] (and so ["libero_plus"], ["libero_pro"]) held.
REQUIRED = ("root", "openwam_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
            "policy_freeze", "checkpoint", "endpoint", "server_device", "server_ready_seconds", "templates",
            "control_hz", "inputs", "gpt_inputs")


def enabled_libero(cfg) -> bool:
    return named(cfg) == "libero"


def enabled_libero_plus(cfg) -> bool:
    return named(cfg) == "libero_plus"


def enabled_libero_pro(cfg) -> bool:
    return named(cfg) == "libero_pro"


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign.v3 config and frozen OEH policy configs (matrix_emit.Emitted)."""
    from .libero_emit import emit_libero
    return emit_libero(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .libero_emit import freeze_libero
    return freeze_libero(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """Nothing beyond the block's keys: the compiler checked none for the LIBERO family when the spec loaded (the
    pinned files, the panel case and the review bound are checked per case, in emit)."""


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`), no more."""
    return REQUIRED, common
