"""RoboDojo's `bench.adapter` Provider: the module of the row `bench.robodojo` (oeh_eval.plugins), in the function form of
plugin protocol R1.8 (b). Its contract (Model Experience, Known Limitations) is `## bench.robodojo` in oeh_eval/README.md.

What the evaluator asks of RoboDojo goes through this row, never through an import of a RoboDojo module:

    enabled(cfg)                              the row's switch: on for the campaign config that names robodojo (schema
                                              v2 names it `benchmark`)
    adapter_of(name), capabilities_of(name)   the campaign adapter class and the declared capabilities: the definition's,
                                              oeh_eval.plugins, as every row's; capabilities_of reads the two this module
                                              declares (UNBOUNDED_WALL, GPU_BINDING) beside the registry entry's
    emit(ctx, case)                           the matrix compiler's emitter (oeh_eval.robodojo_emit)
    freeze(template, output, python)          the policy freezer for the `robodojo` policy schema: oeh-policy's own
                                              (`oeh_policy.cli freeze`), the compiler's "openwam" freezer until B8
    spec_check(spec, block, declared, name)   the spec block's conditions, checked when the spec loads: none beyond its
                                              keys, as the compiler checked none for RoboDojo there
    block_keys(common)                        the spec block's (required, optional) keys
    official_summary(config, campaign)        `oeh-eval report --official`: RoboDojo's own summary of existing attempts
                                              (oeh_eval.robodojo_summary), the one row that has one

Importing this module imports no RoboDojo module and not the compiler: the campaign loads it to reach the adapter class,
and only a compile imports oeh_eval.robodojo_emit (and through it oeh_eval.matrix_emit and oeh_eval.robodojo).
"""
from __future__ import annotations

from typing import Any, Mapping

from .plugins import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)

BENCHMARK = "robodojo"
# The keys a RoboDojo spec block must declare (beyond adapter/enabled), checked before any case is compiled: the tuple
# trunk's matrix_emit.REQUIRED["robodojo"] held.
REQUIRED = ("root", "xpolicylab_root", "pins", "embodiment", "sim_env", "sim_freeze", "simulator", "policy_env",
            "policy_freeze", "checkpoint", "policy_dirs", "oeh_endpoint", "templates", "asset_manifest",
            "identity_files", "control_hz", "env_cfg", "action_type", "max_chunk_steps", "inputs", "gpt_inputs")
# Beside the keys every block may set: the ones trunk's matrix_emit.OPTIONAL["robodojo"] added.
OPTIONAL = frozenset({"assets_revision", "openwam_reference", "step_limit", "layout_selection", "observation_evidence",
                      "backend", "step_limit_override"})

# Declared capabilities (oeh_eval.plugins CAPABILITY_KEYS; a row that declares none has them false), which the matrix
# reads instead of the benchmark's name (R1.7):
# - unbounded_wall: a campaign may run an episode without a wall-clock budget (a matrix spec's null
#   defaults.wall_seconds): RoboDojoConfig accepts a null budgets.wall_seconds and runs the attempt without a deadline;
#   matrix.load_spec allows a null one only when every enabled benchmark declares this.
UNBOUNDED_WALL = True
# - gpu_binding: an attempt runs on the GPU a bound runner names (`matrix run --gpu k`, compute.RUNNER_GPU_ENV):
#   RoboDojoConfig launches the official loop and the policy on compute.bound's GPUs (docs/robodojo-multigpu/README.md);
#   matrix.check_gpu_binding refuses a bound runner the cases of any other benchmark.
GPU_BINDING = True


def enabled(cfg) -> bool:
    return named(cfg) == BENCHMARK


def emit(ctx, case: Mapping[str, Any]):
    """One frozen panel case -> its campaign.v2 config and frozen OEH policy configs (matrix_emit.Emitted)."""
    from .robodojo_emit import emit_robodojo
    return emit_robodojo(ctx, case)


def freeze(template, output, python) -> dict[str, Any]:
    from .robodojo_emit import freeze_robodojo
    return freeze_robodojo(template, output, python)


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """Nothing beyond the block's keys: the compiler checked none for RoboDojo when the spec loaded. What emit refuses
    (a layout other than 0 without layout_selection, a reference attempt that is not a sealed direct one, a model call
    longer than the official client allows, ...) it still refuses per case, as before the move."""


def block_keys(common: frozenset[str]) -> tuple[tuple[str, ...], frozenset[str]]:
    """(required, optional): the optional keys are the ones every benchmark block may set (`common`) and OPTIONAL, as
    trunk's matrix_emit.OPTIONAL["robodojo"] was."""
    return REQUIRED, common | OPTIONAL


def official_summary(config, campaign):
    """RoboDojo's official summarizer over the attempts of an OEH Eval campaign directory (`oeh-eval report --official`);
    the path of the summary it wrote."""
    from .robodojo_summary import run_official_summary
    return run_official_summary(config.root, campaign)
