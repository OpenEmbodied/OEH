"""Condition and comparison parsing shared by benchmark adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .contracts import ComparisonSpec, ConditionSpec, PolicyEntry
from .record import plain

EVIDENCE_NAMES = {"native_result", "initial_observation", "proposed_actions",
                  "executed_actions", "oeh_admission", "oeh_receipt", "runner_log", "score_diagnostics"}


def parse_conditions(raw: Any) -> dict[str, ConditionSpec]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("at least one configured condition is required")
    conditions = {}
    for condition_id, row in raw.items():
        policy = row["policy"]
        evidence = tuple(row.get("evidence_requirements", ()))
        if set(evidence) - EVIDENCE_NAMES:
            raise ValueError(f"unknown evidence requirement for {condition_id}")
        conditions[condition_id] = ConditionSpec(
            id=condition_id, display_name=row["display_name"],
            policy=PolicyEntry(
                kind=policy["kind"], policy_dir=Path(policy["dir"]).expanduser().resolve(),
                policy_env=policy["env"], checkpoint_name=policy["checkpoint_name"],
                eval_env=policy["eval_env"],
                checkpoint_dir=Path(policy["checkpoint_dir"]).expanduser().resolve()
                if policy.get("checkpoint_dir") else None, endpoint=policy.get("endpoint")),
            model=row.get("model", {}), inputs=row.get("inputs", {}),
            budgets=row.get("budgets", {}), compute=row.get("compute", {}),
            configuration=row.get("configuration", {}), evidence_requirements=evidence,
            identity_files=tuple(Path(p).expanduser().resolve() for p in row.get("identity_files", ())),
        )
    return conditions


def parse_comparisons(raw: Any, conditions: Mapping[str, ConditionSpec]) -> tuple[ComparisonSpec, ...]:
    if not isinstance(raw, list):
        raise ValueError("comparisons must be a list")
    comparisons = tuple(ComparisonSpec(id=row["id"], left=row["left"], right=row["right"],
                                       match_on=tuple(row["match_on"]),
                                       require_equal=tuple(row.get("require_equal", ()))) for row in raw)
    if len({comparison.id for comparison in comparisons}) != len(comparisons):
        raise ValueError("comparison IDs must be unique")
    for comparison in comparisons:
        if comparison.left not in conditions or comparison.right not in conditions:
            raise ValueError(f"comparison {comparison.id} references an unknown condition")
        if set(comparison.match_on) - {"seed", "actual_layout", "initial_observation_sha256", "initial_state_sha256"}:
            raise ValueError(f"comparison {comparison.id} has an unsupported matching field")
        # The report compares these paths in the sealed condition spec, where an absent or null value is a
        # mismatch; a path that cannot resolve would turn every attempt pair into configuration_mismatch.
        for side in (comparison.left, comparison.right):
            spec = plain(conditions[side])
            for path in comparison.require_equal:
                value: Any = spec
                for part in path.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                if value is None:
                    raise ValueError(f"comparison {comparison.id}: require_equal path {path!r} does not resolve "
                                     f"in condition {side}")
    return comparisons


def parse_seeds(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw or any(type(seed) is not int or seed < 0 for seed in raw):
        raise ValueError("seeds must be a nonempty list of nonnegative integers")
    if len(set(raw)) != len(raw):
        raise ValueError("duplicate seeds")
    return tuple(raw)
