"""Final result tables: one per benchmark, conditions 1/2/3 side by side, every planned attempt shown.

Rows come from the sealed records through ``campaign_report`` (validation, effective
status, parity pairs); this module only arranges them. A planned attempt without a
sealed record is ``missing``; nothing is dropped. Success rates carry Wilson 95%
intervals on two denominators: judged attempts (status ``completed``) and all planned
attempts, where every non-completed attempt counts as not-success. Paired deltas use
the exact two-sided McNemar (sign) test on discordant pairs. With a deploy commit, every
OEH source hash a campaign froze is checked against that commit's files.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Iterable, Mapping, Sequence

from .benchmarks import REGISTRY
from .campaign import _attempt_id
from .compute import compute_check
from .credentials import refuse as refuse_credentials
from .paired import bootstrap_mean_ci, sign_flip, task_bootstrap_mean_ci, wilcoxon_signed_rank
from .record import RERUN_CLASSES, sha_file
from .report import _events, _pair, campaign_report, seal_failure_class

SCHEMA = "oeh.eval.tables.v1"
CASE_SCHEMA = "oeh.eval.matrix_case.v1"
PANEL_SCHEMA = "oeh.eval.task_panel.v1"
ROLES = ("direct", "oeh_fast", "oeh_hybrid", "oeh_review", "oeh_hybrid_v4")
ROLE_LABELS = {"direct": "1 Direct", "oeh_fast": "2 OEH fast", "oeh_hybrid": "3 OEH hybrid", "oeh_review": "4 OEH review",
               "oeh_hybrid_v4": "5 OEH hybrid v4"}
BENCHMARKS = {name: benchmark.title for name, benchmark in REGISTRY.items()}  # oeh_eval.benchmarks, in its order
SCORED = frozenset(name for name, benchmark in REGISTRY.items() if benchmark.scored)  # partial credit beside success
STATUSES = ("completed", "preflight_failed", "aborted", "unjudged", "invalid_evidence", "missing")
NOT_PLANNED = "not_planned"
DELTAS = (("oeh_fast", "direct"), ("oeh_hybrid", "oeh_fast"), ("oeh_hybrid", "direct"), ("oeh_review", "direct"),
          ("oeh_review", "oeh_fast"), ("oeh_hybrid_v4", "direct"), ("oeh_hybrid_v4", "oeh_review"))  # (B, A): B − A
BASES = ("planned", "judged")
Z95 = 1.959963984540054
PARITY_PAIRS = {"parity": ("direct", "oeh_fast"), "parity_2_3": ("oeh_fast", "oeh_hybrid"),
                "parity_1_3": ("direct", "oeh_hybrid"), "parity_1_4": ("direct", "oeh_review"),
                "parity_2_4": ("oeh_fast", "oeh_review"), "parity_1_5": ("direct", "oeh_hybrid_v4"),
                "parity_4_5": ("oeh_review", "oeh_hybrid_v4")}  # case row key: roles
PARITY_LABELS = {"parity": "1↔2", "parity_2_3": "2↔3", "parity_1_3": "1↔3", "parity_1_4": "1↔4", "parity_2_4": "2↔4",
                 "parity_1_5": "1↔5", "parity_4_5": "4↔5"}
# The pair view each paired delta checks (B, A) -> case row key.
DELTA_PAIR_KEYS = {("oeh_fast", "direct"): "parity", ("oeh_hybrid", "oeh_fast"): "parity_2_3",
                   ("oeh_hybrid", "direct"): "parity_1_3", ("oeh_review", "direct"): "parity_1_4",
                   ("oeh_review", "oeh_fast"): "parity_2_4", ("oeh_hybrid_v4", "direct"): "parity_1_5",
                   ("oeh_hybrid_v4", "oeh_review"): "parity_4_5"}
# Pair statuses that say two attempts are not comparable (a different setup, not a different outcome): the case leaves
# that paired delta and is listed with the reason (review 2026-09-28, R2). A pair that differs only in an attempt's
# outcome (incomplete_attempt, invalid_native_attempt, invalid_evidence) stays: that difference is the result.
NON_COMPARABLE = frozenset({"missing_condition", "configuration_mismatch", "runtime_config_mismatch",
                            "layout_mismatch", "seed_mismatch", "initial_state_mismatch",
                            "initial_observation_missing", "actual_layout_missing"})
# Failure classes (seal.json) that leave a case out of every comparison for every arm, whichever arm it hit
# (condition-blind, R3): infrastructure is rerun (`matrix run --rerun-infrastructure`); a benchmark void is not
# (panel60: record and exclude). A missing attempt leaves the case out too, and the tables read INTERIM.
EXCLUDED_CLASSES = {"infrastructure": "infrastructure failure awaiting its rerun",
                    "benchmark_void": "episode voided by the benchmark",
                    # harness audit 2026-10-02 (ATTR-1, ATTR-3): the harness's own faults, rerun like infrastructure
                    "harness": "harness failure awaiting its rerun",
                    "cleanup_lost": "episode ended, OEH cleanup lost the native result; awaiting its rerun"}
FAILURE_CLASSES = ("policy", "infrastructure", "benchmark_void", "harness", "cleanup_lost")
DEFAULT_ANALYSIS = {"primary_basis": "planned"}
# What the harness did in place of the model, per attempt, from its sealed events (harness audit 2026-10-02, ATTR-3,
# TIME-3): a hold row or the student's fallback chunk the review runtime ran instead of a teacher decision, a teacher
# call that failed, a model call that failed or was cut, and OEH's own cleanup failures. Counted for every arm, so a
# model that is slower or less reliable shows it beside its score.
HARNESS_ACTIONS = {
    "holds": lambda kind, payload: kind == "review_harness_action" and payload.get("kind") == "hold",
    "fallbacks": lambda kind, payload: kind == "review_harness_action" and payload.get("kind") == "fallback",
    "teacher_failures": lambda kind, payload: kind in {"teacher_failed", "teacher_fatal"},
    "model_failures": lambda kind, payload: kind == "model_failure",
    "cleanup_failures": lambda kind, payload: kind == "cleanup_failure",
}
COMPUTE_CHECKS = ("matched", "differs", "not_observed")
# A case run by two matrix locks (rdmem: the direct arm and, later, its OEH arm on the same panel cases and compute)
# is one row; conditions from different campaign directories pair by the report's own pair logic on this key.
CROSS_LOCK_COMPARISON = {
    "match_on": ["seed", "actual_layout", "initial_state_sha256"],
    "require_equal": ["policy.eval_env", "policy.policy_env", "policy.checkpoint_name", "model.checkpoint_sha256",
                      "model.normalization_sha256", "inputs.permitted_observations", "inputs.action_type",
                      "inputs.action_limits", "budgets", "compute"]}
PARITY_FIELDS = ("status", "runtime_config", "max_abs_action_delta", "within_tolerance", "exact", "first_divergence",
                 "initial_observation_identical")
# How far a matched pair can agree on each simulator (pod findings, 2026-09-25); shown under each benchmark's table.
DETERMINISM = {
    "robodojo": "RoboDojo's Isaac Sim rendering is not reproducible run to run: the same state renders to different "
                "pixels. Pairs match on the initial state without camera images (`initial_state_sha256`); the policies "
                "can see different pixels, so action parity is a tolerance diagnostic, not an identity.",
    "robotwin": "RoboTwin's simulator step is not reproducible: two direct runs of the same case already differ at "
                "observation 1 (proposals identical up to index 31, different from 32). The initial observation still "
                "matches byte for byte; action parity is a tolerance diagnostic. The expert check that picks each "
                "episode's seed before any policy acts replays the expert in the same simulator and is not "
                "reproducible either, so a campaign compiled with kept seeds (oeh_eval.robotwin_kept_seed: the "
                "official search run once per case on the pod) starts every condition of a case on that seed, and "
                "an attempt whose expert check rejects it at run time ends as infrastructure, never on another seed "
                "(L14). Without kept seeds the conditions of one case can keep different seeds: such a pair parts on "
                "the layout (`layout_mismatch`) in the parity diagnostics; the paired deltas still pair it by case, "
                "the campaign's unit, since the seed a condition keeps cannot depend on the condition. Each episode "
                "follows the official protocol and counts in its condition's rates.",
    "libero": "LIBERO runs on MuJoCo, which is deterministic: a matched pair starts from a byte-identical initial "
              "observation and exact action parity is expected (observed max|Δa| 0.0).",
    "libero_plus": "LIBERO-Plus runs on MuJoCo, which is deterministic: a matched pair starts from a byte-identical "
                   "initial observation and exact action parity is expected (observed max|Δa| 0.0).",
    "libero_pro": "LIBERO-Pro runs LIBERO's MuJoCo simulator on perturbed task files, so a matched pair is expected to "
                  "start from a byte-identical initial observation with exact action parity, as on LIBERO; not yet "
                  "observed on the campaign pod.",
    "robocasa_gr1": "RoboCasa GR1 runs on MuJoCo. The released loop seeds only env.reset, which leaves robosuite's "
                    "scene rng unseeded; every condition's client makes the env with the loop's seed and runs with "
                    "PYTHONHASHSEED=0 (robocasa seeds task distractors from hash(class name)), so a matched pair is "
                    "expected to start from the same scene (actual_layout, the scene fingerprint) and a byte-identical "
                    "initial observation with exact action parity, as on LIBERO; not yet observed on the campaign pod "
                    "(EGL rendering included).",
    "vlabench": "VLABench runs on MuJoCo (dm_control), which is deterministic, but its scenes draw textures and "
                "candidate positions from Python's unseeded `random`; OEH seeds `random` and `numpy.random` from the "
                "case before the episode's environment is built and starts every condition's client with "
                "PYTHONHASHSEED=0, so a matched pair is expected to start from a byte-identical initial observation; "
                "not yet observed on the campaign pod.",
}


def read_case_list(path: Path) -> list[str]:
    """Case ids, one per line; blank lines and `#` comments are ignored (matrix --cases-from, tables --cases-from)."""
    return [line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()]


def benchmark_key(name: str) -> str:
    """One spelling per benchmark (``libero-plus`` and ``libero_plus`` are the same)."""
    return str(name).strip().lower().replace("-", "_")


# ---------------------------------------------------------------- statistics

def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval; None when nothing was judged."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must lie in [0, n]")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    # The bounds are exactly 0 and 1 at the extremes; do not report rounding residue.
    return (0.0 if successes == 0 else max(0.0, centre - half),
            1.0 if successes == n else min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar (sign) test: P(as extreme as min(b, c) of b + c fair coin flips)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


# ---------------------------------------------------------------- loading

def find_campaigns(roots: Iterable[Path]) -> list[Path]:
    """Every directory holding a ``campaign.json`` under the given roots."""
    found: set[Path] = set()
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"campaign root not found: {root}")
        for current, dirs, files in os.walk(root):
            if "campaign.json" in files:
                found.add(Path(current))
                dirs[:] = []
            dirs.sort()
    return sorted(found)


def load_panel(path: Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != PANEL_SCHEMA:
        raise ValueError(f"expected {PANEL_SCHEMA} task panel: {path}")
    return {benchmark_key(name): list(entry.get("cases") or [])
            for name, entry in data["benchmarks"].items()}


def load_lock(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "oeh.eval.matrix_lock.v1":
        raise ValueError(f"expected oeh.eval.matrix_lock.v1: {path}")
    return data


def structural_role(spec: Mapping[str, Any]) -> str:
    """Direct unless the policy is OEH; OEH consulting a hybrid GPT is the hybrid, one consulting a teacher the review,
    or OEH hybrid v4 when the teacher is consulted only when OpenWAM stalls."""
    if spec["policy"]["kind"] != "oeh":
        return "direct"
    model = spec.get("model") or {}
    if model.get("teacher_model_id"):
        return "oeh_hybrid_v4" if model.get("teacher_schedule") == "on_stall" else "oeh_review"
    return "oeh_hybrid" if model.get("gpt_model_id") else "oeh_fast"


def condition_roles(manifest: Mapping[str, Any], declared: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map each planned condition ID to one role (1 direct ... 5 hybrid v4); ambiguity is an error, not a guess."""
    roles = dict(declared) if declared else {
        condition: structural_role(manifest["condition_specs"][condition]) for condition in manifest["conditions"]}
    if set(roles) != set(manifest["conditions"]):
        raise ValueError(f"condition roles {sorted(roles)} differ from planned conditions {manifest['conditions']}")
    if set(roles.values()) - set(ROLES) or len(set(roles.values())) != len(roles):
        raise ValueError(f"conditions must map one-to-one onto {list(ROLES)}: {roles}; "
                         "declare condition_roles in the case's case.json")
    return roles


def _panel_case(panel: Mapping[str, list] | None, benchmark: str, case_id: str | None,
                task: str) -> dict[str, Any] | None:
    cases = (panel or {}).get(benchmark) or []
    if case_id:
        return next((case for case in cases if case.get("case_id") == case_id), None)
    by_task = [case for case in cases if task in (case.get("runtime_task"), case.get("task_name"))]
    return by_task[0] if len(by_task) == 1 else None


def _case_meta(root: Path, manifest: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]],
               benchmark: str, panel: Mapping[str, list] | None) -> dict[str, Any]:
    path = root / "case.json"
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("schema") != CASE_SCHEMA or benchmark_key(meta.get("benchmark", "")) != benchmark:
            raise ValueError(f"{path}: not a {CASE_SCHEMA} record for {benchmark}")
        return {"case_id": meta["case_id"], "case_role": meta.get("case_role"), "domain": meta.get("domain"),
                "task": meta.get("task") or manifest["task"], "condition_roles": meta.get("condition_roles"),
                "source": "case.json"}
    # Not a matrix run: the panel case is frozen in each attempt's reset (RoboDojo), else by task.
    recorded = set()
    for row in attempts:
        attempt = json.loads((root / "attempts" / row["attempt_id"] / "manifest.json").read_text(encoding="utf-8"))
        recorded.add(attempt["scenario"]["reset"].get("panel_case"))
    recorded.discard(None)
    if len(recorded) > 1:
        raise ValueError(f"{root}: attempts name different panel cases {sorted(recorded)}")
    case_id = next(iter(recorded), None)
    case = _panel_case(panel, benchmark, case_id, manifest["task"])
    return {"case_id": case_id or (case or {}).get("case_id") or manifest["task"],
            "case_role": (case or {}).get("role"), "domain": (case or {}).get("domain"),
            "task": manifest["task"], "condition_roles": None,
            "source": "attempt reset" if case_id else ("task panel" if case else "campaign task")}


def _native_steps(kinds: Counter, oeh: bool) -> tuple[int | None, str | None]:
    """Native environment steps as the sealed evidence records them."""
    if kinds["native_step_completed"]:
        return kinds["native_step_completed"], "native_step_completed events"
    if kinds["action_executed"]:
        return kinds["action_executed"], "action_executed receipts"
    if not oeh and kinds["action_proposed"]:
        return kinds["action_proposed"], "action_proposed events (direct submissions)"
    return None, None


def _missing_cell(role: str, condition_id: str | None, display_name: str | None, reason: str,
                  status: str = "missing") -> dict[str, Any]:
    return {"role": role, "condition_id": condition_id, "display_name": display_name,
            "attempt_id": None, "status": status, "status_reason": reason, "outcome": status,
            "judged": False, "native_valid": False, "native_success": None, "counts_as_success": False,
            "score": None, "native_steps": None, "native_steps_source": None, "wall_seconds": None,
            "net_wall_seconds": None, "serving": None,
            "escalations": {}, "escalations_total": 0, "escalations_denied": {},
            "codex_model": None, "codex_calls": None, "codex_tokens": None, "codex_call_ms": None,
            "evidence_issues": [], "compute": None, "failure_class": None, "runner_issue": None,
            "harness_actions": {}, "compute_observed": None, "compute_check": None}


def _cell(root: Path, role: str, row: Mapping[str, Any]) -> dict[str, Any]:
    events = _events(root / "attempts" / row["attempt_id"])
    kinds = Counter(event["kind"] for event in events)
    escalations = Counter(str(event["payload"].get("reason") or "unspecified")
                          for event in events if event["kind"] == "escalation")
    denied = Counter(str(event["payload"].get("reason") or "unspecified")
                     for event in events if event["kind"] == "escalation_denied")
    native = row["native"]
    judged = row["status"] == "completed"
    native_success = native["success"] if native["valid"] else None
    steps, steps_source = _native_steps(kinds, row["condition_spec"]["policy"]["kind"] == "oeh")
    actions = {name: sum(test(event["kind"], event["payload"]) for event in events)
               for name, test in HARNESS_ACTIONS.items()}
    observed = next((event["payload"].get("compute") for event in events if event["kind"] == "execution"), None)
    return {"role": role, "condition_id": row["condition"], "display_name": row["condition_spec"]["display_name"],
            "attempt_id": row["attempt_id"], "status": row["status"], "status_reason": row["status_reason"],
            "outcome": ("success" if native_success else "failure") if judged else row["status"],
            "judged": judged, "native_valid": bool(native["valid"]), "native_success": native_success,
            "counts_as_success": judged and native_success is True,
            "score": native["score"] if native["valid"] else None,
            "native_steps": steps, "native_steps_source": steps_source,
            "wall_seconds": row["episode_wall_seconds"],
            "net_wall_seconds": row.get("episode_net_wall_seconds", row["episode_wall_seconds"]),
            "serving": (row.get("serving") or {}).get("mode", "exclusive"),
            "escalations": dict(sorted(escalations.items())), "escalations_total": sum(escalations.values()),
            "escalations_denied": dict(sorted(denied.items())),
            "codex_model": row["gpt_model_id"], "codex_calls": row["gpt_calls"], "codex_tokens": row["gpt_tokens"],
            "codex_call_ms": row["gpt_call_ms"], "evidence_issues": list(row["evidence_issues"]),
            "compute": _compute_label(row["condition_spec"].get("compute")),
            "failure_class": row.get("failure_class"), "runner_issue": row.get("runner_issue"),
            "harness_actions": actions,
            "compute_observed": _compute_label(observed) if isinstance(observed, dict) and observed.get("gpu_model")
            else None,
            "compute_check": compute_check(row["condition_spec"].get("compute"), observed)}


def _pair_view(pair: Mapping[str, Any], left: Mapping[str, Any] | None,
               right: Mapping[str, Any] | None) -> dict[str, Any]:
    view: dict[str, Any] = {"status": pair["status"]}
    for key in ("missing", "mismatches", "left_status", "right_status", "left_reason", "right_reason"):
        if key in pair:
            view[key] = pair[key]
    if pair["status"] == "layout_mismatch":
        view.update(layouts=[pair.get("left"), pair.get("right")],
                    layout_derived=[item.get("field") for item in pair.get("layout_derived") or []])
    if pair["status"] == "matched":
        view.update(max_abs_action_delta=pair.get("action_parity_max_abs"),
                    within_tolerance=pair.get("action_parity_within_tolerance"),
                    exact=pair.get("action_parity_exact"), action_counts=pair.get("action_counts"),
                    first_divergence=pair.get("action_parity_first_divergence"),
                    initial_observation_identical=pair.get("initial_observation_identical"))
    reported = [bool(((row or {}).get("runtime_config") or {}).get("openwam") is not None) for row in (left, right)]
    view["runtime_config"] = ("compared" if all(reported) else
                              "not reported by " + " and ".join(side for side, ok in zip(("left", "right"), reported)
                                                                if not ok))
    if pair["status"] == "runtime_config_mismatch":
        view["runtime_config"] = "differs"
    return view


def load_campaign(root: Path, panel: Mapping[str, list] | None = None, *, validate: bool = True
                  ) -> list[dict[str, Any]]:
    """One row per planned (case, seed) of one campaign directory, every condition filled."""
    root = Path(root).resolve()
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    try:
        report = campaign_report(root, write=False, validate=validate)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"{root}: {exc}") from exc
    benchmark = benchmark_key(manifest["benchmark"])
    meta = _case_meta(root, manifest, report["attempts"], benchmark, panel)
    roles = condition_roles(manifest, meta["condition_roles"])
    by_role = {role: condition for condition, role in roles.items()}
    by_cell = {(row["seed"], row["condition"]): row for row in report["attempts"]}
    comparisons = {item["id"]: item for item in manifest["comparisons"]}
    interrupted = sorted(path.name for path in (root / "interrupted").iterdir()) \
        if (root / "interrupted").is_dir() else []
    set_aside = _set_aside(root)
    rows = []
    for seed in manifest["seeds"]:
        cells = {}
        for role in ROLES:
            condition = by_role.get(role)
            if condition is None:
                cells[role] = _missing_cell(role, None, None, "condition not in this campaign", NOT_PLANNED)
                continue
            display = manifest["condition_specs"][condition]["display_name"]
            row = by_cell.get((seed, condition))
            if row is not None:
                cells[role] = _cell(root, role, row)
            elif (root / "attempts" / _attempt_id(manifest["task"], seed, condition)).is_dir():
                cells[role] = _missing_cell(role, condition, display,
                                            "attempt directory is unsealed (interrupted run)")
            else:
                cells[role] = _missing_cell(role, condition, display, "no attempt recorded")
        pairs = report["matched_comparisons"].get(str(seed), {})
        views = {}
        for comparison_id, pair in pairs.items():
            spec = comparisons[comparison_id]
            views[comparison_id] = {"left": roles.get(spec["left"]), "right": roles.get(spec["right"]),
                                    **_pair_view(pair, by_cell.get((seed, spec["left"])),
                                                 by_cell.get((seed, spec["right"])))}
        parity = {key: next(({"comparison_id": cid, **view} for cid, view in views.items()
                             if {view["left"], view["right"]} == set(sides)), None)
                  for key, sides in PARITY_PAIRS.items()}
        rows.append({"benchmark": benchmark, "case_id": meta["case_id"], "case_role": meta["case_role"],
                     "domain": meta["domain"], "task": meta["task"], "seed": seed,
                     "campaign": str(root), "campaign_sha256": sha_file(root / "campaign.json"),
                     "campaigns": [str(root)],
                     "split": manifest["split"], "meta_source": meta["source"],
                     "cells": cells, "comparisons": views, **parity,
                     "interrupted_attempts": interrupted, "in_plan": None,
                     "set_aside": [item for item in set_aside if item["seed"] in (seed, None)],
                     # for pairs across campaign directories (removed before the tables are written)
                     "_attempts": {role: by_cell.get((seed, condition)) for role, condition in by_role.items()},
                     "_source": {role: str(root) for role in by_role}})
    return rows


def _set_aside(root: Path) -> list[dict[str, Any]]:
    """Every attempt directory kept outside attempts/ (interrupted/, superseded-*, or moved by hand), with its seal:
    the retry ledger (review 2026-09-28, R6: a sealed attempt moved aside and rerun alone was invisible)."""
    found = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir() and path.name not in {"attempts",
                                                                                               "claims-released"}):
        for attempt in sorted(path for path in folder.iterdir() if (path / "manifest.json").is_file()):
            try:
                manifest = json.loads((attempt / "manifest.json").read_text(encoding="utf-8"))
                seal = json.loads((attempt / "seal.json").read_text(encoding="utf-8")) \
                    if (attempt / "seal.json").is_file() else None
            except (OSError, ValueError):
                manifest, seal = {}, None
            found.append({"folder": folder.name, "attempt": attempt.name,
                          "condition": (manifest.get("condition") or {}).get("id"),
                          "seed": (manifest.get("scenario") or {}).get("seed"),
                          "status": seal["status"] if seal else "unsealed",
                          "failure_class": seal_failure_class(seal) if seal else None,
                          "native_success": (seal or {}).get("native_outcome", {}).get("success")})
    return found


def _planned_roles(row: Mapping[str, Any]) -> set[str]:
    return {role for role, cell in row["cells"].items() if cell["status"] != NOT_PLANNED}


def _cross_pair(row: Mapping[str, Any], left: str, right: str) -> dict[str, Any]:
    """The report's pair logic for two conditions of one case held by different campaign directories."""
    attempts = row.get("_attempts") or {}
    ids = {role: row["cells"][role]["condition_id"] or role for role in (left, right)}
    comparison = {"id": f"cross_lock_{left}_vs_{right}", "left": ids[left], "right": ids[right],
                  **CROSS_LOCK_COMPARISON}
    pair = _pair(attempts.get(left), attempts.get(right), comparison)
    return {"comparison_id": comparison["id"], "left": left, "right": right, "cross_lock": True,
            **_pair_view(pair, attempts.get(left), attempts.get(right))}


def merge_rows(first: dict[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    """One (case, seed) held by two campaign directories with disjoint conditions (two matrix locks on the same
    panel case): one row, each condition's cell from the directory that planned it, and every parity pair whose
    sides come from different directories computed by the report's pair logic on CROSS_LOCK_COMPARISON."""
    overlap = _planned_roles(first) & _planned_roles(second)
    # An attempt interrupted by infrastructure under one compute identity and set aside (rdmem_set_aside.py: moved to
    # <case>/interrupted/, nothing sealed there) is an alternative not taken when the other identity sealed the case.
    set_aside = [row for row in (first, second) if row["interrupted_attempts"] and
                 all(row["cells"][role]["status"] == "missing" for role in overlap)]
    if overlap and len(set_aside) == 1:
        kept = second if set_aside[0] is first else first
        dropped = set_aside[0]
        merged = dict(kept)
        merged["campaigns"] = list(kept.get("campaigns") or [kept["campaign"]]) + \
            list(dropped.get("campaigns") or [dropped["campaign"]])
        merged["interrupted_attempts"] = list(kept["interrupted_attempts"]) + list(dropped["interrupted_attempts"])
        merged["set_aside_elsewhere"] = {"campaign": dropped["campaign"], "attempts": dropped["interrupted_attempts"],
                                         "roles": sorted(overlap)}
        rest = {key: value for key, value in dropped.items()}
        rest["cells"] = {role: (cell if role not in overlap else
                                _missing_cell(role, None, None, "set aside elsewhere", NOT_PLANNED))
                         for role, cell in dropped["cells"].items()}
        rest["interrupted_attempts"] = []
        return merge_rows(merged, rest) if _planned_roles(rest) else merged
    if overlap:
        computes = sorted({str(row["cells"][role].get("compute")) for row in (first, second) for role in overlap})
        raise ValueError(f"two campaign directories hold {first['benchmark']} case {first['case_id']} seed "
                         f"{first['seed']} for the same condition role(s) {sorted(overlap)} (compute {computes}): "
                         f"{first['campaign']} and {second['campaign']}; a case is sealed once, under one compute "
                         "identity; resolve which attempt counts before building the tables")
    for key in ("domain", "task", "split"):
        if first[key] != second[key] and None not in (first[key], second[key]):
            raise ValueError(f"{first['case_id']} seed {first['seed']}: the campaign directories disagree on {key} "
                             f"({first[key]!r} vs {second[key]!r})")
    merged = dict(first)
    merged["cells"] = {role: (second["cells"][role] if role in _planned_roles(second) else first["cells"][role])
                       for role in ROLES}
    merged["campaigns"] = list(first.get("campaigns") or [first["campaign"]]) + \
        list(second.get("campaigns") or [second["campaign"]])
    merged["comparisons"] = {**first["comparisons"], **second["comparisons"]}
    merged["interrupted_attempts"] = list(first["interrupted_attempts"]) + list(second["interrupted_attempts"])
    merged["_attempts"] = {**(first.get("_attempts") or {}), **(second.get("_attempts") or {})}
    merged["_source"] = {**(first.get("_source") or {}), **(second.get("_source") or {})}
    for key, (left, right) in PARITY_PAIRS.items():
        merged[key] = first.get(key) or second.get(key)
        sources = merged["_source"]
        if merged[key] is None and left in sources and right in sources and sources[left] != sources[right]:
            merged[key] = _cross_pair(merged, left, right)
    return merged


# A continuation (study.continues) pairs an arm the earlier study sealed with the other arm run later on another
# serving layout and driver: the user set both aside on 2026-10-08 ("不管驱动", and evaluation infrastructure is taken
# to barely change results), so compute is not required equal; every other cross-lock field still is.
CONTINUATION_COMPARISON = {**CROSS_LOCK_COMPARISON,
                           "require_equal": [item for item in CROSS_LOCK_COMPARISON["require_equal"]
                                             if item != "compute"]}


def counts_as_sealed(cell: Mapping[str, Any]) -> bool:
    """A cell an earlier study keeps in a continuation: sealed, and not an outcome that waits for a rerun."""
    return cell["status"] not in ("missing", NOT_PLANNED) and cell.get("failure_class") not in RERUN_CLASSES


def replicate_parity(counted: Mapping[str, Any] | None, other: Mapping[str, Any] | None) -> dict[str, Any]:
    """Two sealed attempts of one case, condition and seed, compared on what the policy saw and did (never on the
    outcome): the initial observation's bytes and every proposed action's sha256, step by step. An attempt sealed as
    infrastructure or the harness's fault never ran its episode, so there is nothing to compare (the formal round's
    first shared-serving parity, 2026-10-08, sealed its attempts preflight_failed and read as "identical 0/4")."""
    if not counted or not other:
        return {"compared": False}
    unran = [f"{side} attempt sealed {row.get('sealed_status') or row.get('status')} ({row['failure_class']})"
             for side, row in (("counted", counted), ("other", other)) if row.get("failure_class") in RERUN_CLASSES]
    if unran:
        return {"compared": False, "not_compared": "; ".join(unran) + ": its episode never ran"}
    left, right = counted.get("action_sha256") or [], other.get("action_sha256") or []
    divergence = next((index for index, (a, b) in enumerate(zip(left, right)) if a != b),
                      None if len(left) == len(right) else min(len(left), len(right)))
    return {"compared": True,
            "initial_observation_identical": (counted.get("initial_observation_sha256") is not None and
                                              counted.get("initial_observation_sha256") ==
                                              other.get("initial_observation_sha256")),
            "actions": [len(left), len(right)], "actions_identical": bool(left) and left == right,
            "first_divergence": divergence}


def continue_rows(earlier: Mapping[str, Any], later: Mapping[str, Any],
                  parts: tuple[str, str] = ("earlier", "continuation")) -> dict[str, Any]:
    """One (case, seed) of an earlier study and of its continuation: each role's cell is the earlier study's when it
    sealed that role (not as a failure awaiting a rerun), else the continuation's; nothing sealed is dropped, and the
    attempt not counted is listed as a replicate with its parity against the counted one. ``parts`` names the two
    studies; each counted cell carries its study's name as ``part``. ``earlier`` may itself be a merge (a chain of
    continuations, folded first study first): its cells keep the study they were counted from, and its replicates
    stay listed."""
    before, after = parts
    for key in ("domain", "task", "split"):
        if earlier[key] != later[key] and None not in (earlier[key], later[key]):
            raise ValueError(f"{later['case_id']} seed {later['seed']}: the earlier study and its continuation "
                             f"disagree on {key} ({earlier[key]!r} vs {later[key]!r})")
    merged = dict(later)
    cells, attempts, sources, row_of = {}, {}, {}, {}
    replicates = list(earlier.get("replicates") or [])
    for role in ROLES:
        first, second = earlier["cells"][role], later["cells"][role]
        if first["status"] == NOT_PLANNED and second["status"] == NOT_PLANNED:
            cells[role] = second
            continue
        first_part = first.get("part") or before
        part, row, other_row, other_part = ((first_part, earlier, later, after) if counts_as_sealed(first) else
                                            (after, later, earlier, first_part))
        cells[role], row_of[role] = {**row["cells"][role], "part": part}, row
        attempts[role] = (row.get("_attempts") or {}).get(role)
        sources[role] = (row.get("_source") or {}).get(role, row["campaign"])
        other = other_row["cells"][role]
        if other["status"] not in ("missing", NOT_PLANNED):
            replicates.append({"role": role, "case_id": later["case_id"], "seed": later["seed"],
                               "counted": {"part": part, "attempt_id": cells[role].get("attempt_id"),
                                           "status": cells[role]["status"], "campaign": sources[role]},
                               "other": {"part": other_part,
                                         "attempt_id": other.get("attempt_id"), "status": other["status"],
                                         "failure_class": other.get("failure_class"),
                                         "serving": other.get("serving"), "compute": other.get("compute_observed"),
                                         "campaign": (other_row.get("_source") or {}).get(role,
                                                                                         other_row["campaign"])},
                               **replicate_parity(attempts[role], (other_row.get("_attempts") or {}).get(role))})
    merged["cells"] = cells
    merged["_attempts"], merged["_source"] = attempts, sources
    merged["campaigns"] = list(earlier.get("campaigns") or [earlier["campaign"]]) + \
        list(later.get("campaigns") or [later["campaign"]])
    merged["interrupted_attempts"] = list(earlier["interrupted_attempts"]) + list(later["interrupted_attempts"])
    merged["set_aside"] = list(earlier.get("set_aside") or []) + list(later.get("set_aside") or [])
    merged["replicates"] = replicates
    merged["comparisons"] = {}
    for key, (left, right) in PARITY_PAIRS.items():
        if left not in sources or right not in sources:
            merged[key] = later.get(key) or earlier.get(key)
        elif sources[left] == sources[right]:
            merged[key] = (later if row_of[left] is later else earlier).get(key)
        else:
            ids = {role: cells[role]["condition_id"] or role for role in (left, right)}
            comparison = {"id": f"continuation_{left}_vs_{right}", "left": ids[left], "right": ids[right],
                          **CONTINUATION_COMPARISON}
            pair = _pair(attempts.get(left), attempts.get(right), comparison)
            merged[key] = {"comparison_id": comparison["id"], "left": left, "right": right, "cross_lock": True,
                           "continuation": True, **_pair_view(pair, attempts.get(left), attempts.get(right))}
    return merged


def pair_keys(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Pair columns worth showing: 1↔2 and 2↔3 whenever some row plans both conditions, the others when a row has one."""
    keys = []
    for key, (left, right) in PARITY_PAIRS.items():
        if any({left, right} <= _planned_roles(row) for row in rows) and (
                key in ("parity", "parity_2_3") or any(row.get(key) for row in rows)):
            keys.append(key)
    return keys


def unpaired(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every planned pair of conditions that is not a matched pair, with why: listed, never dropped."""
    out = []
    for row in rows:
        planned = _planned_roles(row)
        for key, (left, right) in PARITY_PAIRS.items():
            if not {left, right} <= planned:
                continue
            pair = row.get(key)
            cells = [row["cells"][left], row["cells"][right]]
            missing = [ROLE_LABELS[side] for side, cell in zip((left, right), cells) if cell["status"] == "missing"]
            if pair is None and not missing:
                continue  # the campaign planned no comparison of these two conditions
            status = pair["status"] if pair else "missing_condition"
            if status == "matched":
                continue
            reason = parity_text(pair) if pair else f"missing_condition: {', '.join(missing)}"
            if any(cell["status"] == "missing" for cell in cells):
                reason += "; " + "; ".join(f"{ROLE_LABELS[side]}: {cell['status_reason']}"
                                           for side, cell in zip((left, right), cells) if cell["status"] == "missing")
            out.append({"case_id": row["case_id"], "seed": row["seed"], "pair": PARITY_LABELS[key], "status": status,
                        "reason": reason})
    return out


def _planned_rows(entry: Mapping[str, Any], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Rows for planned (case, seed) units that no campaign directory holds."""
    rows = []
    roles = {role: condition for condition, role in entry["condition_roles"].items()}
    names = entry.get("display_names") or {}
    for seed in seeds:
        cells = {role: (_missing_cell(role, roles[role], names.get(roles[role]), "case not run")
                        if role in roles else
                        _missing_cell(role, None, None, "condition not in this case", NOT_PLANNED))
                 for role in ROLES}
        rows.append({"benchmark": benchmark_key(entry["benchmark"]), "case_id": entry["case_id"],
                     "case_role": entry.get("case_role"), "domain": entry.get("domain"),
                     "task": entry.get("task"), "seed": seed, "campaign": None, "campaign_sha256": None,
                     "split": None, "meta_source": "matrix lock", "cells": cells, "comparisons": {},
                     **{key: None for key in PARITY_PAIRS}, "interrupted_attempts": [], "in_plan": True})
    return rows


# ---------------------------------------------------------------- provenance

def _git(repo: Path, *args: str) -> bytes | None:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def resolve_commit(repo: Path, commit: str) -> str:
    found = _git(repo, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    if not found:
        raise ValueError(f"--repo {repo}: no commit {commit!r} (not a git repository, or the commit is not in it)")
    return found.decode().strip()


def _suffix(path: str) -> str:
    return "python/" + path.partition("/python/")[2]


def source_provenance(manifest: Mapping[str, Any], repo: Path, commit: str,
                      blobs: dict[str, str | None]) -> dict[str, Any]:
    """Every file hash a campaign froze (shared and per condition) under an OEH checkout's ``python/`` tree, wherever
    it was checked out (``/workspace/oeh`` on the pods; mapped by the path after ``/python/``), against the deploy
    commit's blob at that path. ``blobs`` caches blob hashes across campaigns."""
    frozen = manifest.get("frozen") or {}
    recorded = {(path, digest) for part in (frozen.get("shared"), *(frozen.get("conditions") or {}).values())
                for path, digest in ((part or {}).get("files_sha256") or {}).items() if "/python/" in path}
    # The oeh_policy sources an OEH condition runs are pinned one level down, in its frozen policy config (whose own
    # hash the campaign froze): `identity_files` by path (RoboDojo, RoboTwin), `policy_code_hashes` by name (LIBERO).
    unreadable = 0
    for spec in (manifest.get("condition_specs") or {}).values():
        config_path = ((spec or {}).get("configuration") or {}).get("policy_config")
        if not config_path:
            continue
        try:
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            unreadable += 1
            continue
        recorded |= {(path, digest) for path, digest in (config.get("identity_files") or {}).items()
                     if "/python/" in path}
        recorded |= {(f"/python/oeh-policy/oeh_policy/{name}", digest)
                     for name, digest in (config.get("policy_code_hashes") or {}).items()}
    mismatched = []
    for path, digest in sorted(recorded):
        name = _suffix(path)
        if name not in blobs:
            blob = _git(repo, "cat-file", "blob", f"{commit}:{name}")  # the bytes `git show <commit>:<name>` prints
            blobs[name] = None if blob is None else hashlib.sha256(blob).hexdigest()
        if blobs[name] != digest:
            mismatched.append(path)
    return {"checked": len(recorded), "matched": len(recorded) - len(mismatched), "mismatched": mismatched,
            "policy_configs_unreadable": unreadable}


def _provenance(sources: Sequence[Mapping[str, Any]], deploy: Mapping[str, str] | None) -> dict[str, Any]:
    """One statement over a benchmark's campaigns; ``mismatched`` names each differing path once, the counts are
    per campaign."""
    if deploy is None:
        return {"deploy_commit": None, "campaigns": len(sources),
                "statement": "OEH source hashes not checked against a deploy commit (tables ran without "
                             "--deploy-commit and --repo)"}
    commit, checks = deploy["deploy_commit"], [source["provenance"] for source in sources]
    checked = sum(check["checked"] for check in checks)
    mismatched = [path for check in checks for path in check["mismatched"]]
    unreadable = sum(check.get("policy_configs_unreadable", 0) for check in checks)
    scope = f"deploy commit {commit[:12]} ({len(sources)} campaign{'' if len(sources) == 1 else 's'})"
    statement = (f"no OEH source hash recorded to check against {scope}" if not checked else
                 f"all {checked} recorded OEH source hashes equal {scope}" if not mismatched else
                 f"{len(mismatched)} of {checked} recorded OEH source hashes differ from {scope}: " +
                 ", ".join(sorted({_suffix(path) for path in mismatched})))
    if unreadable:
        statement += f"; {unreadable} frozen OEH policy config(s) could not be read, so their oeh_policy sources are unchecked"
    return {"deploy_commit": commit, "campaigns": len(sources), "checked": checked,
            "matched": checked - len(mismatched), "mismatched": sorted(set(mismatched)),
            "policy_configs_unreadable": unreadable, "statement": statement}


# ---------------------------------------------------------------- aggregation

def _aggregate(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    planned = [cell for cell in cells if cell["status"] != NOT_PLANNED]
    judged = [cell for cell in planned if cell["judged"]]
    successes = sum(cell["counts_as_success"] for cell in planned)
    counts = Counter(cell["status"] for cell in planned)
    classes = Counter(cell.get("failure_class") for cell in planned if cell.get("failure_class"))
    scores = [cell["score"] for cell in judged if cell["score"] is not None]
    wall = [cell["wall_seconds"] for cell in planned if isinstance(cell["wall_seconds"], (int, float))]
    return {"planned": len(planned), "judged": len(judged), "successes": successes,
            "rate_judged": successes / len(judged) if judged else None,
            "ci_judged": wilson(successes, len(judged)),
            "rate_planned": successes / len(planned) if planned else None,
            "ci_planned": wilson(successes, len(planned)),
            "status_counts": {status: counts.get(status, 0) for status in STATUSES},
            "failure_classes": {name: classes.get(name, 0) for name in FAILURE_CLASSES},
            "runner_issues": sum(bool(cell.get("runner_issue")) for cell in planned),
            "harness_actions": {name: sum((cell.get("harness_actions") or {}).get(name, 0) for cell in planned)
                                for name in HARNESS_ACTIONS},
            "harness_action_episodes": sum(any((cell.get("harness_actions") or {}).values()) for cell in planned),
            "compute_checks": {name: sum(cell.get("compute_check") == name for cell in planned)
                               for name in COMPUTE_CHECKS},
            "native_success_not_counted": sum(cell["native_success"] is True and not cell["judged"]
                                              for cell in planned),
            "mean_score_judged": sum(scores) / len(scores) if scores else None, "score_n": len(scores),
            "mean_score_planned": sum(scores) / len(planned) if planned and scores and len(scores) == len(judged)
            else None,
            "wall_seconds_total": sum(wall) if wall else None}


def exclusion_reason(row: Mapping[str, Any], b_role: str, a_role: str) -> str | None:
    """Why a planned case leaves the (B, A) comparison, or None: a missing attempt, an excluded failure class in
    either arm (whichever arm it hit), or a pair that is not comparable. Public: study reports reuse it."""
    if row["cells"][a_role]["status"] == row["cells"][b_role]["status"] == "missing":
        return f"not run yet: no sealed attempt for {ROLE_LABELS[a_role]} or {ROLE_LABELS[b_role]}"
    for role in (a_role, b_role):
        cell = row["cells"][role]
        if cell["status"] == "missing":
            return f"{ROLE_LABELS[role]}: no sealed attempt"
        if cell.get("failure_class") in EXCLUDED_CLASSES:
            return f"{ROLE_LABELS[role]}: {EXCLUDED_CLASSES[cell['failure_class']]}"
    pair = row.get(DELTA_PAIR_KEYS.get((b_role, a_role), ""))
    if pair and pair.get("status") in NON_COMPARABLE:
        return f"pair {pair['status']}"
    return None


_exclusion = exclusion_reason  # the name eval/cli's study report first used


def _delta(rows: Sequence[Mapping[str, Any]], b_role: str, a_role: str, basis: str) -> dict[str, Any]:
    outcomes, excluded, unchecked = [], [], 0
    for row in rows:
        a, b = row["cells"][a_role], row["cells"][b_role]
        if NOT_PLANNED in (a["status"], b["status"]):
            continue
        reason = exclusion_reason(row, b_role, a_role)
        if reason:
            excluded.append({"case_id": row["case_id"], "seed": row["seed"], "reason": reason})
            continue
        if basis == "judged" and not (a["judged"] and b["judged"]):
            continue
        if row.get(DELTA_PAIR_KEYS.get((b_role, a_role), "")) is None:
            unchecked += 1  # the campaign planned no comparison of these two conditions: paired by case only
        outcomes.append((a["counts_as_success"], b["counts_as_success"]))
    n = len(outcomes)
    a_only = sum(x and not y for x, y in outcomes)
    b_only = sum(y and not x for x, y in outcomes)
    return {"id": f"{b_role}-{a_role}", "b": b_role, "a": a_role, "basis": basis, "pairs": n,
            "rate_a": sum(x for x, _ in outcomes) / n if n else None,
            "rate_b": sum(y for _, y in outcomes) / n if n else None,
            "delta": (b_only - a_only) / n if n else None,
            "a_only": a_only, "b_only": b_only, "p_exact": mcnemar_exact(a_only, b_only) if n else None,
            "excluded": excluded, "unchecked_pairs": unchecked}


def _common(rows: Sequence[Mapping[str, Any]], basis: str) -> dict[str, Any]:
    """Per-arm success over the cases every planned arm can be compared on (review 2026-09-28: judged rates over
    different case sets misled): no arm missing or excluded, and on the judged basis every arm judged. An arm with no
    sealed attempt at all is reported as not run instead of emptying the others' common set."""
    planned = [role for role in ROLES if any(row["cells"][role]["status"] != NOT_PLANNED for row in rows)]
    roles = [role for role in planned
             if any(row["cells"][role]["status"] not in {NOT_PLANNED, "missing"} for row in rows)]
    kept = []
    for row in rows:
        cells = [row["cells"][role] for role in roles]
        if any(cell["status"] == NOT_PLANNED for cell in cells):
            continue
        if any(cell["status"] == "missing" or cell.get("failure_class") in EXCLUDED_CLASSES for cell in cells):
            continue
        if basis == "judged" and not all(cell["judged"] for cell in cells):
            continue
        kept.append(row)
    n = len(kept)
    rates = {}
    for role in roles:
        successes = sum(row["cells"][role]["counts_as_success"] for row in kept)
        rates[role] = {"successes": successes, "n": n, "rate": successes / n if n else None, "ci": wilson(successes, n)}
    return {"basis": basis, "roles": roles, "not_run": [role for role in planned if role not in roles], "cases": n,
            "rates": rates}


def _score_value(cell: Mapping[str, Any]) -> float:
    """A case's native score in a paired comparison: its score when judged (1 or 0 by success where the benchmark
    gives none); on the planned basis a non-completed attempt of class policy scores nothing."""
    if not cell["judged"]:
        return 0.0
    return float(cell["score"]) if cell["score"] is not None else (1.0 if cell["native_success"] else 0.0)


def _score_delta(rows: Sequence[Mapping[str, Any]], b_role: str, a_role: str, basis: str) -> dict[str, Any]:
    """Paired native scores over the same comparable pairs as the success delta (review of the review mode,
    2026-09-28: the paper's headline is mean score): exact sign-flip p, exact Wilcoxon p, bootstrap 95% CIs over
    cases and over whole tasks (the panel's domain)."""
    pairs = []
    tasks: dict[str, list[float]] = {}
    for row in rows:
        a, b = row["cells"][a_role], row["cells"][b_role]
        if NOT_PLANNED in (a["status"], b["status"]) or exclusion_reason(row, b_role, a_role):
            continue
        if basis == "judged" and not (a["judged"] and b["judged"]):
            continue
        pairs.append((_score_value(a), _score_value(b)))
        tasks.setdefault(row["domain"] or "(unknown)", []).append(_score_value(b) - _score_value(a))
    differences = [b_score - a_score for a_score, b_score in pairs]
    n = len(differences)
    p, method = sign_flip(differences) if n else (None, None)
    return {"id": f"{b_role}-{a_role}", "b": b_role, "a": a_role, "basis": basis, "pairs": n,
            "mean_a": sum(a_score for a_score, _ in pairs) / n if n else None,
            "mean_b": sum(b_score for _, b_score in pairs) / n if n else None,
            "mean_difference": sum(differences) / n if n else None, "ci": bootstrap_mean_ci(differences),
            "ci_task": task_bootstrap_mean_ci(list(tasks.values())), "tasks": len(tasks),
            "p_sign_flip": p, "sign_flip_method": method,
            "p_wilcoxon": wilcoxon_signed_rank(differences) if n else None}


def _scores_by_task(rows: Sequence[Mapping[str, Any]], basis: str) -> list[dict[str, Any]]:
    """Mean native score per task (the panel's domain: panel60's base task) and arm, over the arm's cases that are
    neither missing nor excluded (judged basis: judged only), as the paper reports task means."""
    tasks: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        tasks.setdefault(row["domain"] or "(unknown)", []).append(row)
    out = []
    for task, members in tasks.items():
        entry: dict[str, Any] = {"task": task, "cases": len(members)}
        for role in ROLES:
            cells = [row["cells"][role] for row in members]
            kept = [cell for cell in cells if cell["status"] not in {NOT_PLANNED, "missing"}
                    and cell.get("failure_class") not in EXCLUDED_CLASSES and (basis == "planned" or cell["judged"])]
            values = [_score_value(cell) for cell in kept]
            entry[role] = {"n": len(values), "mean": sum(values) / len(values) if values else None}
        out.append(entry)
    return out


def _escalation(cells: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ran = [(row, cell) for row, cell in zip(rows, cells)
           if cell["status"] not in {"missing", NOT_PLANNED, "preflight_failed"}]
    by_reason: Counter = Counter()
    denied: Counter = Counter()
    for _, cell in ran:
        by_reason.update(cell["escalations"])
        denied.update(cell["escalations_denied"])
    calls = [cell["codex_calls"] for _, cell in ran if cell["codex_calls"] is not None]
    tokens = [cell["codex_tokens"] for _, cell in ran if cell["codex_tokens"] is not None]
    # An episode without a Codex call has no usage or timing to miss; one with an unknown call count may.
    called = [cell for _, cell in ran if cell["codex_calls"] != 0]
    timed = [cell for cell in called if cell["codex_calls"] and cell["codex_call_ms"] is not None]
    timed_ms = sum(cell["codex_call_ms"] for cell in timed) if timed else None
    return {"episodes": len(ran), "episodes_escalated": sum(cell["escalations_total"] > 0 for _, cell in ran),
            "by_reason": dict(sorted(by_reason.items())), "denied_by_reason": dict(sorted(denied.items())),
            "per_episode": [{"case_id": row["case_id"], "seed": row["seed"], "status": cell["status"],
                             "escalations": cell["escalations_total"], "codex_calls": cell["codex_calls"],
                             "codex_tokens": cell["codex_tokens"], "codex_call_ms": cell["codex_call_ms"]}
                            for row, cell in ran],
            "codex_calls_mean": sum(calls) / len(calls) if calls else None,
            "codex_calls_max": max(calls) if calls else None,
            "codex_tokens_total": sum(tokens) if tokens else None,
            "codex_usage_unknown_episodes": sum(cell["codex_tokens"] is None for cell in called),
            "codex_call_ms_total": timed_ms,
            "codex_call_ms_mean": timed_ms / sum(cell["codex_calls"] for cell in timed) if timed else None,
            "codex_timing_unknown_episodes": len(called) - len(timed)}


def summarize(benchmark: str, rows: Sequence[Mapping[str, Any]],
              provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    names: dict[str, list[str]] = {role: [] for role in ROLES}
    ids: dict[str, list[str]] = {role: [] for role in ROLES}
    for row in rows:
        for role, cell in row["cells"].items():
            if cell["display_name"] and cell["display_name"] not in names[role]:
                names[role].append(cell["display_name"])
            if cell["condition_id"] and cell["condition_id"] not in ids[role]:
                ids[role].append(cell["condition_id"])
    domains: dict[str, dict[str, Any]] = {}
    for row in rows:
        domain = row["domain"] or "(unknown)"
        entry = domains.setdefault(domain, {"domain": domain, "cases": 0, "roles": {role: [] for role in ROLES}})
        entry["cases"] += 1
        for role in ROLES:
            entry["roles"][role].append(row["cells"][role])
    domain_rows = [{"domain": entry["domain"], "cases": entry["cases"],
                    **{role: {key: value for key, value in _aggregate(cells).items()
                              if key in {"planned", "judged", "successes", "rate_planned", "rate_judged"}}
                       for role, cells in entry["roles"].items()}}
                   for entry in domains.values()]
    by_compute: dict[str, dict[str, list]] = {}
    for row in rows:
        for role in ROLES:
            cell = row["cells"][role]
            if cell["status"] == NOT_PLANNED:
                continue
            label = cell.get("compute") or "(not run)"
            by_compute.setdefault(label, {r: [] for r in ROLES})[role].append(cell)
    compute_rows = [{"compute": label, **{role: {key: value for key, value in _aggregate(cells).items()
                                                  if key in {"planned", "judged", "successes", "rate_judged",
                                                             "ci_judged", "rate_planned", "ci_planned"}}
                                          for role, cells in entry.items()}}
                    for label, entry in sorted(by_compute.items())]
    parity = Counter((row["parity"] or {}).get("status", "no direct/oeh_fast comparison") for row in rows)
    parity_all = {PARITY_LABELS[key]: dict(sorted(Counter((row[key] or {}).get("status", "no comparison")
                                                          for row in rows if {left, right} <= _planned_roles(row))
                                                  .items()))
                  for key, (left, right) in PARITY_PAIRS.items()}
    return {"benchmark": benchmark, "title": BENCHMARKS.get(benchmark, benchmark),
            "scored": benchmark in SCORED, "determinism": DETERMINISM.get(benchmark), "provenance": provenance,
            "conditions": {role: {"label": ROLE_LABELS[role], "display_names": names[role],
                                  "condition_ids": ids[role]} for role in ROLES},
            "cases": list(rows),
            "roles_active": [role for role in ROLES if any(row["cells"][role]["status"] != NOT_PLANNED for row in rows)],
            "aggregates": {role: _aggregate([row["cells"][role] for row in rows]) for role in ROLES},
            "deltas": [_delta(rows, b, a, basis) for b, a in DELTAS for basis in BASES],
            "common": {basis: _common(rows, basis) for basis in BASES},
            **({"score_deltas": [_score_delta(rows, b, a, basis) for b, a in DELTAS for basis in BASES],
                "scores_by_task": {basis: _scores_by_task(rows, basis) for basis in BASES}}
               if benchmark in SCORED else {}),
            "set_aside": [{"case_id": row["case_id"], **item} for row in rows for item in row.get("set_aside", [])],
            "domains": domain_rows,
            "computes": compute_rows,
            "parity_counts": dict(sorted(parity.items())),
            "pair_counts": parity_all,
            "unpaired": unpaired(rows),
            # Every excluded attempt per arm with the native step where it ended (harness audit ATTR-4): exclusions
            # that fall more on one arm, or late in long episodes, show here rather than vanish from the deltas.
            "arm_exclusions": {role: [{"case_id": row["case_id"], "seed": row["seed"],
                                       "failure_class": row["cells"][role]["failure_class"],
                                       "status": row["cells"][role]["status"],
                                       "native_steps": row["cells"][role]["native_steps"],
                                       "reason": row["cells"][role]["status_reason"]}
                                      for row in rows if row["cells"][role].get("failure_class") in EXCLUDED_CLASSES]
                               for role in ROLES},
            "escalation": _escalation([row["cells"]["oeh_hybrid"] for row in rows], rows)}


def _sort_key(row: Mapping[str, Any], order: Mapping[tuple[str, str], int]) -> tuple:
    return (order.get((row["benchmark"], row["case_id"]), len(order)), row["case_role"] != "pilot",
            row["case_id"], row["seed"])


def read_notes(path: Path) -> list[str]:
    """A notes file: one note per paragraph (paragraphs separated by blank lines; lines of one paragraph joined)."""
    text = Path(path).read_text(encoding="utf-8")
    notes = [" ".join(line.strip() for line in block.splitlines()).strip() for block in re.split(r"\n\s*\n", text)]
    return [note for note in notes if note and not note.startswith("#")]


def _merge_locks(paths: list[Path], segment: Callable[[Any], int] | None = None) -> dict[str, Any] | None:
    """Several matrix locks (e.g. one per compute host) as one plan; they must share the panel and not overlap.
    ``segment`` maps a lock's output root to its study in a chain of continuations: studies of a chain plan the same
    cases and roles again by design, so only locks of one study must not overlap."""
    if not paths:
        return None
    locks = [load_lock(path) for path in paths]
    # One panel by content: an arm deployed from its own checkout holds its own copy of the same frozen panel file.
    digests = {lock["panel"].get("sha256") for lock in locks}
    if len(digests) != 1:
        panels = sorted({(lock["panel"]["path"], lock["panel"].get("sha256")) for lock in locks})
        raise ValueError(f"matrix locks name different task panels: {panels}")
    analyses = {json.dumps(lock.get("analysis") or DEFAULT_ANALYSIS, sort_keys=True) for lock in locks}
    if len(analyses) != 1:
        raise ValueError(f"matrix locks declare different analyses (primary basis): {sorted(analyses)}")
    grouped: dict[tuple[str, str], list[tuple[Path, Mapping[str, Any], int]]] = {}
    for path, lock in zip(paths, locks):
        study = segment(lock.get("output_root")) if segment else 0
        for entry in lock["cases"]:
            grouped.setdefault((benchmark_key(entry["benchmark"]), entry["case_id"]), []).append((path, entry, study))
    cases = []
    for key, entries in grouped.items():
        cases.append(_merge_case(key, entries))
    return {**locks[0], "cases": cases}


def _compute_label(compute: Mapping[str, Any] | None) -> str | None:
    if not compute:
        return None
    return f"{compute.get('gpu_model') or compute.get('policy_gpu_model')} / driver {compute.get('driver_version')}"


def _merge_case(key: tuple[str, str], entries: Sequence[tuple[Path, Mapping[str, Any], int]]) -> dict[str, Any]:
    """One panel case planned by one or more locks: an OEH arm's lock plans other condition roles of it, and a lock
    compiled for another compute identity (another driver) is an alternative for the same roles. The seeds and task
    must agree; a role planned twice on the same compute identity is refused (it would run twice); the campaign
    directories decide which alternative ran (build_tables refuses a role sealed under two identities)."""
    first_path, first, _ = entries[0]
    merged = {**first, "condition_roles": dict(first["condition_roles"]),
              "display_names": dict(first.get("display_names") or {})}
    planned: dict[str, dict[tuple[int, str | None], Path]] = {}   # role -> (study, compute label) -> lock
    ids: dict[str, str] = {}
    for path, entry, study in entries:
        for field in ("seeds", "task"):
            if first.get(field) != entry.get(field):
                raise ValueError(f"{key[0]} case {key[1]}: matrix locks {first_path} and {path} disagree on {field} "
                                 f"({first.get(field)!r} vs {entry.get(field)!r}); their conditions cannot be paired")
        compute = _compute_label(entry.get("compute"))
        for condition, role in entry["condition_roles"].items():
            if ids.setdefault(role, condition) != condition:
                raise ValueError(f"{key[0]} case {key[1]}: matrix locks name condition role {role} {ids[role]!r} and "
                                 f"{condition!r}")
            other = planned.setdefault(role, {}).get((study, compute))
            if other is not None:
                raise ValueError(f"{key[0]} case {key[1]} is planned in two matrix locks with the same condition "
                                 f"role(s) ['{role}'] on the same compute identity ({compute}): {other} and {path}")
            planned[role][(study, compute)] = path
        merged["condition_roles"].update(entry["condition_roles"])
        merged["display_names"].update(entry.get("display_names") or {})
    merged["computes_by_role"] = {role: sorted({compute for _, compute in by_compute if compute})
                                  for role, by_compute in planned.items()}
    return merged


def build_tables(campaign_roots: Iterable[Path], *, lock: Path | Iterable[Path] | None = None,
                 panel: Path | None = None, deploy_commit: str | None = None,
                 repo: Path | None = None, validate: bool = True, workers: int = 8,
                 notes: Sequence[str] = (), cases_from: Path | None = None,
                 variants: Mapping[str, Iterable[Path]] | None = None,
                 earlier: Iterable[Path] | None = None, parts: Sequence[str] | None = None) -> dict[str, Any]:
    """Everything the tables, CSVs and figures show, as one JSON-able mapping.

    ``lock`` may name several matrix locks (one per compute host); their planned cases are combined.
    ``deploy_commit`` with ``repo`` (the OEH git repository holding it) checks every OEH source hash each
    campaign froze against that commit. Campaign directories load on ``workers`` threads: validation re-hashes every
    observation file, which on a network volume is latency-bound. ``validate=False`` is a preview that reads sealed
    records as written; its tables say so. ``notes`` are the campaign's own notes (e.g. incidents), shown first.
    ``variants`` maps a label to campaign directories of a further model in one model arm (models.compare_models):
    shown beside the main arms, refused unless they ran on the same harness.
    ``earlier`` names the output roots of the earlier studies that the other roots continue (study.continues), one
    root per study, the first study first: a case several hold is one row, folded in that order, each arm counted from
    the first study that sealed it (continue_rows). ``parts`` names each earlier study and then the continuation;
    every cell of theirs carries its study's name as ``part`` (default: earlier, continuation).
    """
    if (deploy_commit is None) != (repo is None):
        raise ValueError("--deploy-commit and --repo go together")
    deploy = None
    if deploy_commit is not None:
        repo = Path(repo).expanduser().resolve()
        deploy = {"deploy_commit": resolve_commit(repo, deploy_commit), "repo": str(repo)}
    blobs: dict[str, str | None] = {}
    lock_paths = [] if lock is None else [Path(lock)] if isinstance(lock, (str, Path)) else [Path(p) for p in lock]
    earlier_roots = [Path(item).resolve() for item in earlier or ()]
    labels = list(parts) if parts is not None else (
        ["earlier", "continuation"] if len(earlier_roots) == 1 else
        [f"earlier {index + 1}" for index in range(len(earlier_roots))] + ["continuation"])
    if earlier_roots and len(labels) != len(earlier_roots) + 1:
        raise ValueError(f"parts names {len(labels)} studies; {len(earlier_roots)} earlier root(s) and the "
                         "continuation need one each")

    def segment(path: str | Path | None) -> int:
        """The study of the chain a campaign directory or lock output root belongs to (the continuation: last)."""
        resolved = Path(path).resolve() if path else None
        return next((index for index, root in enumerate(earlier_roots)
                     if resolved is not None and resolved.is_relative_to(root)), len(earlier_roots))

    lock_data = _merge_locks(lock_paths, segment if earlier_roots else None)
    # The primary basis was frozen into the lock before any result (spec `analysis`); an older lock, or tables built
    # without one, count on the planned basis and say so.
    declared = (lock_data or {}).get("analysis")
    analysis = {**(declared or DEFAULT_ANALYSIS), "declared": declared is not None}
    panel_path = Path(panel) if panel else (Path(lock_data["panel"]["path"]) if lock_data and
                                            Path(lock_data["panel"]["path"]).is_file() else None)
    panel_index = load_panel(panel_path) if panel_path else None
    rows: list[dict[str, Any]] = []
    sources = []
    roots = find_campaigns(campaign_roots)
    # Tables and the records behind them are shared: no credential may reach them (preview or not).
    refuse_credentials(roots, "tables")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        loads = list(pool.map(lambda root: load_campaign(root, panel_index, validate=validate), roots))
    for root, loaded in zip(roots, loads):
        rows.extend(loaded)
        sources.append({"path": str(root), "campaign_sha256": loaded[0]["campaign_sha256"] if loaded else None,
                        "benchmark": loaded[0]["benchmark"] if loaded else None,
                        "case_id": loaded[0]["case_id"] if loaded else None,
                        "case_metadata": loaded[0]["meta_source"] if loaded else None,
                        "provenance": source_provenance(json.loads((root / "campaign.json").read_text(
                            encoding="utf-8")), Path(deploy["repo"]), deploy["deploy_commit"], blobs)
                        if deploy else None})
    keys: dict[tuple[str, str, int], str] = {}
    by_study: dict[tuple[str, str, int], dict[int, dict[str, Any]]] = {}
    for row in rows:
        key = (row["benchmark"], row["case_id"], row["seed"])
        index = segment(row["campaign"]) if earlier_roots else 0
        if earlier_roots:
            row["cells"] = {role: cell if cell["status"] == NOT_PLANNED else {**cell, "part": labels[index]}
                            for role, cell in row["cells"].items()}
        held = by_study.setdefault(key, {})
        # A case run by two locks with different conditions is one row (merge_rows refuses the same role twice).
        held[index] = merge_rows(held[index], row) if index in held else row
        keys[key] = row["campaign"]
    merged_rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, held in by_study.items():
        order = sorted(held)
        merged_rows[key] = held[order[0]]
        for index in order[1:]:  # a chain of continuations: the first study first
            merged_rows[key] = continue_rows(merged_rows[key], held[index], (labels[order[0]], labels[index]))
    rows = list(merged_rows.values())
    order: dict[tuple[str, str], int] = {}
    notes = ([] if validate else [
        "PREVIEW, not the final tables: sealed records were read as written, without re-hashing their evidence "
        "(tables --no-validate). Attempts not yet sealed show as missing and count as not-success on the planned "
        "basis; the judged basis leaves them out."]) + [str(note) for note in notes]
    if lock_data:
        planned = set()
        for entry in lock_data["cases"]:
            benchmark = benchmark_key(entry["benchmark"])
            order.setdefault((benchmark, entry["case_id"]), len(order))
            for seed in entry["seeds"]:
                planned.add((benchmark, entry["case_id"], seed))
            rows.extend(_planned_rows(entry, [seed for seed in entry["seeds"]
                                              if (benchmark, entry["case_id"], seed) not in keys]))
            # A condition another lock planned for a case whose directory holds only its own conditions.
            names = entry.get("display_names") or {}
            for seed in entry["seeds"]:
                row = merged_rows.get((benchmark, entry["case_id"], seed))
                for condition, role in entry["condition_roles"].items() if row else ():
                    if row["cells"][role]["status"] == NOT_PLANNED:
                        row["cells"][role] = _missing_cell(role, condition, names.get(condition), "case not run")
        for row in rows:
            if row["in_plan"] is None:
                row["in_plan"] = (row["benchmark"], row["case_id"], row["seed"]) in planned
                if not row["in_plan"]:
                    notes.append(f"{row['benchmark']} case {row['case_id']} (seed {row['seed']}) is not in the "
                                 f"matrix lock; shown as an additional case")
    elif panel_index:
        for benchmark, cases in panel_index.items():
            for case in cases:
                order.setdefault((benchmark, case["case_id"]), len(order))
    for row in rows:
        if row["split"] == "sealed":
            planned_cells = [cell for cell in row["cells"].values() if cell["status"] != NOT_PLANNED]
            if any(cell["status"] == "missing" for cell in planned_cells):
                raise ValueError(f"sealed campaign {row['campaign']} is incomplete; its results stay closed "
                                 "until every planned attempt is recorded")
    models = {}
    if variants:
        from .models import compare_models
        models = compare_models(rows, variants, panel=panel_index, validate=validate)
    for row in rows:
        row.pop("_attempts", None)
        row.pop("_source", None)
    scope = None
    if cases_from is not None:
        # A study's own case list (e.g. the paper's 50 scored panel60 cases): every table below covers only these.
        listed = read_case_list(Path(cases_from))
        recorded = {row["case_id"] for row in rows}
        rows = [row for row in rows if row["case_id"] in set(listed)]
        absent = sorted(set(listed) - recorded)
        scope = {"path": str(Path(cases_from).resolve()), "sha256": sha_file(Path(cases_from)), "cases": len(listed),
                 "absent": absent}
        notes.append(f"Restricted to the {len(listed)} case(s) listed in {Path(cases_from).name} (sha256 "
                     f"{scope['sha256'][:12]}…)" + (f"; {len(absent)} listed case(s) are neither planned nor recorded: "
                                                    f"{', '.join(absent)}" if absent else "") + ".")
    missing = sum(cell["status"] == "missing" for row in rows for cell in row["cells"].values())
    # Infrastructure and the harness's own faults (harness, cleanup_lost) all wait for --rerun-infrastructure.
    infrastructure = sum(cell.get("failure_class") in RERUN_CLASSES for row in rows for cell in row["cells"].values())
    interim = bool(missing or infrastructure)
    if interim:  # after a PREVIEW note, before the campaign's own notes
        notes.insert(0 if validate else 1, f"INTERIM: {missing} planned attempt(s) have no sealed record and {infrastructure} ended in "
                        "an infrastructure or harness failure awaiting its rerun (matrix run --rerun-infrastructure). Their cases "
                        "are left out of every comparison, and every number below may change.")
    if not analysis["declared"]:
        notes.append("No primary basis was declared in a matrix lock; the headline uses the planned basis.")
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in BENCHMARKS}
    for row in sorted(rows, key=lambda item: _sort_key(item, order)):
        grouped.setdefault(row["benchmark"], []).append(row)
    benchmarks = {name: summarize(name, group, _provenance([s for s in sources if s["benchmark"] == name], deploy))
                  for name, group in grouped.items()}
    for table in benchmarks.values():
        table["primary_basis"] = analysis["primary_basis"]
    return {"schema": SCHEMA,
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "roles": [{"role": role, "label": ROLE_LABELS[role]} for role in ROLES],
            "analysis": analysis, "interim": interim, "scope": scope,
            "pending": {"missing": missing, "infrastructure": infrastructure},
            "definitions": {
                "judged": "attempt status completed: valid native judgment, clean runner exit, complete evidence",
                "planned": "every planned attempt that is not excluded; preflight_failed, aborted, unjudged and "
                           "invalid_evidence of class policy count as not-success",
                "primary_basis": "the basis the headline reports, frozen into the matrix lock before any result "
                                 "(spec `analysis.primary_basis`); the other basis is shown as a sensitivity check",
                "excluded": "a case leaves a comparison, for every arm, when an arm has no sealed attempt, when an arm "
                            "ended in an infrastructure failure (never started, killed from outside, evidence "
                            "unreadable; rerun) or the benchmark voided its episode, or when the pair is not "
                            "comparable (different configuration, runtime config, seed, layout or initial state)",
                "failure_class": "seal.json's cause of a non-completed attempt: policy (counts against the arm), "
                                 "infrastructure, benchmark_void, harness (the evaluator raised, or the policy server "
                                 "could serve no episode and took no native step) or cleanup_lost (the official "
                                 "episode ended, then OEH's cleanup lost its native result); all but policy are "
                                 "excluded for every arm",
                "harness_actions": "per attempt, from its sealed events: hold rows and fallback chunks the review "
                                   "runtime ran instead of a teacher decision, failed teacher calls, failed or cut "
                                   "model calls, and OEH cleanup failures",
                "compute_check": "each attempt's GPU model and driver as nvidia-smi reported them when it started "
                                 "(execution event) against the compute its condition declared: matched, differs, "
                                 "or not_observed (no live reading, e.g. sealed before it was recorded)",
                "ci": "Wilson score interval, 95%",
                "delta": "paired B − A over the cases neither excluded (planned basis) or also both judged (judged "
                         "basis); p is the exact two-sided McNemar (sign) test on discordant pairs",
                "common_set": "per-arm success over the cases on which every planned arm can be compared (none "
                              "missing or excluded; on the judged basis every arm judged)",
                "native_steps": "native environment steps recorded in the sealed evidence",
                "parity": "report pair logic for direct vs OEH fast (1↔2) and OEH fast vs hybrid (2↔3): pair "
                          "status, whether both entry points reported their effective OpenWAM arguments, whether the "
                          "initial camera images differed, the first proposal (0-based) whose action hash differs, "
                          "and max |Δaction| over proposed actions",
                "codex_time": "each Codex call's model_timing row (request to model output) summed per episode; the "
                              "mean is per call over episodes whose every call was timed",
                "provenance": "every file hash a campaign.json froze under an OEH checkout's python/ tree (mapped by "
                              "the path after /python/) against the deploy commit's blob at python/<path>",
            },
            "provenance": deploy,
            "sources": {"campaigns": sources,
                        "lock": ({"path": str(lock_paths[0].resolve()), "sha256": sha_file(lock_paths[0])}
                                 if len(lock_paths) == 1 else None),
                        "locks": [{"path": str(path.resolve()), "sha256": sha_file(path)} for path in lock_paths],
                        "panel": {"path": str(panel_path.resolve()), "sha256": sha_file(panel_path)}
                        if panel_path else None},
            "notes": notes,
            "validated": validate,
            "benchmarks": benchmarks,
            "models": models,
            "summary": cross_benchmark(benchmarks)}


def cross_benchmark(benchmarks: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per benchmark plus a pooled row over every paired unit."""
    summary = []
    pooled_rows = []
    for name, table in benchmarks.items():
        if not table["cases"]:
            continue
        pooled_rows.extend(table["cases"])
        summary.append({"benchmark": name, "title": table["title"], "cases": len(table["cases"]),
                        "roles_active": table["roles_active"], "scored": table["scored"],
                        "score_deltas": table.get("score_deltas", []),
                        "aggregates": table["aggregates"], "deltas": table["deltas"], "common": table["common"]})
    if len(summary) > 1:
        summary.append({"benchmark": "pooled", "title": "All benchmarks (pooled)", "cases": len(pooled_rows),
                        "roles_active": [role for role in ROLES if any(role in item["roles_active"] for item in summary)],
                        "aggregates": {role: _aggregate([row["cells"][role] for row in pooled_rows])
                                       for role in ROLES},
                        "deltas": [_delta(pooled_rows, b, a, basis) for b, a in DELTAS for basis in BASES],
                        "common": {basis: _common(pooled_rows, basis) for basis in BASES}})
    return summary


# ---------------------------------------------------------------- rendering

def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.0f}%"


def _rate(successes: int, n: int, ci: Sequence[float] | None) -> str:
    if not n:
        return "—"
    return f"{successes}/{n} = {_pct(successes / n)} [{_pct(ci[0])[:-1]}–{_pct(ci[1])}]"


def _p(value: float | None) -> str:
    if value is None:
        return "—"
    return "1" if value >= 0.9995 else (f"{value:.3f}" if value >= 0.001 else "<0.001")


def _signed(value: float | None) -> str:
    if value is None:
        return "—"
    points = round(100 * value)
    return "0 pp" if points == 0 else f"{'+' if points > 0 else '−'}{abs(points)} pp"


def _yes(value: bool | None) -> str:
    return "—" if value is None else ("yes" if value else "no")


def _md(value: Any, limit: int = 140) -> str:
    text = "—" if value is None or value == "" else str(value)
    text = re.sub(r"\s+", " ", text).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _num(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def outcome_text(cell: Mapping[str, Any], scored: bool) -> str:
    """✓ / ✗ for a judged attempt, else the explicit status (with the native verdict if one exists)."""
    if cell["status"] == NOT_PLANNED:
        return "not planned"
    if cell["judged"]:
        mark = "✓" if cell["native_success"] else "✗"
        return f"{mark} {cell['score']:.2f}" if scored and cell["score"] is not None else mark
    native = {True: " (native ✓)", False: " (native ✗)"}.get(cell["native_success"], "")
    return cell["status"] + native


def _escalation_text(cell: Mapping[str, Any]) -> str:
    if cell["status"] in {NOT_PLANNED, "missing", "preflight_failed"} or cell["role"] != "oeh_hybrid":
        return "—"
    parts = [f"{reason} {count}" for reason, count in cell["escalations"].items()]
    text = f"{cell['escalations_total']}" + (f" ({', '.join(parts)})" if parts else "")
    if cell["escalations_denied"]:
        text += "; denied " + ", ".join(f"{reason} {count}" for reason, count in cell["escalations_denied"].items())
    return text


def _seconds(ms: float | None) -> str:
    return "—" if ms is None else f"{ms / 1000:.1f} s"


def parity_text(parity: Mapping[str, Any] | None, *, runtime: bool = True) -> str:
    """A matched pair reads e.g. ``matched; initial images differ; actions diverge at proposal 32; max|Δa| 1.05``."""
    if not parity:
        return "—"
    status = parity["status"]
    if status == "matched":
        parts = ["matched"] + (["initial images differ"] if parity.get("initial_observation_identical") is False
                               else [])
        if parity.get("exact"):
            parts.append("actions identical")
        else:
            if parity.get("first_divergence") is not None:
                parts.append(f"actions diverge at proposal {parity['first_divergence']}")
            counts = parity.get("action_counts") or []
            if len(set(counts)) > 1:
                parts.append(" vs ".join(str(count) for count in counts) + " proposals")
            delta, within = parity.get("max_abs_action_delta"), parity.get("within_tolerance")
            if delta is not None:
                parts.append(f"max|Δa| {delta:.3g}" + ("" if within is None else (" ≤ tol" if within else " > tol")))
        if runtime and parity["runtime_config"] != "compared":
            parts.append(f"runtime config {parity['runtime_config']}")
        return "; ".join(parts)
    if status in {"runtime_config_mismatch", "configuration_mismatch"}:
        fields = ", ".join(str(item.get("field")) for item in parity.get("mismatches") or [])
        return f"{status}: {fields}"
    if status == "missing_condition":
        return "missing_condition: " + ", ".join(parity.get("missing") or [])
    if status == "layout_mismatch" and parity.get("layouts"):
        left, right = parity["layouts"]
        derived = parity.get("layout_derived") or []
        return (f"layout_mismatch: {left} vs {right}" +
                (f" ({', '.join(derived)} follows the layout)" if derived else ""))
    return status


def _header(table: Mapping[str, Any], role: str) -> str:
    names = table["conditions"][role]["display_names"]
    return ROLE_LABELS[role] + (f": {_md(' / '.join(names), 300)}" if names else "")


def _score100(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}"


def _score_rows(title: str, deltas: Sequence[Mapping[str, Any]], roles: Sequence[str], basis: str | None,
                primary: str | None = None) -> list[str]:
    out = []
    for d in deltas:
        if d["b"] not in roles or d["a"] not in roles or (basis is not None and d["basis"] != basis):
            continue
        ci = "—" if d["ci"] is None else f"[{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
        task_ci = "—" if d.get("ci_task") is None else \
            f"[{100 * d['ci_task'][0]:+.1f}, {100 * d['ci_task'][1]:+.1f}] ({d['tasks']} tasks)"
        shown = f"**{d['basis']}** (primary)" if primary and d["basis"] == primary else d["basis"]
        method = "" if d["sign_flip_method"] in (None, "exact") else f" ({d['sign_flip_method']})"
        difference = "—" if d["mean_difference"] is None else f"{100 * d['mean_difference']:+.1f}"
        out.append(f"| {_md(title)} | {ROLE_LABELS[d['b']]} − {ROLE_LABELS[d['a']]} | {shown} | {d['pairs']} | "
                   f"{_score100(d['mean_a'])} | {_score100(d['mean_b'])} | {difference} {ci} | {task_ci} | "
                   f"{_p(d['p_sign_flip'])}{method} | {_p(d['p_wilcoxon'])} |")
    return out


SCORE_HEADER = ["| Benchmark | Comparison | Basis | Pairs | Mean A ×100 | Mean B ×100 | Δ ×100 [case bootstrap 95% CI] | "
                "Task bootstrap 95% CI | p (exact sign-flip) | p (Wilcoxon) |",
                "|---|---|---|---:|---:|---:|---|---|---:|---:|"]


def _summary_table(summary: Sequence[Mapping[str, Any]], basis: str) -> list[str]:
    roles = [role for role in ROLES if any(role in item.get("roles_active", ROLES) for item in summary)] or \
        list(ROLES[:3])
    deltas = [(b, a) for b, a in DELTAS if b in roles and a in roles]
    number = {role: ROLE_LABELS[role].split()[0] for role in ROLES}
    out = ["| Benchmark | Cases | Compared | " + " | ".join(ROLE_LABELS[r] for r in roles) + " | " +
           " | ".join(f"Δ {number[b]}−{number[a]} (p, n)" for b, a in deltas) + " |",
           "|---|---:|---:|" + "---|" * len(roles) + "---|" * len(deltas)]
    for item in summary:
        common = item["common"][basis]
        cells = [_rate(common["rates"][r]["successes"], common["rates"][r]["n"], common["rates"][r]["ci"])
                 if r in common["rates"] else "not run" if r in common.get("not_run", []) else "not planned"
                 for r in roles]
        found = [next(d for d in item["deltas"] if d["b"] == b and d["a"] == a and d["basis"] == basis)
                 for b, a in deltas]
        out.append(f"| {_md(item['title'])} | {item['cases']} | {common['cases']} | " + " | ".join(cells) + " | " +
                   " | ".join(f"{_signed(d['delta'])} ({_p(d['p_exact'])}, {d['pairs']})" for d in found) + " |")
    if not summary:
        out.append("| (no campaigns) | 0 | 0 |" + " — |" * (len(roles) + len(deltas)))
    return out


def render_markdown(tables: Mapping[str, Any]) -> str:
    primary = tables["analysis"]["primary_basis"]
    other = next(basis for basis in BASES if basis != primary)
    out = ["# OEH campaign results" + (" — INTERIM" if tables.get("interim") else ""), "",
           f"Generated {tables['generated_utc']} from {len(tables['sources']['campaigns'])} campaign "
           "director" + ("y" if len(tables["sources"]["campaigns"]) == 1 else "ies") + ". "
           "Native success is the benchmark's own judgment; ✓/✗ appear only for judged attempts "
           "(status `completed`). Cases an arm cannot be compared on (no sealed attempt, an infrastructure failure, "
           "an episode the benchmark voided, a pair that is not comparable) leave the comparison for every arm and "
           "are listed under each benchmark.", ""]
    for note in tables["notes"]:
        out.append(f"> Note: {_md(note, 1000)}")
    declared = "declared in the matrix lock" if tables["analysis"].get("declared") else "not declared; the default"
    out += ["## Cross-benchmark summary", "",
            f"Primary basis: **{primary}** ({declared}). Success per condition over the cases every planned "
            "condition can be compared on (Compared), Wilson 95% CI; Δ in percentage points over each pair's "
            "comparable cases, with the exact McNemar p and the number of pairs.", ""]
    out += _summary_table(tables["summary"], primary)
    out += ["", f"### Sensitivity: the {other} basis", "", "The same table on the other basis; not the result.", ""]
    out += _summary_table(tables["summary"], other)
    scored = [item for item in tables["summary"] if item.get("scored") and item.get("score_deltas")]
    if scored:
        out += ["", "### Native score (scored benchmarks)", "",
                f"Paired native score per case on the primary basis ({primary}; a non-completed attempt of class policy "
                "scores 0 on the planned basis), over the same comparable pairs as the success deltas: exact "
                "sign-flip p on the score differences, exact Wilcoxon signed-rank p (secondary), bootstrap 95% CI of "
                "the mean difference.", ""] + SCORE_HEADER
        for item in scored:
            out += _score_rows(item["title"], item["score_deltas"], item["roles_active"], primary)
    out.append("")
    for name, table in tables["benchmarks"].items():
        out += render_benchmark(table)
    if tables.get("models"):
        from .models import render_models
        out += render_models(tables["models"], primary)
    out += ["## Definitions", ""] + [f"- **{key}**: {value}" for key, value in tables["definitions"].items()]
    return "\n".join(out) + "\n"


def render_benchmark(table: Mapping[str, Any]) -> list[str]:
    out = [f"## {_md(table['title'])}", ""]
    rows = table["cases"]
    if not rows:
        return out + ["No campaign directories were found for this benchmark.", ""]
    scored = table["scored"]
    roles = table.get("roles_active") or list(ROLE_LABELS)[:3]  # the conditions this benchmark planned
    for role in roles:
        ids = ", ".join(f"`{item}`" for item in table["conditions"][role]["condition_ids"]) or "not planned"
        out.append(f"- **{_header(table, role)}** ({ids})")
    agg = table["aggregates"]
    out += ["", f"{len(rows)} case(s); " + "; ".join(
        f"{ROLE_LABELS[r]}: {agg[r]['planned']} planned, {agg[r]['judged']} judged" for r in roles) + ".", ""]
    if table.get("provenance"):
        out += [f"Provenance: {_md(table['provenance']['statement'], 2000)}.", ""]
    out += ["### Outcomes", "",
            "| Case | Domain | Task | " + " | ".join(ROLE_LABELS[r] for r in roles) + " | " +
            " | ".join(f"Parity {PARITY_LABELS[key]}" for key in pair_keys(rows)) + " |",
            "|---|---|---|" + "---|" * len(roles) + "---|" * len(pair_keys(rows))]
    for row in rows:
        case = row["case_id"] + (" (pilot)" if row["case_role"] == "pilot" else "")
        if len({item["seed"] for item in rows if item["case_id"] == row["case_id"]}) > 1:
            case += f" seed {row['seed']}"
        out.append(f"| {_md(case)} | {_md(row['domain'])} | {_md(row['task'], 60)} | " +
                   " | ".join(_md(outcome_text(row["cells"][r], scored)) for r in roles) + " | " +
                   " | ".join(_md(parity_text(row[key]), 200) for key in pair_keys(rows)) + " |")
    if table.get("determinism"):
        out += ["", f"> Determinism: {table['determinism']}"]  # a module constant, outside any table
    out += ["", "### Episode detail", "",
            "| Case | Condition | Status | Native | " + ("Score | " if scored else "") +
            "Steps | Wall s | Escalations (by reason) | Codex calls | Codex tokens | Reason |",
            "|---|---|---|---|" + ("---:|" if scored else "") + "---:|---:|---|---:|---:|---|"]
    for row in rows:
        for role in roles:
            cell = row["cells"][role]
            if cell["status"] == NOT_PLANNED:
                continue
            native = {True: "✓", False: "✗"}.get(cell["native_success"], "—")
            hybrid = role in ("oeh_hybrid", "oeh_review")  # both consult a hosted GPT
            out.append(f"| {_md(row['case_id'])} | {ROLE_LABELS[role]} | {cell['status']} | {native} | " +
                       (f"{_num(cell['score'], 2)} | " if scored else "") +
                       f"{_num(cell['native_steps'])} | {_num(cell['wall_seconds'], 0)} | "
                       f"{_md(_escalation_text(cell))} | "
                       f"{_num(cell['codex_calls']) if hybrid else '—'} | "
                       f"{_num(cell['codex_tokens']) if hybrid else '—'} | "
                       f"{_md(cell['status_reason'] if not cell['judged'] else None, 100)} |")
    out += ["", "### Success rates", "",
            "| Condition | Planned | Judged | Success (judged) [95% CI] | Success (planned) [95% CI] | " +
            " | ".join(STATUSES[1:]) + " | Native ✓ not counted |" + (" Mean score (judged) | Mean score (planned) |"
                                                                      if scored else ""),
            "|---|---:|---:|---|---|" + "---:|" * (len(STATUSES) - 1) + "---:|" + ("---:|---:|" if scored else "")]
    for role in roles:
        a = agg[role]
        out.append(f"| {ROLE_LABELS[role]} | {a['planned']} | {a['judged']} | "
                   f"{_rate(a['successes'], a['judged'], a['ci_judged'])} | "
                   f"{_rate(a['successes'], a['planned'], a['ci_planned'])} | " +
                   " | ".join(str(a["status_counts"][s]) for s in STATUSES[1:]) +
                   f" | {a['native_success_not_counted']} |" +
                   (f" {_num(a['mean_score_judged'], 2)} (n={a['score_n']}) | {_num(a['mean_score_planned'], 2)} |"
                    if scored else ""))
    primary = table.get("primary_basis", "planned")
    out += ["", "### Paired deltas", "",
            f"The primary basis is **{primary}**; the other basis is a sensitivity check. Excluded cases are listed "
            "under \"Left out of the comparisons\"; unchecked pairs had no declared comparison of the two conditions, "
            "so only their case, not their setup, is known to match.", "",
            "| Comparison | Basis | Pairs | Excluded | Unchecked | Rate A | Rate B | Δ (B−A) | A only | B only | "
            "p (exact McNemar) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in (d for d in table["deltas"] if d["b"] in roles and d["a"] in roles):
        basis = f"**{d['basis']}** (primary)" if d["basis"] == primary else d["basis"]
        out.append(f"| {ROLE_LABELS[d['b']]} − {ROLE_LABELS[d['a']]} | {basis} | {d['pairs']} | "
                   f"{len(d.get('excluded', []))} | {d.get('unchecked_pairs', 0)} | {_pct(d['rate_a'])} | "
                   f"{_pct(d['rate_b'])} | {_signed(d['delta'])} | "
                   f"{d['a_only']} | {d['b_only']} | {_p(d['p_exact'])} |")
    if table.get("score_deltas"):
        out += ["", "### Paired native scores", ""] + SCORE_HEADER + _score_rows(
            table["title"], table["score_deltas"], roles, None, primary)
        out += ["", "### Native score by task", "",
                f"Mean native score ×100 per task (the panel's domain) and condition on the {primary} basis, over the "
                "condition's cases that are neither missing nor excluded; n in parentheses.", "",
                "| Task | Cases | " + " | ".join(ROLE_LABELS[r] for r in roles) + " |", "|---|---:|" + "---|" * len(roles)]
        for entry in table["scores_by_task"][primary]:
            out.append(f"| {_md(entry['task'])} | {entry['cases']} | " + " | ".join(
                f"{_score100(entry[r]['mean'])} ({entry[r]['n']})" for r in roles) + " |")
    left_out = sorted({(item["case_id"], item["seed"], f"{ROLE_LABELS[d['b']]} − {ROLE_LABELS[d['a']]}",
                        item["reason"]) for d in table["deltas"] if d["basis"] == "planned"
                       for item in d.get("excluded", [])})
    if left_out:
        out += ["", "### Left out of the comparisons", "",
                "| Case | Seed | Comparison | Reason |", "|---|---:|---|---|"]
        out += [f"| {_md(case)} | {seed} | {label} | {_md(reason, 200)} |" for case, seed, label, reason in left_out]
    out += ["", "### Failure classes", "",
            "Why planned attempts did not complete (seal.json `failure_class`): policy counts against the arm; "
            "infrastructure (the attempt never started, was killed from outside, its simulator lost the GPU, a hosted "
            "model's provider refused the operator's key, model or budget, or its evidence was unreadable) and "
            "benchmark_void leave the case out for every arm, as do harness (the evaluator raised, or the policy "
            "server could serve no episode and took no native step) and cleanup_lost (the official episode ended, "
            "then OEH's cleanup lost the native result). Runner issues: attempts judged on a "
            "valid native result although the run itself had a problem (non-zero exit, wall clock, watch).", "",
            "| Condition | " + " | ".join(FAILURE_CLASSES) + " | missing | runner issues |",
            "|---|" + "---:|" * (len(FAILURE_CLASSES) + 2)]
    for role in roles:
        a = agg[role]
        if not a["planned"]:
            continue
        out.append(f"| {ROLE_LABELS[role]} | " + " | ".join(str(a["failure_classes"][name]) for name in FAILURE_CLASSES)
                   + f" | {a['status_counts']['missing']} | {a['runner_issues']} |")
    out += ["", "### Harness actions, exclusions and compute per arm", "",
            "What the harness did in place of the model, summed over each arm's planned attempts (holds and "
            "fallbacks are review-runtime rows; teacher, model and cleanup failures are failed calls), how many "
            "attempts each excluded class removed, and whether each attempt's live GPU and driver matched the "
            "declared compute.", "",
            "| Condition | Holds | Fallbacks | Teacher failures | Model failures | Cleanup failures | "
            "Episodes with any | Excluded | Compute matched / differs / not observed |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for role in roles:
        a = agg[role]
        if not a["planned"]:
            continue
        acts, checks = a["harness_actions"], a["compute_checks"]
        excluded = ", ".join(f"{name} {a['failure_classes'][name]}" for name in FAILURE_CLASSES
                             if name in EXCLUDED_CLASSES and a["failure_classes"][name]) or "none"
        out.append(f"| {ROLE_LABELS[role]} | {acts['holds']} | {acts['fallbacks']} | {acts['teacher_failures']} | "
                   f"{acts['model_failures']} | {acts['cleanup_failures']} | {a['harness_action_episodes']} | "
                   f"{excluded} | {checks['matched']} / {checks['differs']} / {checks['not_observed']} |")
    excluded_rows = [(role, item) for role in roles for item in table.get("arm_exclusions", {}).get(role, [])]
    if excluded_rows:
        out += ["", "Excluded attempts, with the native step each ended at:", "",
                "| Condition | Case | Seed | Class | Native steps | Reason |", "|---|---|---:|---|---:|---|"]
        out += [f"| {ROLE_LABELS[role]} | {_md(item['case_id'])} | {item['seed']} | {item['failure_class']} | "
                f"{_num(item['native_steps'])} | {_md(item['reason'], 200)} |" for role, item in excluded_rows]
    out += ["", "### By domain", "",
            "Successes / judged / planned per condition.", "",
            "| Domain | Cases | " + " | ".join(ROLE_LABELS[r] for r in roles) + " |",
            "|---|---:|" + "---|" * len(roles)]
    for item in table["domains"]:
        out.append(f"| {_md(item['domain'])} | {item['cases']} | " + " | ".join(
            f"{item[r]['successes']} / {item[r]['judged']} / {item[r]['planned']}" for r in roles) + " |")
    if len(table.get("computes") or []) > 1:
        out += ["", "### By compute identity", "",
                "Each attempt counts under the GPU model and driver it ran on (alternative locks of one plan); "
                "successes / judged / planned per condition.", "",
                "| Compute | " + " | ".join(ROLE_LABELS[r] for r in roles) + " |", "|---|" + "---|" * len(roles)]
        for item in table["computes"]:
            out.append(f"| {_md(item['compute'])} | " + " | ".join(
                f"{item[r]['successes']} / {item[r]['judged']} / {item[r]['planned']}" for r in roles) + " |")
    out += ["", "### Parity diagnostics: direct vs OEH fast", "",
            "Diagnostics from the report's pair logic, not outcomes: `matched` requires equal frozen settings, "
            "equal effective OpenWAM arguments when both entry points reported them, the same layout and "
            "initial observation (RoboDojo: its state without camera images), and two completed attempts.", "",
            "| Case | Pair status | Runtime config | max \\|Δaction\\| | Within tolerance | Exact |",
            "|---|---|---|---:|---|---|"]
    for row in rows:
        parity = row["parity"]
        if parity is None:
            out.append(f"| {_md(row['case_id'])} | no direct/OEH-fast comparison | — | — | — | — |")
            continue
        delta = parity.get("max_abs_action_delta")
        out.append(f"| {_md(row['case_id'])} | {_md(parity_text(parity, runtime=False))} | "
                   f"{parity['runtime_config']} | {'—' if delta is None else f'{delta:.3g}'} | "
                   f"{_yes(parity.get('within_tolerance'))} | {_yes(parity.get('exact'))} |")
    if table.get("unpaired"):
        out += ["", "### Pairs that do not match", "",
                "Every planned pair of conditions that is not a matched pair (same seed, layout and initial state, "
                "equal frozen settings, both attempts completed), with the reason. A pair that is not comparable "
                "(a different setup) leaves the paired deltas; one that differs only in an attempt's outcome stays.", "",
                "| Case | Seed | Pair | Status | Reason |", "|---|---:|---|---|---|"]
        for item in table["unpaired"]:
            out.append(f"| {_md(item['case_id'])} | {item['seed']} | {item['pair']} | {_md(item['status'])} | "
                       f"{_md(item['reason'], 300)} |")
    esc = table["escalation"]
    if esc["episodes"]:
        out += ["", "### Hybrid escalations and Codex usage", "",
                f"{esc['episodes']} hybrid episode(s) ran, {esc['episodes_escalated']} escalated at least once; "
                f"Codex calls per episode mean {_num(esc['codex_calls_mean'], 1)}, max {_num(esc['codex_calls_max'])}; "
                f"Codex tokens (fully reported episodes) {_num(esc['codex_tokens_total'])}; "
                f"episodes with incomplete usage: {esc['codex_usage_unknown_episodes']}; "
                f"Codex call time (fully timed episodes) {_seconds(esc['codex_call_ms_total'])} in total, "
                f"{_seconds(esc['codex_call_ms_mean'])} per call; episodes with untimed Codex calls: "
                f"{esc['codex_timing_unknown_episodes']}.", "",
                "| Reason | Escalations | Denied (call budget) |", "|---|---:|---:|"]
        reasons = sorted(set(esc["by_reason"]) | set(esc["denied_by_reason"]))
        for reason in reasons:
            out.append(f"| {_md(reason)} | {esc['by_reason'].get(reason, 0)} | "
                       f"{esc['denied_by_reason'].get(reason, 0)} |")
        if not reasons:
            out.append("| (none) | 0 | 0 |")
    if table.get("set_aside"):
        out += ["", "### Set-aside attempts (retry ledger)", "",
                "Every attempt kept outside a case's attempts/ (interrupted/, superseded-*, or moved by hand), with its "
                "own seal. A condition listed here was run again; the tables count only the attempt in attempts/.", "",
                "| Case | Folder | Attempt | Condition | Status | Class | Native |", "|---|---|---|---|---|---|---|"]
        for item in table["set_aside"]:
            native = {True: "✓", False: "✗"}.get(item.get("native_success"), "—")
            out.append(f"| {_md(item['case_id'])} | {_md(item['folder'])} | {_md(item['attempt'], 80)} | "
                       f"{_md(item['condition'])} | {item['status']} | {item['failure_class'] or '—'} | {native} |")
    notes = [f"{row['case_id']}: the interruption was under {row['set_aside_elsewhere']['campaign']} and the case was "
             f"run under another compute identity" for row in rows if row.get("set_aside_elsewhere")]
    if notes:
        out += [""] + [f"> {_md(note, 1000)}" for note in notes]
    return out + [""]


def _csv_value(value: Any) -> Any:
    if isinstance(value, dict):
        return ";".join(f"{k}:{v}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    return "" if value is None else value


CELL_FIELDS = ("condition_id", "status", "outcome", "native_success", "score", "native_steps", "wall_seconds",
               "escalations_total", "escalations", "escalations_denied", "codex_calls", "codex_tokens",
               "codex_call_ms", "status_reason", "attempt_id", "compute", "failure_class", "runner_issue",
               "harness_actions", "compute_observed", "compute_check", "net_wall_seconds", "serving")


def write_csv(table: Mapping[str, Any], wide: Path, long: Path) -> None:
    """``wide``: one row per case with every condition's fields and both parity pairs (``parity_*`` 1↔2,
    ``parity_2_3_*``); ``long``: one row per planned attempt."""
    head = ("benchmark", "case_id", "case_role", "domain", "task", "seed")
    roles = table.get("roles_active") or list(ROLES[:3])  # the conditions this benchmark planned
    keys = pair_keys(table["cases"])
    parity = tuple(f"{key}_{field}" for key in keys for field in PARITY_FIELDS)
    with wide.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(head + tuple(f"{role}_{field}" for role in roles for field in CELL_FIELDS) + parity)
        for row in table["cases"]:
            writer.writerow([_csv_value(row[key]) for key in head] +
                            [_csv_value(row["cells"][role][field]) for role in roles for field in CELL_FIELDS] +
                            [_csv_value((row[key] or {}).get(field))
                             for key in keys for field in PARITY_FIELDS])
    with long.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(head + ("role",) + CELL_FIELDS + ("judged", "counts_as_success", "native_steps_source"))
        for row in table["cases"]:
            for role in roles:
                cell = row["cells"][role]
                writer.writerow([_csv_value(row[key]) for key in head] + [role] +
                                [_csv_value(cell[field]) for field in CELL_FIELDS] +
                                [cell["judged"], cell["counts_as_success"], _csv_value(cell["native_steps_source"])])


def write_tables(tables: dict[str, Any], out: Path, *, figures: bool = True) -> dict[str, Any]:
    """Write tables.md, tables.json, per-benchmark CSVs and (optionally) figures under ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables["benchmarks"].items():
        if table["cases"]:
            write_csv(table, out / f"{name}.csv", out / f"{name}-attempts.csv")
            written += [str(out / f"{name}.csv"), str(out / f"{name}-attempts.csv")]
    def dump():
        (out / "tables.json").write_text(json.dumps(tables, indent=2, sort_keys=False, allow_nan=False) + "\n",
                                         encoding="utf-8")
    # The tables first: a figure that fails must not cost the results (a review campaign's roles once crashed here).
    tables["figures"] = {"skipped": "disabled with --no-figures" if not figures else "not rendered yet", "written": []}
    dump()
    if figures:
        from .figures import render_figures
        try:
            tables["figures"] = render_figures(tables, out / "figures")
        except Exception as exc:  # noqa: BLE001 - the figures are optional; the tables stand without them
            tables["figures"] = {"skipped": f"rendering failed: {type(exc).__name__}: {exc}", "written": []}
        dump()
    (out / "tables.md").write_text(render_markdown(tables) + _figure_section(tables["figures"], out), encoding="utf-8")
    written += [str(out / "tables.md"), str(out / "tables.json")] + list(tables["figures"].get("written", []))
    return {"written": written, "figures": tables["figures"]}


def _figure_section(figures: Mapping[str, Any], out: Path) -> str:
    if figures.get("skipped"):
        return f"\n## Figures\n\nFigures skipped: {figures['skipped']}\n"
    pngs = [Path(path) for path in figures.get("written", []) if path.endswith(".png")]
    if not pngs:
        return ""
    return "\n## Figures\n\n" + "\n".join(f"![{path.stem}]({path.relative_to(out)})" for path in pngs) + "\n"


DETERMINISM["robocasa365"] = (
    "RoboCasa365 runs on MuJoCo. The native seed reseeds the kitchen environment's own RNG at reset (the gym wrapper's "
    "env.reset(seed)), which draws the kitchen layout and style and the scene; the scene build's one draw from the "
    "process-global NumPy RNG (the counters' collision-geom colours) is invisible to the cameras, since robosuite "
    "hides collision geoms. A matched pair is therefore expected to start in the same kitchen (`actual_layout`: seed, "
    "layout, style) from a byte-identical initial observation; not yet observed on the campaign pod. The review arm "
    "executes reviewed chunks, so action parity with the direct arm is not expected.")


# EBench (oeh_eval.ebench): GenManip on Isaac Sim 4.1.
DETERMINISM["ebench"] = (
    "EBench runs GenManip on Isaac Sim 4.1 (PhysX, RTX rendering), whose physics and rendering are not known to be "
    "reproducible run to run (RoboDojo's Isaac Sim renders one state to different pixels). Each case's scene is the "
    "recorded layout of its GenManip seed (saved/tasks/<task>/<seed>/meta_info.pkl, hashed into `actual_layout`), so "
    "pairs match on the seed and that layout; the initial observation and state hashes and action parity are "
    "diagnostics. Not yet observed on the campaign pod.")
