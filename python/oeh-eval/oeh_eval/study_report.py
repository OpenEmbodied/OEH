"""A study's results: the eval/stable tables plus the card's own analysis, and the index of its trajectories.

Everything is read from the sealed records through ``oeh_eval.tables.build_tables`` (which validates every record
and computes each cell's status and success); this module only pairs the card's arms and adds:

- per arm: success on the card's basis (planned: an attempt that did not complete counts as no success; judged:
  completed attempts only) with Wilson intervals, every status counted, time over all attempts and over successful
  attempts separately, recorded model tokens;
- per comparison: the paired 2x2 table, the difference with Newcombe's paired interval, the exact McNemar p, the
  same difference with a bootstrap interval that resamples whole tasks, the per-task differences and a sign test over
  tasks, the paired score difference; and whether the card's goal (superiority by effect_pp, or equivalence within
  ±effect_pp) is supported;
- ``trajectories/index.jsonl``: one row per planned attempt tying the attempt directory to the study, card, lock,
  case, task, layout, seed, arm, model and checkpoint hashes, compute, code and result.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from . import paired, study_stats
from .console import Console, attempt_seconds, read_seal, utc
from .record import RERUN_CLASSES, sha_file

REPORT_SCHEMA = "oeh.eval.study_report.v1"
INDEX_SCHEMA = "oeh.eval.trajectory_index.v1"
NOT_PLANNED = "not_planned"
# Pair statuses (oeh_eval.report._pair) that mean the two attempts did not start from the same case: fixed before
# any outcome, so leaving such a pair out of the comparison selects on nothing the arms did. Listed, never hidden.
BROKEN_PAIRS = frozenset({"configuration_mismatch", "runtime_config_mismatch", "layout_mismatch", "seed_mismatch",
                          "initial_observation_mismatch", "initial_state_mismatch"})
CONFIGURATION_PAIRS = frozenset({"configuration_mismatch", "runtime_config_mismatch"})
PARITY_KEYS = {frozenset(("direct", "oeh_fast")): "parity", frozenset(("oeh_fast", "oeh_hybrid")): "parity_2_3",
               frozenset(("direct", "oeh_hybrid")): "parity_1_3"}


def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def _pp(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:+.1f} pp"


def _interval(pair: Sequence[float] | None, unit: str = "pp") -> str:
    if not pair:
        return "—"
    if unit in ("pp", "points"):
        return f"[{100 * pair[0]:+.1f}, {100 * pair[1]:+.1f}] {unit}"
    if unit == "score":
        return f"[{pair[0]:+.3f}, {pair[1]:+.3f}]"
    return f"[{100 * pair[0]:.1f}%, {100 * pair[1]:.1f}%]"


def failure_class(row: Mapping[str, Any], cell: Mapping[str, Any]) -> str | None:
    """Why a non-completed attempt ended, by eval/stable's own rule (report._failure_class on the seal): None for a
    completed, missing or unplanned cell; ``infrastructure``, ``policy`` or ``benchmark_void`` otherwise."""
    if cell.get("status") in (NOT_PLANNED, "completed", "missing"):
        return None
    if cell.get("failure_class") is not None:  # tables cells carry it since eval/stable 2f5e684
        return cell["failure_class"]
    seal = None
    if row.get("campaign") and cell.get("attempt_id"):
        seal = read_seal(Path(row["campaign"]) / "attempts" / cell["attempt_id"])
    try:
        from .report import _failure_class as rule  # the rule report rows use (status as the tables computed it)
    except ImportError:  # an eval/stable before failure classes
        rule = None
    if rule is not None and seal is not None:
        return rule(seal, cell["status"])
    return "infrastructure" if cell.get("status") == "preflight_failed" else "policy"


def _exclusion_rule():
    """eval/stable's own reason a case leaves a paired comparison (tables._exclusion, 2f5e684: a missing attempt,
    an infrastructure or benchmark-void attempt in either arm, a pair that is not comparable), or None before it."""
    try:
        from .tables import exclusion_reason
        return exclusion_reason
    except ImportError:
        pass
    try:
        from .tables import _exclusion
    except ImportError:
        return None
    return _exclusion


# A pair leaves the comparison for every arm, whatever its outcomes, when an attempt of it was voided by the benchmark
# (panel60: "record and exclude native-invalid cases") or ended for an infrastructure cause (rerun the attempt).
EXCLUDING_CLASSES = ("benchmark_void", "infrastructure", "harness", "cleanup_lost")


def reruns_exhausted(row: Mapping[str, Any], roles: Sequence[str], limit: int) -> bool:
    """Every cell of ``roles`` still sealed in a rerun class has been set aside by --rerun-infrastructure at least
    ``limit`` times (the tables' retry ledger: superseded-infra/ copies of that condition's attempt). In a
    continuation, the tries the studies it continues lost to infrastructure count too: their own set-aside copies
    (in the ledger) and the attempts they sealed in a rerun class (the row's replicates of that role; a stuck cell is
    counted from the last study that tried it, so every replicate of its role is an earlier try)."""
    def tries(role: str, cell: Mapping[str, Any]) -> int:
        return (sum(item.get("folder") == "superseded-infra" and item.get("condition") == cell.get("condition_id")
                    for item in row.get("set_aside") or ()) +
                sum(item["role"] == role and item["other"].get("failure_class") in RERUN_CLASSES
                    for item in row.get("replicates") or ()))
    stuck = [(role, row["cells"][role]) for role in roles
             if failure_class(row, row["cells"][role]) in RERUN_CLASSES]
    return bool(stuck) and all(tries(role, cell) >= limit for role, cell in stuck)


def _cells(rows: Sequence[Mapping[str, Any]], role: str) -> list[Mapping[str, Any]]:
    return [row["cells"][role] for row in rows if row["cells"][role]["status"] != NOT_PLANNED]


def arm_summary(rows: Sequence[Mapping[str, Any]], role: str, basis: str) -> dict[str, Any]:
    cells = _cells(rows, role)
    judged = [cell for cell in cells if cell["judged"]]
    successes = sum(cell["counts_as_success"] for cell in cells)
    denominator = len(cells) if basis == "planned" else len(judged)
    scores = [cell["score"] for cell in judged if isinstance(cell["score"], (int, float))]
    wall = [cell["wall_seconds"] for cell in cells if isinstance(cell["wall_seconds"], (int, float))]
    wall_success = [cell["wall_seconds"] for cell in cells if cell["counts_as_success"] and
                    isinstance(cell["wall_seconds"], (int, float))]
    net = [cell["net_wall_seconds"] for cell in cells if isinstance(cell.get("net_wall_seconds"), (int, float))]
    net_success = [cell["net_wall_seconds"] for cell in cells if cell["counts_as_success"] and
                   isinstance(cell.get("net_wall_seconds"), (int, float))]
    tokens = [cell["codex_tokens"] for cell in cells if isinstance(cell.get("codex_tokens"), int)]
    return {"planned": len(cells), "judged": len(judged), "successes": successes, "basis": basis,
            "rate": successes / denominator if denominator else None,
            "ci": study_stats.wilson(successes, denominator),
            "rate_planned": successes / len(cells) if cells else None,
            "rate_judged": successes / len(judged) if judged else None,
            "status_counts": dict(sorted(Counter(cell["status"] for cell in cells).items())),
            "mean_score_judged": sum(scores) / len(scores) if scores else None, "scored": len(scores),
            "wall_hours_all_attempts": sum(wall) / 3600 if wall else None,
            "mean_minutes_all_attempts": sum(wall) / len(wall) / 60 if wall else None,
            "mean_minutes_successful": sum(wall_success) / len(wall_success) / 60 if wall_success else None,
            # Net of waiting for a shared OpenWAM service's other sessions (equal to the above when exclusive).
            "mean_net_minutes_all_attempts": sum(net) / len(net) / 60 if net else None,
            "mean_net_minutes_successful": sum(net_success) / len(net_success) / 60 if net_success else None,
            "serving": sorted({str(cell.get("serving") or "exclusive") for cell in cells}),
            "model_tokens_total": sum(tokens) if tokens else None,
            "model_tokens_unknown": sum(cell.get("codex_calls") not in (0, None) and cell.get("codex_tokens") is None
                                        for cell in cells),
            # A valid native success sealed as another status (aborted after judgment, invalid evidence) counts as no
            # success on both bases; it is shown so that the ending, not the policy, can be checked.
            "native_success_not_counted": sum(cell["native_success"] is True and not cell["judged"] for cell in cells),
            "failure_classes": dict(sorted(Counter(str(failure_class(row, row["cells"][role]))
                                                   for row in rows if row["cells"][role]["status"]
                                                   not in (NOT_PLANNED, "completed")).items())),
            "not_completed": [{"case_id": row["case_id"], "seed": row["seed"], "status": row["cells"][role]["status"],
                               "reason": row["cells"][role]["status_reason"]}
                              for row in rows if row["cells"][role]["status"] not in (NOT_PLANNED, "completed")]}


def comparison_summary(rows: Sequence[Mapping[str, Any]], reference: str, treatment: str,
                       item: Mapping[str, Any], design: Mapping[str, Any], *,
                       labels: tuple[str, str] | None = None, basis_override: str | None = None,
                       score_delta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``reference`` and ``treatment`` are the tables' condition roles; ``labels`` the card's arm ids."""
    basis, alpha = (basis_override or design["basis"]), design["alpha"]
    pairs, by_task, broken, left_out, scores = [], {}, [], [], []
    key = PARITY_KEYS.get(frozenset((reference, treatment)))
    rule = _exclusion_rule()
    for row in rows:
        ref, trt = row["cells"][reference], row["cells"][treatment]
        if NOT_PLANNED in (ref["status"], trt["status"]):
            continue
        if rule is not None:
            reason = rule(row, treatment, reference)
            if reason:
                entry = {"case_id": row["case_id"], "seed": row["seed"], "reason": reason}
                if reason.startswith("pair "):
                    broken.append({**entry, "status": reason[len("pair "):]})
                else:
                    left_out.append({**entry, "failure_class": _reason_class(reason)})
                continue
        else:
            status = ((row.get(key) or {}).get("status")) if key else None
            if status in BROKEN_PAIRS:
                broken.append({"case_id": row["case_id"], "seed": row["seed"], "status": status})
                continue
            classes = {failure_class(row, ref), failure_class(row, trt)}
            excluded = next((name for name in EXCLUDING_CLASSES if name in classes), None)
            if excluded:
                left_out.append({"case_id": row["case_id"], "seed": row["seed"], "failure_class": excluded})
                continue
        if basis == "judged" and not (ref["judged"] and trt["judged"]):
            continue
        pair = (bool(trt["counts_as_success"]), bool(ref["counts_as_success"]))
        pairs.append(pair)
        task = str(row.get("domain") or "(unknown)")  # the tables' task key
        by_task.setdefault(task, []).append(pair[0] - pair[1])
        scores.append((task, _score(trt) - _score(ref)))
    n = len(pairs)
    both = sum(t and r for t, r in pairs)
    treatment_only = sum(t and not r for t, r in pairs)
    reference_only = sum(r and not t for t, r in pairs)
    neither = n - both - treatment_only - reference_only
    difference = (treatment_only - reference_only) / n if n else None
    z95 = study_stats.Z95
    ci95 = study_stats.newcombe_paired(both, treatment_only, reference_only, neither, z95)
    p_value = study_stats.mcnemar_exact(treatment_only, reference_only) if n else None
    tasks = {task: {"cases": len(values), "difference": sum(values) / len(values)} for task, values in by_task.items()}
    positive = sum(entry["difference"] > 0 for entry in tasks.values())
    negative = sum(entry["difference"] < 0 for entry in tasks.values())
    cluster = _task_ci(list(by_task.values()))
    effect = item["effect_pp"] / 100
    if item["goal"] == "superiority":
        supported = bool(n and p_value is not None and p_value < alpha and difference > 0)
        if not n:
            verdict = "no valid pairs"
        else:
            verdict = (f"{'supported' if supported else f'not supported at alpha {alpha}'}: {_pp(difference)} "
                       f"(95% CI {_interval(ci95)}), exact McNemar p = {_p(p_value)}")
            if ci95 and ci95[1] < effect:
                verdict += f"; the interval excludes the planned +{item['effect_pp']} pp"
    else:
        z_tost = study_stats._z(1 - alpha)
        ci_tost = study_stats.newcombe_paired(both, treatment_only, reference_only, neither, z_tost)
        supported = bool(ci_tost and -effect < ci_tost[0] and ci_tost[1] < effect)
        verdict = (f"{'supported' if supported else 'not shown'}: the {100 * (1 - 2 * alpha):.0f}% interval "
                   f"{_interval(ci_tost)} {'lies within' if supported else 'is not within'} ±{item['effect_pp']} pp"
                   if n else "no pairs")
    score_result = _score_block(scores, item, design, basis, score_delta)
    if design.get("metric") == "score":
        verdict, supported = _score_verdict(score_result, item, design)
    configuration = sorted({entry["status"] for entry in broken} & CONFIGURATION_PAIRS)
    if configuration:
        supported = False
        verdict = (f"INVALID: {len([e for e in broken if e['status'] in CONFIGURATION_PAIRS])} pair(s) ran different "
                   f"configurations ({', '.join(configuration)}); fix the matrix and rerun, no conclusion. " + verdict)
    elif broken:
        verdict += f"; {len(broken)} pair(s) left out because the arms did not start from the same case"
    voided = sum(item["failure_class"] == "benchmark_void" for item in left_out)
    limit = design.get("max_infrastructure_reruns")
    if limit is not None:
        by_case = {(row["case_id"], row["seed"]): row for row in rows}
        for entry in left_out:
            row = by_case.get((entry["case_id"], entry["seed"]))
            if entry["failure_class"] in RERUN_CLASSES and row is not None:
                entry["reruns_exhausted"] = reruns_exhausted(row, (reference, treatment), limit)
    exhausted = sum(bool(item.get("reruns_exhausted")) for item in left_out)
    # Every class --rerun-infrastructure reruns (infrastructure, harness, cleanup_lost) leaves the pair waiting, unless
    # the card's design.max_infrastructure_reruns is spent: then the pair is out for good.
    waiting = sum((item["failure_class"] in RERUN_CLASSES and not item.get("reruns_exhausted")) or
                  item["failure_class"] == "missing" for item in left_out)
    if voided:
        verdict += f"; {voided} pair(s) left out because the benchmark voided an episode (panel rule)"
    if exhausted:
        verdict += (f"; {exhausted} pair(s) left out for every arm after {limit} infrastructure rerun(s) "
                    "(design.max_infrastructure_reruns)")
    if waiting:
        verdict += f"; INTERIM: {waiting} pair(s) wait for a sealed attempt or a rerun (--rerun-infrastructure)"
    reference_label, treatment_label = labels or (reference, treatment)
    return {"treatment": treatment_label, "reference": reference_label, "goal": item["goal"],
            "effect_pp": item["effect_pp"],
            "basis": basis, "pairs": n, "both": both, "treatment_only": treatment_only,
            "reference_only": reference_only, "neither": neither, "discordant": treatment_only + reference_only,
            "difference": difference, "ci95_newcombe": ci95, "p_mcnemar_exact": p_value,
            "ci95_task_bootstrap": cluster, "tasks": dict(sorted(tasks.items())),
            "tasks_better": positive, "tasks_worse": negative, "tasks_equal": len(tasks) - positive - negative,
            "p_sign_tasks": study_stats.sign_test(positive, negative) if tasks else None,
            "metric": design.get("metric", "success"), "score_primary": score_result,
            "broken_pairs": broken, "left_out": left_out, "waiting_for_rerun": waiting,
            "supported": supported and not waiting, "verdict": verdict}


def summarize(planned: Mapping[str, Any], tables: Mapping[str, Any]) -> dict[str, Any]:
    card = planned["card"]
    design = card["design"]
    table = tables["benchmarks"].get(planned["benchmark"])
    if table is None:
        raise ValueError(f"the tables hold no {planned['benchmark']} results")
    rows = table["cases"]
    roles = planned["condition_roles"]
    missing = sum(row["cells"][role]["status"] == "missing" for row in rows for role in set(roles.values()))
    arms = {arm: arm_summary(rows, roles[arm], design["basis"]) for arm in planned["arms"]}
    comparisons = []
    other = "judged" if design["basis"] == "planned" else "planned"
    for item in design["comparisons"]:
        arguments = (rows, roles[design["reference"]], roles[item["treatment"]], item, design)
        labels = (design["reference"], item["treatment"])
        def score_delta(basis: str) -> Mapping[str, Any] | None:
            return next((d for d in table.get("score_deltas", []) if d.get("b") == roles[item["treatment"]] and
                         d.get("a") == roles[design["reference"]] and d.get("basis") == basis), None)
        primary = comparison_summary(*arguments, labels=labels, score_delta=score_delta(design["basis"]))
        # The other basis, as a labelled sensitivity check, never as a second headline (review finding P0-1).
        sensitivity = comparison_summary(*arguments, labels=labels, basis_override=other,
                                         score_delta=score_delta(other))
        primary["sensitivity"] = {key: sensitivity[key] for key in ("basis", "pairs", "difference", "ci95_newcombe",
                                                                   "p_mcnemar_exact", "treatment_only",
                                                                   "reference_only", "score_primary")}
        # The tables compute the same paired delta; the two must agree case for case (one rule, two readers).
        delta = next((d for d in table.get("deltas", []) if d.get("b") == roles[item["treatment"]] and
                      d.get("a") == roles[design["reference"]] and d.get("basis") == design["basis"]), None)
        primary["tables_delta"] = None if delta is None else {
            key: delta.get(key) for key in ("pairs", "a_only", "b_only", "delta", "p_exact")}
        primary["tables_agree"] = None if delta is None else (
            (delta["pairs"], delta["b_only"], delta["a_only"]) ==
            (primary["pairs"], primary["treatment_only"], primary["reference_only"]))
        headline_agree = primary["score_primary"]["tables_agree"] if design.get("metric") == "score" else \
            primary["tables_agree"]
        if headline_agree is False:
            primary["supported"] = False
            primary["verdict"] = ("NO CONCLUSION: this report and the eval/stable tables count the pairs differently "
                                  "(see the cross-check); report it. " + primary["verdict"])
        comparisons.append(primary)
    waiting = sum(comp["waiting_for_rerun"] for comp in comparisons)
    # The tables stay INTERIM while any attempt is sealed as infrastructure; with design.max_infrastructure_reruns the
    # study is final once every such attempt has spent its reruns (the pairs are out for good, listed).
    limit = design.get("max_infrastructure_reruns")
    study_roles = sorted(set(roles.values()))
    stuck = [row for row in rows if any(failure_class(row, row["cells"][role]) in RERUN_CLASSES
                                        for role in study_roles)]
    out_after_reruns = sorted(row["case_id"] for row in stuck
                              if limit is not None and reruns_exhausted(row, study_roles, limit))
    open_infrastructure = len(stuck) - len(out_after_reruns)
    common = (table.get("common") or {}).get(design["basis"])
    if common is not None:  # per-arm rates over the cases every arm can be compared on (eval/stable 2f5e684)
        for arm, role in ((arm, roles[arm]) for arm in planned["arms"]):
            rate = (common.get("rates") or {}).get(role)
            if rate is not None:
                arms[arm].update(common_cases=common["cases"], common_successes=rate["successes"],
                                 common_rate=rate["rate"], common_ci=rate["ci"])
    tables_basis = (tables.get("analysis") or {}).get("primary_basis")
    return {"schema": REPORT_SCHEMA, "study_id": card["study"]["id"], "question": card["study"]["question"],
            "title": card["study"]["title"], "factor": card["study"]["factor"], "split": card["study"]["split"],
            "generated_utc": utc(), "benchmark": planned["benchmark"], "cases": len({row["case_id"] for row in rows}),
            "tasks": len({row.get("domain") for row in rows}), "missing_attempts": missing,
            "pairs_waiting_for_rerun": waiting,
            "final": missing == 0 and waiting == 0 and (
                not tables.get("interim", False) if limit is None else open_infrastructure == 0),
            "pairs_out_after_reruns": out_after_reruns,
            "tables_primary_basis": tables_basis, "tables_basis_declared": (tables.get("analysis") or {}).get("declared"),
            "design": design, "arms": arms, "comparisons": comparisons,
            "determinism": table.get("determinism"), "provenance": table.get("provenance"),
            "unpaired": table.get("unpaired")}


def study_parts(planned: Mapping[str, Any]) -> list[str]:
    """The studies a continuation pools, the first first: each earlier study's id, then this card's."""
    return [link["id"] for link in planned["continues"]["chain"]] + [planned["card"]["study"]["id"]]


def continuation_summary(planned: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What a continuation (study.continues) pooled: which study each counted attempt comes from, the drivers and
    serving layouts per arm, the pairs whose arms come from different studies, and every replicate's parity. Each
    study is named by its id (tables.build_tables tags every cell with it)."""
    continued = planned["continues"]
    names = study_parts(planned)
    roots = [Path(link["root"]).resolve() for link in continued["chain"]]
    roles = {arm: planned["condition_roles"][arm] for arm in planned["arms"]}

    def part(row: Mapping[str, Any], cell: Mapping[str, Any]) -> str:
        if cell.get("part"):
            return cell["part"]
        campaign = Path(row["campaign"]).resolve()
        return names[next((index for index, root in enumerate(roots) if campaign.is_relative_to(root)), -1)]

    by_compute: Counter = Counter()
    successes: Counter = Counter()
    counted: dict[str, Counter] = {arm: Counter() for arm in roles}
    for row in rows:
        for arm, role in roles.items():
            cell = row["cells"][role]
            if cell["status"] in ("missing", NOT_PLANNED):
                continue
            key = (arm, part(row, cell), cell.get("serving") or "exclusive", cell.get("compute_observed") or "not observed")
            by_compute[key] += 1
            successes[key] += bool(cell.get("counts_as_success"))
            counted[arm][part(row, cell)] += 1
    reference, treatments = planned["card"]["design"]["reference"], \
        [item["treatment"] for item in planned["card"]["design"]["comparisons"]]
    straddling = sorted({row["case_id"] for row in rows for treatment in treatments
                         if part(row, row["cells"][roles[reference]]) != part(row, row["cells"][roles[treatment]])
                         and row["cells"][roles[reference]]["status"] not in ("missing", NOT_PLANNED)
                         and row["cells"][roles[treatment]]["status"] not in ("missing", NOT_PLANNED)})
    replicates = [item for row in rows for item in row.get("replicates") or []]
    rank = {name: index for index, name in enumerate(names)}
    return {"study_id": names[-1],
            "chain": [{"id": link["id"], "lock_sha256": link.get("lock_sha256"), "head": link.get("head")}
                      for link in continued["chain"]],
            "cases_run_here": list(planned["cases"]),
            "counted_by_part": {arm: {where: items[where] for where in sorted(items, key=lambda name: rank[name])}
                                for arm, items in counted.items()},
            "by_compute": [{"arm": arm, "part": where, "serving": serving, "compute": label,
                            "attempts": count, "successes": successes[(arm, where, serving, label)]}
                           for (arm, where, serving, label), count in
                           sorted(by_compute.items(), key=lambda item: (item[0][0], rank[item[0][1]], item[0][2],
                                                                        item[0][3]))],
            "pairs_across_studies": straddling, "replicates": replicates}


def _continuation_lines(summary: Mapping[str, Any]) -> list[str]:
    cont = summary["continuation"]
    single = len(cont["chain"]) == 1
    studies = ", which continues ".join(f"`{link['id']}` (lock sha256 {str(link['lock_sha256'])[:12]}, commit "
                                        f"{str(link['head'])[:12]})" for link in reversed(cont["chain"]))
    lines = ["## Continuation", "",
             f"This study continues {studies}. Every attempt "
             + ("that study" if single else "those studies") + " sealed counts, except a failure awaiting a rerun; "
             f"the {len(cont['cases_run_here'])} case(s) with an arm still to seal ran here, and an arm "
             + ("the earlier study had sealed is counted from it even when it ran again here"
                if single else "is counted from the first study that sealed it, in the order "
                + " → ".join(f"`{link['id']}`" for link in cont["chain"]) + f" → `{cont['study_id']}`, even when "
                "it ran again later") + " (a replicate, below). The driver and the serving layout were not held "
             f"equal between the {'two' if single else len(cont['chain']) + 1} studies (user, 2026-10-08); each "
             "attempt's own are tabled.", "",
             "Counted attempts per arm and study: " + "; ".join(
                 f"{arm} " + ", ".join(f"{count} {where}" for where, count in parts.items())
                 for arm, parts in cont["counted_by_part"].items()) + ".", "",
             "| arm | study | serving | GPU / driver | attempts | successes |", "|---|---|---|---|---|---|"]
    lines += [f"| {item['arm']} | {item['part']} | {item['serving']} | {item['compute']} | {item['attempts']} | "
              f"{item['successes']} |" for item in cont["by_compute"]]
    lines += ["", f"Pairs whose two arms come from different studies: {len(cont['pairs_across_studies'])}"
              + (f" ({', '.join(cont['pairs_across_studies'])})" if cont["pairs_across_studies"] else "") + ".", ""]
    if cont["replicates"]:
        lines += [("Replicates (an arm sealed in both studies; the counted one first)" if single else
                   "Replicates (an arm sealed in more than one study: the counted attempt, then another)")
                  + ". Parity compares what the policy saw and did, not the outcome:", "",
                  "| case | seed | arm role | counted | replicate | same initial image | actions | same actions | "
                  "first divergence |", "|---|---|---|---|---|---|---|---|---|"]
        for item in cont["replicates"]:
            lines.append(
                f"| {item['case_id']} | {item['seed']} | {item['role']} | {item['counted']['part']} "
                f"{item['counted']['status']} | {item['other']['part']} {item['other']['status']} "
                f"({item['other'].get('serving') or 'exclusive'}, {item['other'].get('compute') or '?'}) | "
                + (f"{'yes' if item['initial_observation_identical'] else 'no'} | {item['actions'][0]} / "
                   f"{item['actions'][1]} | {'yes' if item['actions_identical'] else 'no'} | "
                   f"{'—' if item['first_divergence'] is None else item['first_divergence']} |"
                   if item.get("compared") else "— | — | — | — |"))
        lines.append("")
    return lines


def render(summary: Mapping[str, Any]) -> str:
    design = summary["design"]
    lines = [f"# {summary['title']}", "",
             f"Study `{summary['study_id']}` ({summary['question']}), split {summary['split']}, benchmark "
             f"{summary['benchmark']}: {summary['tasks']} tasks, {summary['cases']} cases. Factor: {summary['factor']}.",
             f"Primary metric: {'mean native score' if design.get('metric') == 'score' else 'native success'} on "
             f"the **{design['basis']}** basis "
             + ("(an attempt that did not complete counts as no success, score 0)." if design["basis"] == "planned"
                else "(completed attempts only)."), ""]
    if not summary["final"]:
        lines += [f"**Interim: {summary['missing_attempts']} planned attempt(s) not sealed and "
                  f"{summary.get('pairs_waiting_for_rerun', 0)} pair(s) waiting for a rerun; these "
                  "numbers are not the study's result.**", ""]
    if summary.get("pairs_out_after_reruns"):
        lines += [f"**{len(summary['pairs_out_after_reruns'])} case(s) still ended in an infrastructure failure after "
                  f"the card's {design['max_infrastructure_reruns']} rerun(s) (design.max_infrastructure_reruns) and "
                  f"are left out of every comparison for every arm: {', '.join(summary['pairs_out_after_reruns'])}.**",
                  ""]
    if summary.get("tables_primary_basis") and summary["tables_primary_basis"] != design["basis"]:
        lines += [f"**The lock's primary basis is {summary['tables_primary_basis']}, the card's {design['basis']}: "
                  "the card's comparisons below are on the card's basis.**", ""]
    lines += ["## Arms", "", "Rates over the cases every arm can be compared on (the tables' common set) come first; "
              "the arm's own planned attempts follow.", "",
              "| arm | common-set success (95% CI) | success / own attempts | judged rate | mean score | statuses | "
              "valid success not counted | min/attempt (all) | min/attempt (successes) | model tokens |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, entry in summary["arms"].items():
        statuses = ", ".join(f"{count} {name}" for name, count in entry["status_counts"].items())
        denominator = entry["planned"] if entry["basis"] == "planned" else entry["judged"]
        common_text = (f"{entry['common_successes']}/{entry['common_cases']} = {_pct(entry['common_rate'])} "
                       f"{_interval(entry['common_ci'], '%')}" if entry.get("common_cases") is not None else "—")
        lines.append(f"| {arm} | {common_text} | {entry['successes']}/{denominator} = {_pct(entry['rate'])} "
                     f"{_interval(entry['ci'], '%')} | {_pct(entry['rate_judged'])} | "
                     f"{_score_text(entry['mean_score_judged'])} | "
                     f"{statuses} | {entry['native_success_not_counted']} | {_num(entry['mean_minutes_all_attempts'])} | "
                     f"{_num(entry['mean_minutes_successful'])} | {entry['model_tokens_total'] or '—'} |")
    shared = [(arm, entry) for arm, entry in summary["arms"].items() if "shared" in (entry.get("serving") or [])]
    if shared:
        lines += ["", "Shared OpenWAM serving: minutes per attempt net of waiting for the service's other sessions "
                  "(the time ablations' measure): " + "; ".join(
                      f"{arm} {_num(entry['mean_net_minutes_all_attempts'])} (all), "
                      f"{_num(entry['mean_net_minutes_successful'])} (successes)" for arm, entry in shared) + "."]
    lines += ["", "## Comparisons", ""]
    for comp in summary["comparisons"]:
        unit = "score points" if comp.get("metric") == "score" else "pp"
        lines += [f"### {comp['treatment']} vs {comp['reference']} ({comp['goal']}, {comp['effect_pp']} {unit})", "",
                  f"- Verdict (primary metric: {'mean native score' if comp.get('metric') == 'score' else 'success'}):"
                  f" **{comp['verdict']}**"]
        if comp.get("score_primary") and comp.get("metric") == "score":
            primary = comp["score_primary"]
            lines += [f"- Mean score difference over {primary['pairs']} pairs ({primary['basis']} basis; a policy "
                      f"failure scores 0 on the planned basis): {_signed100(primary['mean_difference'])} points "
                      f"(treatment {_signed100(primary.get('mean_b'), sign=False)}, reference "
                      f"{_signed100(primary.get('mean_a'), sign=False)}); 95% CI (cases) "
                      f"{_interval(primary['ci95_bootstrap'], 'points')}; 95% CI (whole tasks) "
                      f"{_interval(primary['ci95_task_bootstrap'], 'points')}; sign-flip p = "
                      f"{_p(primary['p_sign_flip'])} ({primary.get('sign_flip_method')}); Wilcoxon p = "
                      f"{_p(primary.get('p_wilcoxon'))}. Source: {primary['source']}.",
                      f"- SD of the per-case score difference: {_signed100(primary.get('sd_difference'), sign=False)} "
                      f"points over {primary['own_pairs']} pairs (a pilot sizes the formal study's σ from it).",
                      f"- Cross-check of the score delta: {_score_agree_text(primary)}.",
                      "- Success, secondary:"]
        lines += [
                  f"  Pairs {comp['pairs']}: both succeed {comp['both']}, only {comp['treatment']} "
                  f"{comp['treatment_only']}, only {comp['reference']} {comp['reference_only']}, neither "
                  f"{comp['neither']}.",
                  f"- Difference {_pp(comp['difference'])}; 95% CI (Newcombe, pairs) {_interval(comp['ci95_newcombe'])}; "
                  f"95% CI resampling tasks {_interval(comp['ci95_task_bootstrap'])}; exact McNemar p = "
                  f"{_p(comp['p_mcnemar_exact'])}.",
                  f"- Sensitivity, {comp['sensitivity']['basis']} basis (not the headline): "
                  f"{_pp(comp['sensitivity']['difference'])} over {comp['sensitivity']['pairs']} pairs, 95% CI "
                  f"{_interval(comp['sensitivity']['ci95_newcombe'])}, p = {_p(comp['sensitivity']['p_mcnemar_exact'])}.",
                  f"- Pairs left out (arms did not start from the same case): "
                  f"{_broken_text(comp['broken_pairs'])}.",
                  f"- Pairs left out for every arm (no sealed attempt, infrastructure or harness fault awaiting "
                  f"rerun, benchmark void): {_left_out_text(comp['left_out'])}.",
                  f"- eval/stable tables, same delta: {_agree_text(comp)}.",
                  f"- Tasks: {comp['tasks_better']} better, {comp['tasks_worse']} worse, {comp['tasks_equal']} equal "
                  f"(sign test over tasks p = "
                  f"{_p(comp['p_sign_tasks'])}); cases of one task are "
                  "layouts of that task, not more tasks.",
                  *([] if comp.get("metric") == "score" else [_score_secondary(comp["score_primary"])]), "",
                  "| task | cases | difference |", "|---|---|---|"]
        lines += [f"| {task} | {entry['cases']} | {_pp(entry['difference'])} |" for task, entry in comp["tasks"].items()]
        lines.append("")
    if summary.get("continuation"):
        lines += _continuation_lines(summary)
    lines += ["## Not completed", ""]
    for arm, entry in summary["arms"].items():
        for item in entry["not_completed"]:
            lines.append(f"- {arm} {item['case_id']} seed {item['seed']}: {item['status']} — {item['reason']}")
    if not any(entry["not_completed"] for entry in summary["arms"].values()):
        lines.append("- none")
    if summary.get("determinism"):
        lines += ["", "## Determinism", "", summary["determinism"]]
    return "\n".join(lines) + "\n"


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _score_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _score(cell: Mapping[str, Any]) -> float:
    """A cell's native score, by the tables' own rule (tables._score_value): its score when judged, 1 or 0 by success
    where the benchmark gives none; an attempt that did not complete (a policy failure: excluded classes never reach
    here) scores 0 on the planned basis. Used only for the cross-check."""
    if not cell["judged"]:
        return 0.0
    if isinstance(cell.get("score"), (int, float)):
        return float(cell["score"])
    return 1.0 if cell.get("native_success") else 0.0


def _task_ci(groups: Sequence[Sequence[float]]) -> tuple[float, float] | None:
    """The task bootstrap interval by eval/stable's definition (oeh_eval.paired: resample len(tasks) tasks with
    replacement, pool their pairs, 10,000 draws, seed 20260928, percentiles 2.5/97.5)."""
    return paired.task_bootstrap_mean_ci(groups)


def _bootstrap_level(differences: Sequence[float], level: float) -> tuple[float, float] | None:
    """A case-bootstrap interval at another level, drawn exactly as oeh_eval.paired.bootstrap_mean_ci draws its 95%
    one (same seed, draws, resampling and percentile indices), for the two one-sided tests of an equivalence goal."""
    n, draws = len(differences), paired.BOOTSTRAP_DRAWS
    if n < 2:  # as bootstrap_mean_ci (eval/stable 90d9641): one pair resamples to itself, never a zero-width interval
        return None
    rng = random.Random(paired.SEED)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    tail = (1 - level) / 2
    return means[int(tail * draws)], means[int((1 - tail) * draws) - 1]


def _score_block(values: Sequence[tuple[str, float]], item: Mapping[str, Any], design: Mapping[str, Any],
                 basis: str, delta: Mapping[str, Any] | None) -> dict[str, Any]:
    """The paired score comparison. Headline numbers are the tables' score delta (eval/stable f1eb3e8: exact
    sign-flip and Wilcoxon p, case and task bootstrap CIs); this report's own pairs and mean only check it."""
    differences = [value for _, value in values]
    n = len(differences)
    own_mean = sum(differences) / n if n else None
    # The SD of the per-case difference: what a pilot measures to size the formal study (eval-config.md, "pilot").
    sd = (sum((v - own_mean) ** 2 for v in differences) / (n - 1)) ** 0.5 if n > 1 else None
    result: dict[str, Any] = {"basis": basis, "own_pairs": n, "own_mean_difference": own_mean, "sd_difference": sd}
    if delta is not None:
        result.update(source="eval/stable tables score_deltas", pairs=delta["pairs"], mean_a=delta.get("mean_a"),
                      mean_b=delta.get("mean_b"), mean_difference=delta["mean_difference"],
                      ci95_bootstrap=delta.get("ci"), ci95_task_bootstrap=delta.get("ci_task"),
                      tasks=delta.get("tasks"), p_sign_flip=delta.get("p_sign_flip"),
                      sign_flip_method=delta.get("sign_flip_method"), p_wilcoxon=delta.get("p_wilcoxon"))
        result["tables_agree"] = (delta["pairs"] == n and (
            (delta["mean_difference"] is None and own_mean is None) or
            (delta["mean_difference"] is not None and own_mean is not None and
             abs(delta["mean_difference"] - own_mean) < 1e-9)))
    else:  # roles the tables do not pair (tables.DELTAS): the same functions, computed here and labelled
        by_task: dict[str, list[float]] = {}
        for task, value in values:
            by_task.setdefault(task, []).append(value)
        p_value, method = paired.sign_flip(differences) if n else (None, None)
        result.update(source="study report with oeh_eval.paired (the tables give no score delta for these roles)",
                      pairs=n, mean_difference=own_mean, ci95_bootstrap=paired.bootstrap_mean_ci(differences),
                      ci95_task_bootstrap=_task_ci(list(by_task.values())), tasks=len(by_task),
                      p_sign_flip=p_value, sign_flip_method=method,
                      p_wilcoxon=paired.wilcoxon_signed_rank(differences) if n else None, tables_agree=None)
    if item["goal"] == "equivalence":
        result["ci90_bootstrap"] = _bootstrap_level(differences, 1 - 2 * design["alpha"])
    return result


def _score_verdict(result: Mapping[str, Any], item: Mapping[str, Any], design: Mapping[str, Any]) -> tuple[str, bool]:
    alpha, effect = design["alpha"], item["effect_pp"] / 100
    mean, ci, p_value = result.get("mean_difference"), result.get("ci95_bootstrap"), result.get("p_sign_flip")
    if not result.get("pairs"):
        return "no valid pairs", False
    points = f"{100 * mean:+.1f} score points"
    if item["goal"] == "superiority":
        supported = bool(p_value is not None and p_value < alpha and mean > 0)
        verdict = (f"{'supported' if supported else f'not supported at alpha {alpha}'}: {points} "
                   f"(95% CI {_interval(ci, 'points')}, sign-flip p = {_p(p_value)})")
        if ci and ci[1] < effect:
            verdict += f"; the interval excludes the planned +{item['effect_pp']} points"
        return verdict, supported
    ci90 = result.get("ci90_bootstrap")
    supported = bool(ci90 and -effect < ci90[0] and ci90[1] < effect)
    return (f"{'supported' if supported else 'not shown'}: the {100 * (1 - 2 * alpha):.0f}% interval "
            f"{_interval(ci90, 'points')} {'lies within' if supported else 'is not within'} ±{item['effect_pp']} "
            "points", supported)


def _score_secondary(primary: Mapping[str, Any]) -> str:
    return (f"- Mean native score, secondary ({primary['pairs']} pairs, {primary['source']}): "
            f"{_signed100(primary['mean_difference'])} points, 95% CI (whole tasks) "
            f"{_interval(primary['ci95_task_bootstrap'], 'points')}, sign-flip p = {_p(primary['p_sign_flip'])}; "
            f"cross-check {_score_agree_text(primary)}.")


def _score_agree_text(primary: Mapping[str, Any]) -> str:
    if primary.get("tables_agree") is None:
        return "not available (the tables give no score delta)"
    state = "agrees" if primary["tables_agree"] else "DISAGREES (report this: one rule should give one answer)"
    return (f"this report's own {primary['own_pairs']} pairs, mean {_signed100(primary['own_mean_difference'])} "
            f"points: {state}")


def _agree_text(comp: Mapping[str, Any]) -> str:
    delta = comp.get("tables_delta")
    if delta is None:
        return "not computed by this eval/stable"
    state = "agrees" if comp.get("tables_agree") else "DISAGREES (report this: one rule should give one answer)"
    return f"{delta['pairs']} pairs, {delta['b_only']} vs {delta['a_only']} discordant: {state}"


def _reason_class(reason: str) -> str:
    """The class behind a tables exclusion reason (tables.EXCLUDED_CLASSES wording, or a missing attempt)."""
    if "no sealed attempt" in reason:
        return "missing"
    if "voided by the benchmark" in reason:
        return "benchmark_void"
    if "harness failure" in reason:
        return "harness"
    if "OEH cleanup lost" in reason:
        return "cleanup_lost"
    if "infrastructure" in reason:
        return "infrastructure"
    return "other"


def _left_out_text(items: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join("{} ({}{})".format(item["case_id"], item["failure_class"],
                                        ", reruns spent" if item.get("reruns_exhausted") else "")
                     for item in items) or "none"


def _broken_text(broken: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join("{} ({})".format(item["case_id"], item["status"]) for item in broken) or "none"


def _signed100(value: float | None, sign: bool = True) -> str:
    return "—" if value is None else (f"{100 * value:+.1f}" if sign else f"{100 * value:.1f}")


def _p(value: float | None) -> str:
    return "—" if value is None else f"{value:.3g}"


def trajectory_index(planned: Mapping[str, Any], frozen: Mapping[str, Any], lock: Mapping[str, Any],
                     lock_sha256: str) -> list[dict[str, Any]]:
    """One row per planned attempt: where its evidence is and what it was (identity and result)."""
    from .study import planned_attempts
    card = planned["card"]
    sealed_split = planned.get("matrix_split") == "sealed"
    rows = []
    for item in planned_attempts(lock, lock["cases"]):
        attempt = Path(item["path"])
        row = {"schema": INDEX_SCHEMA, "study_id": card["study"]["id"], "question": card["study"]["question"],
               "card_sha256": planned["card_sha256"], "lock_sha256": lock_sha256, "benchmark": item["benchmark"],
               "case_id": item["case_id"], "task": item["domain"], "arm": item["condition"], "role": item["role"],
               "seed": item["seed"], "attempt_dir": str(attempt), "checkout": frozen.get("checkout"),
               "status": "pending", "trajectory_archive": None}
        manifest_path = attempt / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            scenario, condition = manifest.get("scenario") or {}, manifest.get("condition") or {}
            reset = scenario.get("reset") or {}
            row.update(attempt_id=manifest.get("attempt_id"), runtime_task=scenario.get("task"),
                       layout_id=reset.get("layout_id"), eval_seed=reset.get("eval_seed"),
                       model=condition.get("model"), compute=condition.get("compute"),
                       policy={key: (condition.get("policy") or {}).get(key) for key in ("kind", "checkpoint_name")},
                       status="unsealed")
        seal = read_seal(attempt) if (attempt / "seal.json").is_file() else None
        if seal is not None:
            native = seal.get("native_outcome") or {}
            row.update(status=seal.get("status"), status_reason=seal.get("status_reason"),
                       seal_sha256=sha_file(attempt / "seal.json"), seconds=attempt_seconds(attempt, seal),
                       events=(seal.get("events") or {}).get("count"))
            if not sealed_split or planned.get("all_sealed"):
                row["native"] = {key: native.get(key) for key in ("valid", "success", "score", "actual_layout",
                                                                  "reason")}
        archive = Path(planned["output"]) / "trajectories" / item["condition"] / item["case_id"] / f"seed-{item['seed']}"
        if (archive / "manifest.json").is_file():
            row["trajectory_archive"] = str(archive)
        rows.append(row)
    return rows


def write_report(planned: dict[str, Any], frozen: Mapping[str, Any], *, console: Console | None = None,
                 figures: bool = False) -> dict[str, Path]:
    """Tables (eval/stable's), the study summary and the trajectory index, under <output>/results and trajectories."""
    from .study import lock_path, planned_attempts
    from .tables import build_tables, write_tables
    path = lock_path(planned)
    lock = json.loads(path.read_text(encoding="utf-8"))
    everything = planned_attempts(lock, lock["cases"])
    planned["all_sealed"] = all((Path(item["path"]) / "seal.json").is_file() for item in everything)
    output = Path(planned["output"])
    results = output / "results"
    if planned.get("matrix_split") == "sealed" and not planned["all_sealed"]:
        raise ValueError("a test (sealed) study opens its outcomes only when every planned attempt is sealed; "
                         "`oeh-eval study status` shows what remains")
    continued = planned.get("continues")
    if continued is not None and not continued["resolved"]:
        raise ValueError("a study this one continues is not on this host: "
                         + ", ".join(link["id"] for link in continued["chain"] if not link["resolved"]))
    scope = continued["earlier_cases"] if continued is not None else planned.get("case_ids")
    cases_from = None
    if scope is not None:  # the card's own case list (matrix.cases), or the continued study's: the tables' scope
        cases_from = Path(planned["output"]) / "results" / "cases.txt"
        cases_from.parent.mkdir(parents=True, exist_ok=True)
        cases_from.write_text("".join(f"{case}\n" for case in scope), encoding="utf-8")
    roots, locks, earlier, parts = [Path(lock["output_root"])], [path], None, None
    if continued is not None:  # every study of the chain, an arm counted from the first that sealed it (continue_rows)
        earlier, parts = [Path(link["root"]) for link in continued["chain"]], study_parts(planned)
        roots, locks = earlier + roots, [Path(link["lock"]) for link in continued["chain"]] + [path]
    tables = build_tables(roots, lock=locks, validate=True, cases_from=cases_from, earlier=earlier, parts=parts)
    written = write_tables(tables, results / "tables", figures=figures)
    summary = summarize(planned, tables)
    if continued is not None:
        summary["continuation"] = continuation_summary(planned, tables["benchmarks"][planned["benchmark"]]["cases"])
    summary["lock"] = {"path": str(path), "sha256": sha_file(path)}
    summary["card"] = {"path": planned["card_path"], "sha256": planned["card_sha256"]}
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    (results / "summary.md").write_text(render(summary), encoding="utf-8")
    index = trajectory_index(planned, frozen, lock, summary["lock"]["sha256"])
    if continued is not None:  # the continued studies' attempts too, each marked with the study it ran in
        counted = {(cell.get("part"), cell["attempt_id"])
                   for row in tables["benchmarks"][planned["benchmark"]]["cases"]
                   for cell in row["cells"].values() if cell.get("attempt_id")}
        studies = []
        for link in continued["chain"]:
            earlier_lock = json.loads(Path(link["lock"]).read_text(encoding="utf-8"))
            earlier_frozen = json.loads((Path(link["output"]) / "study.json").read_text(encoding="utf-8"))
            studies.append((link["id"], trajectory_index({**planned, "output": link["output"]}, earlier_frozen,
                                                         earlier_lock, link["lock_sha256"])))
        studies.append((planned["card"]["study"]["id"], index))
        index = [{**row, "study_part": part, "counted": (part, row.get("attempt_id")) in counted}
                 for part, rows in studies for row in rows]
    trajectories = output / "trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    with (trajectories / "index.jsonl").open("w", encoding="utf-8") as stream:
        for row in index:
            stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    if console is not None:
        for comp in summary["comparisons"]:
            console.info(f"{comp['treatment']} vs {comp['reference']} ({comp['goal']}): {comp['verdict']}")
    return {"summary_md": results / "summary.md", "summary_json": results / "summary.json",
            "tables": results / "tables" / "tables.md", "index": trajectories / "index.jsonl",
            "tables_written": len(written.get("written", []))}
