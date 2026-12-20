"""Several models in one arm role on one harness: the tables' model comparison (harness audit 2026-10-02, CFG-4, TIME-8).

A matrix lock holds one model per arm role, and the tables refuse the same role sealed by two campaign directories,
so two reviewer (or hybrid) models could not be tabulated together, and nothing checked that their runs shared the
harness. ``compare_models`` takes each further model's campaign directories under a label (``tables --variant
LABEL=DIR``), pairs its cells case by case with the main tables' arms, and refuses unless each of its cases ran the
same code and the same frozen settings as the main tables' arm of that role, the model under test aside.

What "the model aside" means is the field list below and nothing more: the model's id and provider strings, the teacher
or Codex block's model, effort, provider and version. Timing (execute_accept_ms, wall_seconds, decision_seconds, the
teacher window), budgets, inputs, prompts, kernel and OEH sources must be equal, so a model swap is the only ablation.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .codex_quota import THRESHOLD_FIELD
from .report import _pair
from .tables import (DELTA_PAIR_KEYS, NOT_PLANNED, ROLE_LABELS, ROLES, SCORED, _aggregate, _delta,
                     _pair_view, _score_delta, find_campaigns, load_campaign)

# Arm roles that carry a model besides OpenWAM: the ones a model comparison swaps (every role but direct and OEH
# fast, so a role added to the tables, such as v4's oeh_hybrid_v4, is comparable without a change here).
MODEL_ROLES = tuple(role for role in ROLES if role not in ("direct", "oeh_fast"))
# Condition-spec fields that name the model under test (matrix_emit.hybrid_model_entry / review_model_entry) or the
# condition.
SPEC_MODEL_FIELDS = ("id", "display_name")
SPEC_MODEL_PREFIXES = ("teacher_", "gpt_")
# THRESHOLD_FIELD: the Codex weekly quota gate a hybrid model's login carries (matrix_emit.hybrid_model_entry).
SPEC_MODEL_KEYS = frozenset({"model_id", "usage_source", THRESHOLD_FIELD})
# In a frozen OEH policy config: the blocks that configure the extra model, and the keys in them that name it or say
# how it is reached (transport, credentials, program, endpoint, and prices, which only change the cost estimate).
POLICY_MODEL_BLOCKS = ("teacher", "brain")
POLICY_MODEL_KEYS = frozenset({"model", "reasoning_effort", "provider", "providers", "codex_version", "transport",
                               "model_id", "api", "api_key_file", "base_url", "codex_accounts_file", "codex_program",
                               "claude_accounts_file", "claude_program", "dsh_program", "dsh_home", "dsh_cwd",
                               "prices_usd_per_million"})


def _strip_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    spec = copy.deepcopy(dict(spec))
    for key in SPEC_MODEL_FIELDS:
        spec.pop(key, None)
    model = spec.get("model")
    if isinstance(model, dict):
        spec["model"] = {key: value for key, value in model.items()
                         if key not in SPEC_MODEL_KEYS and not key.startswith(SPEC_MODEL_PREFIXES)}
    configuration = spec.get("configuration")
    if isinstance(configuration, dict):
        configuration.pop("policy_config", None)  # its content is compared below, model fields aside
    return spec


def _strip_policy(value: Any, inside: bool = False) -> Any:
    if isinstance(value, dict):
        return {key: _strip_policy(item, inside or key in POLICY_MODEL_BLOCKS) for key, item in value.items()
                if not ((inside and key in POLICY_MODEL_KEYS) or key == "model_id")}
    if isinstance(value, list):
        return [_strip_policy(item, inside) for item in value]
    return value


def _policy_config(spec: Mapping[str, Any]) -> tuple[str | None, Any]:
    path = ((spec or {}).get("configuration") or {}).get("policy_config")
    if not path:
        return None, None
    try:
        return path, json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return path, exc


def _files(part: Any, skip: set[str]) -> dict[str, str]:
    """A frozen part's file hashes keyed by the path after /python/ for OEH sources (checkouts may sit elsewhere),
    else the path, leaving out the files that hold the model's own configuration."""
    files = (part or {}).get("files_sha256") or {}
    return {("python/" + path.partition("/python/")[2]) if "/python/" in path else path: digest
            for path, digest in files.items() if path not in skip}


def _differences(label: str, left: Any, right: Any, path: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        found = []
        for key in sorted(set(left) | set(right), key=str):
            found += _differences(label, left.get(key, "<absent>"), right.get(key, "<absent>"),
                                  f"{path}.{key}" if path else str(key))
        return found
    return [] if left == right else [f"{label}: {path or 'value'} differs ({_short(left)} vs {_short(right)})"]


def _short(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= 80 else text[:77] + "..."


def harness_differences(reference: Mapping[str, Any], reference_condition: str, other: Mapping[str, Any],
                        other_condition: str) -> list[str]:
    """Where two campaigns' arms ran on different harnesses, the model under test aside; empty when they did not.
    ``reference`` and ``other`` are campaign.json identities, the conditions their arm of one role."""
    found = []
    for key in ("benchmark", "benchmark_settings", "task", "seeds", "split"):
        found += _differences("campaign", {key: reference.get(key)}, {key: other.get(key)})
    left_spec = reference["condition_specs"][reference_condition]
    right_spec = other["condition_specs"][other_condition]
    found += _differences("condition", _strip_spec(left_spec), _strip_spec(right_spec))
    left_path, left_policy = _policy_config(left_spec)
    right_path, right_policy = _policy_config(right_spec)
    for path, policy in ((left_path, left_policy), (right_path, right_policy)):
        if isinstance(policy, Exception):
            found.append(f"policy config {path} cannot be read to compare its settings: {policy}")
    if not any(isinstance(policy, Exception) for policy in (left_policy, right_policy)):
        found += _differences("policy config", _strip_policy(left_policy), _strip_policy(right_policy))
    frozen_left, frozen_right = reference.get("frozen") or {}, other.get("frozen") or {}
    # The campaign config file itself embeds the condition specs (compared above); every other shared file must match.
    shared_skip = {path for frozen in (frozen_left, frozen_right)
                   for path, digest in ((frozen.get("shared") or {}).get("files_sha256") or {}).items()
                   if digest in {reference.get("config_sha256"), other.get("config_sha256")}}
    found += _differences("shared frozen files", _files(frozen_left.get("shared"), shared_skip),
                          _files(frozen_right.get("shared"), shared_skip))
    left_part = (frozen_left.get("conditions") or {}).get(reference_condition) or {}
    right_part = (frozen_right.get("conditions") or {}).get(other_condition) or {}
    skip = {path for path in (left_path, right_path) if path}
    found += _differences("frozen files", _files(left_part, skip), _files(right_part, skip))
    found += _differences("frozen condition", {key: value for key, value in left_part.items() if key != "files_sha256"},
                          {key: value for key, value in right_part.items() if key != "files_sha256"})
    return found


def _model_name(manifests: Iterable[tuple[Mapping[str, Any], str]]) -> str:
    names = set()
    for manifest, condition in manifests:
        model = (manifest["condition_specs"][condition].get("model") or {})
        names.add(model.get("teacher_model_id") or model.get("gpt_model_id") or model.get("model_id") or condition)
    return " / ".join(sorted(str(name) for name in names)) or "unknown"


def _manifest(path: str) -> dict[str, Any]:
    return json.loads((Path(path) / "campaign.json").read_text(encoding="utf-8"))


def _relabel(item: Mapping[str, Any], role: str, other: str, label: str, other_label: str) -> dict[str, Any]:
    item = dict(item)
    item.update(id=f"{label} − {other_label}", b=label, a=other_label)
    item["excluded"] = [{**entry, "reason": entry["reason"].replace(ROLE_LABELS[role], label)
                         .replace(ROLE_LABELS[other], other_label)} for entry in item.get("excluded", [])]
    return item


def compare_models(rows: Sequence[Mapping[str, Any]], variants: Mapping[str, Iterable[Path]], *,
                   panel: Mapping[str, list] | None = None, validate: bool = True) -> dict[str, Any]:
    """The model comparison over the main tables' ``rows`` (built, not yet stripped of their campaign paths) and
    each labelled variant's campaign directories. Raises ValueError, naming every difference, when a variant's arm
    ran on another harness than the main arm of its role, or names a case, role or seed the main tables lack."""
    base = {(row["benchmark"], row["case_id"], row["seed"]): row for row in rows}
    manifests: dict[str, dict[str, Any]] = {}
    out: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for label, roots in variants.items():
        if not label or label in ROLE_LABELS.values():
            raise ValueError(f"variant label {label!r} must be a non-empty name of its own")
        for root in find_campaigns(roots):
            for row in load_campaign(root, panel, validate=validate):
                key = (row["benchmark"], row["case_id"], row["seed"])
                planned = [role for role, cell in row["cells"].items() if cell["status"] != NOT_PLANNED]
                roles = [role for role in planned if role in MODEL_ROLES]
                if planned != roles or len(roles) != 1:
                    problems.append(f"{label}: {root} plans {planned}; a variant directory holds one model arm "
                                    f"({list(MODEL_ROLES)}) and nothing else")
                    continue
                role = roles[0]
                main = base.get(key)
                if main is None or main["cells"][role]["status"] == NOT_PLANNED:
                    problems.append(f"{label}: {key[0]} case {key[1]} seed {key[2]} has no {ROLE_LABELS[role]} arm in "
                                    "the main tables to compare its harness with")
                    continue
                reference_dir = (main.get("_source") or {}).get(role) or main["campaign"]
                if not reference_dir or main["cells"][role]["status"] == "missing":
                    problems.append(f"{label}: {key[1]} seed {key[2]}: the main {ROLE_LABELS[role]} arm has no sealed "
                                    "attempt to compare its harness with")
                    continue
                for path in (reference_dir, str(root)):
                    manifests.setdefault(path, _manifest(path))
                differences = harness_differences(manifests[reference_dir], main["cells"][role]["condition_id"],
                                                  manifests[str(root)], row["cells"][role]["condition_id"])
                problems += [f"{label} {key[1]} seed {key[2]}: {item}" for item in differences]
                entry = out.setdefault(key[0], {"benchmark": key[0], "role": role, "variants": {}})
                if entry["role"] != role:
                    problems.append(f"{label}: {key[0]} compares {ROLE_LABELS[entry['role']]} and {ROLE_LABELS[role]} "
                                    "variants; one role per benchmark")
                    continue
                variant = entry["variants"].setdefault(label, {"label": label, "cases": {}, "attempts": {},
                                                               "sources": set()})
                if key in variant["cases"]:
                    problems.append(f"{label}: two directories hold {key[1]} seed {key[2]}")
                variant["cases"][key] = row["cells"][role]
                variant["attempts"][key] = (row.get("_attempts") or {}).get(role)
                variant["sources"].add((str(root), row["cells"][role]["condition_id"]))
    if problems:
        shown = problems[:12] + ([f"and {len(problems) - 12} more"] if len(problems) > 12 else [])
        raise ValueError("model comparison refused: " + "; ".join(shown))
    result = {}
    for benchmark, entry in out.items():
        role = entry["role"]
        mains = [row for row in rows if row["benchmark"] == benchmark]
        names = sorted({str(row["cells"][role]["display_name"]) for row in mains if row["cells"][role]["display_name"]})
        reference = {"label": f"{ROLE_LABELS[role]} (main tables)", "model": " / ".join(names) or None}
        items = []
        for label, variant in entry["variants"].items():
            synthetic = []
            for row in mains:
                key = (row["benchmark"], row["case_id"], row["seed"])
                cell = variant["cases"].get(key)
                if cell is None:
                    cell = {**row["cells"][role], "status": "missing", "judged": False, "counts_as_success": False,
                            "native_success": None, "score": None, "failure_class": None,
                            "status_reason": "no attempt of this model"}
                synthetic.append({**row, "cells": {**row["cells"], "_variant": cell}})
            model = _model_name([(manifests[path], condition) for path, condition in sorted(variant["sources"])])
            item = {"label": label, "model": model, "cases": len(variant["cases"]),
                    "sources": sorted(path for path, _ in variant["sources"]),
                    "aggregate": _aggregate([row["cells"]["_variant"] for row in synthetic]),
                    "deltas": [], "score_deltas": []}
            for other, other_label in (("direct", ROLE_LABELS["direct"]), ("oeh_fast", ROLE_LABELS["oeh_fast"]),
                                       (role, reference["label"])):
                if not any(row["cells"][other]["status"] != NOT_PLANNED for row in synthetic):
                    continue
                # _delta reads cells by role; the variant sits in its role's slot and the other arm in "direct"'s.
                # Each pair is checked on the variant's own attempt against the other arm's (the report's pair logic
                # across directories), never on the main tables' pair of the two roles.
                paired = [_variant_pair(row, other, role, variant["attempts"].get(
                    (row["benchmark"], row["case_id"], row["seed"])), manifests) for row in synthetic]
                for basis in ("planned", "judged"):
                    item["deltas"].append(_relabel(_delta(paired, role, "direct", basis), role, "direct", label,
                                                   other_label))
                    if benchmark in SCORED:
                        item["score_deltas"].append(_relabel(_score_delta(paired, role, "direct", basis), role,
                                                             "direct", label, other_label))
            items.append(item)
        result[benchmark] = {"benchmark": benchmark, "role": role, "role_label": ROLE_LABELS[role],
                             "reference": reference,
                             "reference_aggregate": _aggregate([row["cells"][role] for row in mains]),
                             "variants": items,
                             "harness_check": f"every variant case ran the code and frozen settings of the main "
                                              f"{ROLE_LABELS[role]} arm, the model under test aside "
                                              f"({sum(item['cases'] for item in items)} case(s) checked)"}
    return result


def _variant_pair(row: Mapping[str, Any], other: str, role: str, attempt: Mapping[str, Any] | None,
                  manifests: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A main-table row recast as the pair (variant in ``role``'s slot, ``other`` in direct's), its comparability
    recomputed by the report's pair logic from the two attempts themselves, on the comparison the main lock declared
    for the two roles (for the main arm of the variant's own role, the match rules of a comparison it is in)."""
    attempts = row.get("_attempts") or {}
    cells = row["cells"]
    source = (row.get("_source") or {}).get(other) or row["campaign"]
    if source not in manifests:
        manifests[source] = _manifest(source)  # type: ignore[index]
    ids = {cells[other]["condition_id"], cells[role]["condition_id"]}
    declared = [item for item in manifests[source].get("comparisons") or []
                if ({item["left"], item["right"]} == ids if other != role else cells[role]["condition_id"] in
                    {item["left"], item["right"]})]
    paired = {**row, "cells": {**cells, "direct": cells[other], role: cells["_variant"]}}
    key = DELTA_PAIR_KEYS[(role, "direct")]
    if not declared:  # as in the main tables: no declared comparison of the two roles, paired by case only (counted)
        paired[key] = None
        return paired
    rules = {"match_on": declared[0]["match_on"], "require_equal": [] if other == role
             else declared[0]["require_equal"]}
    comparison = {"id": f"model_variant_{role}_vs_{other}", "left": cells[other]["condition_id"],
                  "right": cells["_variant"]["condition_id"], **rules}
    left, right = attempts.get(other), attempt
    paired[key] = {"comparison_id": comparison["id"], "left": "direct", "right": role,
                   **_pair_view(_pair(left, right, comparison), left, right)}
    return paired


def render_models(models: Mapping[str, Any], primary: str) -> list[str]:
    """The model comparison section of tables.md."""
    if not models:
        return []
    out = ["## Models compared on one harness", "",
           "Each further model ran the main tables' arm of its role with the same code and frozen settings, the "
           "model under test aside (checked case by case before these tables were built). Deltas pair it with the "
           "main tables' arms on the same cases; p is the exact McNemar test.", ""]
    for benchmark, entry in models.items():
        reference = entry["reference_aggregate"]
        out += [f"### {benchmark}: {entry['role_label']}", "", f"Harness check: {entry['harness_check']}.", "",
                "| Model | Cases | Judged | Successes | Mean score (judged) |", "|---|---:|---:|---:|---:|",
                f"| {entry['reference']['label']}: {entry['reference']['model'] or '—'} | {reference['planned']} | "
                f"{reference['judged']} | {reference['successes']} | {_score(reference['mean_score_judged'])} |"]
        for item in entry["variants"]:
            a = item["aggregate"]
            out.append(f"| {item['label']}: {item['model']} | {a['planned']} | {a['judged']} | {a['successes']} | "
                       f"{_score(a['mean_score_judged'])} |")
        out += ["", "| Comparison | Basis | Pairs | B only | A only | Δ success | p |", "|---|---|---:|---:|---:|---:|---:|"]
        for item in entry["variants"]:
            for delta in item["deltas"]:
                if delta["basis"] != primary:
                    continue
                shown = "—" if delta["delta"] is None else f"{100 * delta['delta']:+.1f} pp"
                p = "—" if delta["p_exact"] is None else f"{delta['p_exact']:.3g}"
                out.append(f"| {delta['id']} | {delta['basis']} | {delta['pairs']} | {delta['b_only']} | "
                           f"{delta['a_only']} | {shown} | {p} |")
        out.append("")
    return out


def _score(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}"


def variant_arguments(values: Sequence[str]) -> dict[str, list[Path]]:
    """``LABEL=DIR`` pairs (repeatable; one label may name several directories)."""
    variants: dict[str, list[Path]] = {}
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label.strip() or not path:
            raise ValueError(f"--variant takes LABEL=DIR, got {value!r}")
        variants.setdefault(label.strip(), []).append(Path(path))
    return variants

