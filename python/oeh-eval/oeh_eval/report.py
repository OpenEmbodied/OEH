"""Benchmark-neutral diagnostics over all attempts; native judges own success."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .contracts import external_model_id
from .record import atomic_json, encoded, sha_bytes, validate_record
from .runtime_config import client_differences, openwam_differences, robotwin_client_differences


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def _first(events: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return next((item["payload"] for item in events if item["kind"] == kind), None)


def _quota_phase(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    limit = (payload.get("gate") or {}).get("max_used_percent", payload.get("max_used_percent"))
    if not payload.get("ok"):
        return {"ok": False, "error": payload.get("error"), "max_used_percent": limit}
    weekly, five_hour = payload.get("weekly") or {}, payload.get("five_hour") or {}
    return {"ok": True, "weekly_used_percent": weekly.get("used_percent"),
            "weekly_resets_at": weekly.get("resets_at_iso"),
            "five_hour_used_percent": five_hour.get("used_percent"),
            "five_hour_resets_at": five_hour.get("resets_at_iso"),
            "plan_type": payload.get("plan_type"), "max_used_percent": limit}


def _codex_quota(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Codex account usage the campaign probed around a condition-3 episode (plan §1)."""
    phases: dict[str, dict[str, Any]] = {}
    for event in events:
        if event["kind"] == "codex_quota":
            phases.setdefault(event["payload"].get("phase"), event["payload"])
    if not phases:
        return None
    before, after = _quota_phase(phases.get("before")), _quota_phase(phases.get("after"))
    # Consumption is only a difference inside one weekly window.
    same_window = bool(before and after and before["ok"] and after["ok"] and before["weekly_resets_at"]
                       and before["weekly_resets_at"] == after["weekly_resets_at"])
    return {"before": before, "after": after,
            "weekly_used_percent_delta": after["weekly_used_percent"] - before["weekly_used_percent"]
            if same_window else None}


# Top-level observation fields that carry camera images (RoboDojo/RoboTwin `vision`, LIBERO `images`).
IMAGE_FIELDS = ("vision", "images")
# Runtime-report fields that follow from the layout an episode ran on. RoboTwin seeds the instruction from the seed its
# expert check kept (robotwin_client.seeded_descriptions), and that check is not reproducible: two conditions can keep
# different seeds. Their instructions then differ because their layouts do, and the pair parts on the layout.
LAYOUT_DERIVED_FIELDS = frozenset({"robotwin_client.instruction"})


def initial_state_sha256(observation: Mapping[str, Any]) -> str | None:
    """The first observation without its camera images: what a pair must share when a simulator's rendering is
    not reproducible run to run (RoboDojo's Isaac Sim: the same seed, layout and state, different pixel noise)."""
    descriptor = observation.get("descriptor")
    if not isinstance(descriptor, Mapping):
        return None
    return sha_bytes(encoded({key: value for key, value in descriptor.items() if key not in IMAGE_FIELDS}))


def _nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _read_record(path: Path) -> dict[str, Any]:
    """A preview's view of a sealed attempt: its manifest and seal as written, nothing re-hashed."""
    return {"manifest": json.loads((path / "manifest.json").read_text(encoding="utf-8")),
            "seal": json.loads((path / "seal.json").read_text(encoding="utf-8"))}


def _layout_selection(path: Path, seal: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which RoboDojo resume manifest selected the attempt's layout (rdmem layout selection), from its seal."""
    item = seal["attachments"].get("layout_selection")
    if not item:
        return None
    try:
        data = json.loads((path / item["path"]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"unreadable": True}
    manifest = seal["attachments"].get("resume_manifest") or {}
    return {**{key: data.get(key) for key in ("layout_id", "layout_count", "layout_file", "layout_sha256",
                                              "manifest_path", "manifest_sha256")},
            "manifest_attached_sha256": manifest.get("sha256"),
            "manifest_matches": manifest.get("sha256") == data.get("manifest_sha256")}


# Signal exits of a runner killed from outside (subprocess -N, shell 128+N); the evaluator's own stops carry a reason.
_EXTERNAL_KILL_REASONS = {f"runner exited {code}" for code in (-9, -15, 137, 143)}


def seal_failure_class(seal: Mapping[str, Any]) -> str | None:
    """A sealed attempt's failure class as sealed, or derived for a seal written before the field existed."""
    return _failure_class(seal, seal["status"])


def _failure_class(seal: Mapping[str, Any], status: str) -> str | None:
    """The seal's failure_class; for a seal written before it existed, the same rule applied to status and reason:
    never started (preflight_failed) or killed from outside is infrastructure, every other non-completed attempt is
    the policy's."""
    if status == "completed":
        return None
    if "failure_class" in seal and seal["status"] == status:
        return seal["failure_class"]
    if status == "preflight_failed" or seal.get("status_reason") in _EXTERNAL_KILL_REASONS:
        return "infrastructure"
    if (seal.get("native_outcome") or {}).get("reason", "") and \
            seal["native_outcome"]["reason"].startswith("native episode voided by the benchmark"):
        return "benchmark_void"
    return "policy"


def _row(path: Path, *, validate: bool = True) -> dict[str, Any]:
    record = validate_record(path) if validate else _read_record(path)
    manifest, seal = record["manifest"], record["seal"]
    events = _events(path)
    outcome = seal["native_outcome"]
    observation = _first(events, "observation") or {}
    action_hashes = [e["payload"].get("sha256") for e in events if e["kind"] == "action_proposed"]
    actions = [e["payload"].get("action") for e in events if e["kind"] == "action_proposed"]
    usage_rows = [e["payload"] for e in events if e["kind"] == "usage"]
    token_values = [row.get("total_tokens") for row in usage_rows]
    tokens = sum(token_values) if token_values and all(type(v) is int and v >= 0 for v in token_values) else None
    cost_values = [row.get("cost_usd") for row in usage_rows]
    cost = (sum(cost_values) if cost_values and all(isinstance(v, (int, float)) and
            not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in cost_values) else None)
    durations = [v for v in (e["payload"].get("duration_ms") for e in events if e["kind"] == "model_call")
                 if isinstance(v, (int, float))]
    # The OEH runtime times each call (VLA and Codex) in a `model_timing` row; its `model_call` rows carry none.
    timings = [e["payload"] for e in events if e["kind"] == "model_timing"]
    timing_ms = [v for v in (row.get("duration_ms") for row in timings) if _nonnegative(v)]
    gpt_id = external_model_id(manifest["condition"]["model"])  # a hybrid's GPT or a review-mode teacher
    gpt_calls = [e["payload"] for e in events if e["kind"] == "model_call" and
                 e["payload"].get("model_id") == gpt_id] if gpt_id else []
    gpt_usage = [row for row in usage_rows if row.get("model_id") == gpt_id] if gpt_id else []
    call_ids = {row.get("request_id") for row in gpt_calls}
    usage_ids = {row.get("request_id") for row in gpt_usage}
    gpt_usage_complete = bool(gpt_calls) and call_ids == usage_ids and len(gpt_calls) == len(gpt_usage)
    gpt_tokens = sum(row["total_tokens"] for row in gpt_usage) if gpt_usage_complete else None
    gpt_cost_values = [row.get("cost_usd") for row in gpt_usage]
    gpt_cost = sum(gpt_cost_values) if gpt_usage_complete and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
        for v in gpt_cost_values) else None
    timed = {row.get("request_id"): row.get("duration_ms") for row in timings}
    gpt_ms = [timed.get(request_id) for request_id in call_ids]
    # A cleanup failure may have lost the final drain, and with it the last Codex calls and usage rows (L13): the
    # counts are then unknown, never an undercount (review 2026-09-28, e4 read 0 calls where the runtime made 2).
    drain_lost = any(e["kind"] == "cleanup_failure" for e in events)
    if drain_lost:
        gpt_tokens = gpt_cost = None
    evidence = {
        "native_result": "native_result" in seal["attachments"],
        "initial_observation": bool(observation.get("sha256")),
        "proposed_actions": bool(action_hashes),
        "executed_actions": any(e["kind"] == "action_executed" for e in events),
        "oeh_admission": any(e["kind"] == "oeh_admission" for e in events),
        "oeh_receipt": any(e["kind"] == "oeh_receipt" for e in events),
        "runner_log": "runner_log" in seal["attachments"],
        "score_diagnostics": "score_diagnostics" in seal["attachments"],
    }
    condition = manifest["condition"]["id"]
    required = manifest["condition"]["evidence_requirements"]
    evidence_issues = list(seal.get("evidence_issues") or [])
    for event in events:
        if event["kind"] == "evidence_invalid" and event["payload"].get("reason") not in evidence_issues:
            evidence_issues.append(event["payload"].get("reason") or "policy evidence invalid")
    for key in required:
        if not evidence[key] and f"missing required evidence: {key}" not in evidence_issues:
            evidence_issues.append(f"missing required evidence: {key}")
    evidence_complete = not evidence_issues
    sealed_status = seal["status"]
    status = "invalid_evidence" if sealed_status == "completed" and evidence_issues else sealed_status
    status_reason = seal.get("status_reason") or ("; ".join(evidence_issues) if status == "invalid_evidence" else
                                                  outcome.get("reason"))
    return {
        "attempt_id": manifest["attempt_id"], "split": manifest["split"],
        "benchmark": manifest["scenario"]["benchmark"],
        "seed": manifest["scenario"]["seed"], "task": manifest["scenario"]["task"],
        "condition": condition, "status": status, "sealed_status": sealed_status,
        "status_reason": status_reason, "evidence_issues": evidence_issues,
        "failure_class": _failure_class(seal, status),
        "runner_issue": seal.get("runner_issue"),
        "condition_spec": manifest["condition"],
        "native": outcome, "initial_observation_sha256": observation.get("sha256"),
        "initial_state_sha256": initial_state_sha256(observation),
        "action_sha256": action_hashes,
        "actions": actions,
        "parity_atol": manifest["scenario"]["action"]["limits"].get("parity_atol"),
        "tokens": tokens, "usage_missing": not token_values or tokens is None,
        "cost_usd": cost,
        "model_call_ms": sum(durations) if durations else sum(timing_ms) if timing_ms else None,
        # Every Codex call's `model_timing`; None without a call or when a call has no timing row.
        "gpt_call_ms": sum(gpt_ms) if gpt_calls and not drain_lost and all(_nonnegative(v) for v in gpt_ms)
        else None,
        "gpt_calls": sum(e["kind"] == "model_call" and e["payload"].get("model_id") == gpt_id
                         for e in events) if gpt_id and "policy_events" in seal["attachments"] and not drain_lost
        else None,
        "drain_lost": drain_lost,
        "gpt_model_id": gpt_id,
        "gpt_input_sha256": [call.get("input_sha256") for call in gpt_calls],
        "gpt_request_ids": [call.get("request_id") for call in gpt_calls],
        "gpt_tokens": gpt_tokens, "gpt_cost_usd": gpt_cost,
        "run_id": (_first(events, "execution") or {}).get("run_id"),
        "runner": (_first(events, "execution") or {}).get("runner"),
        "codex_quota": _codex_quota(events),
        "episode_wall_seconds": (_first(events, "run_stopped") or {}).get("wall_seconds"),
        # Shared OpenWAM serving: the session's service and the wall time net of waiting for other sessions'
        # generates. An exclusive attempt waits for nobody, so its net time is its wall time.
        "serving": _first(events, "serving") or {"mode": "exclusive"},
        "episode_net_wall_seconds": (_first(events, "serving") or {}).get("net_wall_seconds")
        if _first(events, "serving") else (_first(events, "run_stopped") or {}).get("wall_seconds"),
        "safety_events": sum(e["kind"] == "safety_event" for e in events),
        "admission_refusals": sum(e["kind"] == "oeh_admission" and
                                  e["payload"].get("verdict") in {"deny", "refuse"} for e in events),
        "evidence": evidence,
        "evidence_complete": evidence_complete,
        "runtime_config": (_first(events, "runtime_config") or {}).get("effective"),
        "layout_selection": _layout_selection(path, seal),
    }


def attempt_report(path: Path) -> dict[str, Any]:
    """Validate a sealed attempt and expose its effective evidence-aware status."""
    return _row(path)


def _max_abs(left: Any, right: Any) -> float:
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        return max((_max_abs(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return max((_max_abs(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return abs(left - right)
    if left == right:
        return 0.0
    return math.inf


def _first_divergence(left: list[Any], right: list[Any]) -> int | None:
    """Index of the first proposal whose hash differs (a strict prefix diverges at its length); None when the two
    lists are identical or either is empty."""
    if not left or not right or left == right:
        return None
    return next((index for index, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def _field(spec: dict[str, Any], dotted: str) -> Any:
    value: Any = spec
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _pair(left: dict[str, Any] | None, right: dict[str, Any] | None,
          comparison: dict[str, Any]) -> dict[str, Any]:
    if left is None or right is None:
        return {"status": "missing_condition", "missing": [name for name, row in
                ((comparison["left"], left), (comparison["right"], right)) if row is None]}
    attempt_context = {"left_attempt_id": left["attempt_id"], "right_attempt_id": right["attempt_id"],
                       "left_status": left["status"], "right_status": right["status"],
                       "left_reason": left["status_reason"], "right_reason": right["status_reason"]}
    mismatches = [{"field": field, "left": _field(left["condition_spec"], field),
                   "right": _field(right["condition_spec"], field)}
                  for field in comparison["require_equal"]
                  if _field(left["condition_spec"], field) is None or
                  _field(left["condition_spec"], field) != _field(right["condition_spec"], field)]
    if mismatches:
        return {"status": "configuration_mismatch", "mismatches": mismatches, **attempt_context}
    # Declared settings can agree while the entry points ran OpenWAM differently.
    # A completed attempt always carries both reports; a side without one is incomplete, not mismatched.
    left_openwam = (left["runtime_config"] or {}).get("openwam")
    right_openwam = (right["runtime_config"] or {}).get("openwam")
    runtime = []
    if left_openwam is not None and right_openwam is not None:
        runtime.extend(openwam_differences(left_openwam, right_openwam))
    # LIBERO also reports the merged official client config (transport keys excluded).
    left_client = (left["runtime_config"] or {}).get("single_eval")
    right_client = (right["runtime_config"] or {}).get("single_eval")
    if left_client is not None and right_client is not None:
        runtime.extend(client_differences(left_client, right_client))
    # RoboTwin: what the pinned eval_policy() received, the policy route excluded.
    left_robotwin = (left["runtime_config"] or {}).get("robotwin_client")
    right_robotwin = (right["runtime_config"] or {}).get("robotwin_client")
    if left_robotwin is not None and right_robotwin is not None:
        runtime.extend(robotwin_client_differences(left_robotwin, right_robotwin))
    if runtime:
        natives = [row.get("native") or {} for row in (left, right)]
        layouts = [native.get("actual_layout") for native in natives]
        if (all(item["field"] in LAYOUT_DERIVED_FIELDS for item in runtime)
                and "actual_layout" in comparison["match_on"] and all(native.get("valid") for native in natives)
                and None not in layouts and layouts[0] != layouts[1]):
            return {"status": "layout_mismatch", "left": layouts[0], "right": layouts[1],
                    "layout_derived": runtime, **attempt_context}
        return {"status": "runtime_config_mismatch", "mismatches": runtime, **attempt_context}
    if not left["native"]["valid"] or not right["native"]["valid"]:
        return {"status": "invalid_native_attempt", **attempt_context}
    if left["status"] == "invalid_evidence" or right["status"] == "invalid_evidence":
        return {"status": "invalid_evidence", "left_issues": left["evidence_issues"],
                "right_issues": right["evidence_issues"], **attempt_context}
    if left["status"] != "completed" or right["status"] != "completed":
        return {"status": "incomplete_attempt", **attempt_context}
    if not left["evidence_complete"] or not right["evidence_complete"]:
        return {"status": "invalid_evidence", "left_issues": left["evidence_issues"],
                "right_issues": right["evidence_issues"], **attempt_context}
    if "seed" in comparison["match_on"] and left["seed"] != right["seed"]:
        return {"status": "seed_mismatch", "left": left["seed"], "right": right["seed"]}
    if "actual_layout" in comparison["match_on"] and (
        left["native"]["actual_layout"] is None or right["native"]["actual_layout"] is None
    ):
        return {"status": "actual_layout_missing", **attempt_context}
    if "actual_layout" in comparison["match_on"] and left["native"]["actual_layout"] != right["native"]["actual_layout"]:
        return {"status": "layout_mismatch", "left": left["native"]["actual_layout"],
                "right": right["native"]["actual_layout"]}
    a, b = left["initial_observation_sha256"], right["initial_observation_sha256"]
    if "initial_observation_sha256" in comparison["match_on"] and (not a or not b):
        return {"status": "initial_observation_missing"}
    if "initial_observation_sha256" in comparison["match_on"] and a != b:
        return {"status": "initial_observation_mismatch", "left": a, "right": b}
    state_a, state_b = left["initial_state_sha256"], right["initial_state_sha256"]
    if "initial_state_sha256" in comparison["match_on"] and (not state_a or not state_b):
        return {"status": "initial_state_missing"}
    if "initial_state_sha256" in comparison["match_on"] and state_a != state_b:
        return {"status": "initial_state_mismatch", "left": state_a, "right": state_b}
    actions_a, actions_b = left["action_sha256"], right["action_sha256"]
    parity = (actions_a == actions_b) if actions_a and actions_b else None
    tolerance = left["parity_atol"]
    max_error = (_max_abs(left["actions"], right["actions"])
                 if left["actions"] and right["actions"] and tolerance is not None
                 and all(v is not None for v in left["actions"] + right["actions"]) else None)
    return {"status": "matched", "actual_layout": left["native"]["actual_layout"],
            "initial_observation_sha256": a,
            # False where rendering differs run to run (RoboDojo): the policies then saw different pixels, so
            # action parity is a tolerance diagnostic there, not an identity.
            "initial_observation_identical": bool(a and b and a == b),
            "native_success": [left["native"]["success"], right["native"]["success"]],
            "action_parity_exact": parity,
            "action_parity_max_abs": max_error if max_error is not None and math.isfinite(max_error) else None,
            "action_parity_within_tolerance": max_error <= tolerance if max_error is not None else None,
            # Where a non-reproducible simulator step (RoboTwin) or a slow decision (hybrid) first changed the course.
            "action_parity_first_divergence": _first_divergence(actions_a, actions_b),
            "action_counts": [len(actions_a), len(actions_b)],
            "wall_seconds": [left["episode_wall_seconds"], right["episode_wall_seconds"]],
            "tokens": [left["tokens"], right["tokens"]]}


def campaign_report(root: Path, *, write: bool = True, validate: bool = True) -> dict[str, Any]:
    """``validate=False`` is a preview: sealed records are read as written, without re-hashing their evidence, and
    such a report is never written."""
    if write and not validate:
        raise ValueError("an unvalidated campaign report is never written")
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    rows = []
    for path in sorted((root / "attempts").iterdir()):
        if (path / "seal.json").is_file():
            row = _row(path, validate=validate)
            if row["attempt_id"] != path.name:
                raise ValueError("attempt directory differs from its sealed ID")
            rows.append(row)
    grouped = defaultdict(list)
    by_cell: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        condition_id = row["condition"]
        if (condition_id not in manifest["conditions"] or row["seed"] not in manifest["seeds"] or
            row["benchmark"] != manifest["benchmark"] or
            row["task"] != manifest["task"] or row["split"] != manifest["split"] or
            row["condition_spec"] != manifest["condition_specs"][condition_id]):
            raise ValueError("attempt does not match frozen campaign plan")
        record_manifest = json.loads((root / "attempts" / row["attempt_id"] / "manifest.json").read_text(encoding="utf-8"))
        expected_frozen = {"shared": manifest["frozen"]["shared"],
                           "condition": manifest["frozen"]["conditions"].get(condition_id)}
        if record_manifest["frozen"] != expected_frozen:
            raise ValueError("attempt does not match frozen campaign evidence")
        grouped[row["condition"]].append(row)
        key = (row["seed"], row["condition"])
        if key in by_cell:
            raise ValueError("multiple attempts for a condition/seed cell")
        by_cell[key] = row
    conditions = {}
    for condition in manifest["conditions"]:
        group = grouped[condition]
        valid = [r for r in group if r["native"]["valid"]]
        evaluable = [r for r in group if r["status"] == "completed"]
        successes = sum(r["native"]["success"] is True for r in valid)
        conditions[condition] = {
            "display_name": manifest["condition_specs"][condition]["display_name"], "attempted": len(group),
            "completed": sum(r["status"] == "completed" for r in group),
            "invalid_evidence": sum(r["status"] == "invalid_evidence" for r in group),
            "aborted": sum(r["status"] == "aborted" for r in group),
            "preflight_failed": sum(r["status"] == "preflight_failed" for r in group),
            "unjudged": sum(r["status"] == "unjudged" for r in group),
            "native_valid": len(valid), "native_successes": successes,
            "pilot_native_success_fraction": successes / len(valid) if valid else None,
            "evaluable_native_successes": sum(r["native"]["success"] is True for r in evaluable),
            "evaluable_native_success_fraction": sum(r["native"]["success"] is True for r in evaluable) /
            len(evaluable) if evaluable else None,
            "all_attempt_reliability": sum(r["status"] == "completed" and r["native"]["valid"] and
                                           r["evidence_complete"] for r in group) / len(group) if group else None,
            "unknown_usage_attempts": sum(r["usage_missing"] for r in group),
            "known_tokens": sum(r["tokens"] for r in group if r["tokens"] is not None)
            if any(r["tokens"] is not None for r in group) else None,
            "known_cost_usd": sum(r["cost_usd"] for r in group if r["cost_usd"] is not None)
            if any(r["cost_usd"] is not None for r in group) else None,
            "cost_unknown_attempts": sum(r["cost_usd"] is None for r in group),
            "model_call_ms_known": sum(r["model_call_ms"] for r in group if r["model_call_ms"] is not None)
            if any(r["model_call_ms"] is not None for r in group) else None,
            "gpt_calls_known": sum(r["gpt_calls"] for r in group if r["gpt_calls"] is not None)
            if any(r["gpt_calls"] is not None for r in group) else None,
            "additional_model": {key: manifest["condition_specs"][condition]["model"].get(key)
                                 for key in ("gpt_model_id", "gpt_provider", "gpt_inputs", "usage_source")}
            if manifest["condition_specs"][condition]["model"].get("gpt_model_id") else None,
            "gpt_tokens_known": sum(r["gpt_tokens"] for r in group if r["gpt_tokens"] is not None)
            if any(r["gpt_tokens"] is not None for r in group) else None,
            "gpt_cost_usd_known": sum(r["gpt_cost_usd"] for r in group if r["gpt_cost_usd"] is not None)
            if any(r["gpt_cost_usd"] is not None for r in group) else None,
            "gpt_usage_unknown_attempts": sum(r["gpt_tokens"] is None for r in group)
            if manifest["condition_specs"][condition]["model"].get("gpt_model_id") else None,
            "safety_events": sum(r["safety_events"] for r in group),
            "admission_refusals": sum(r["admission_refusals"] for r in group),
            "evidence_complete": sum(r["evidence_complete"] for r in group),
        }
    pairs = {}
    for seed in manifest["seeds"]:
        pairs[str(seed)] = {comparison["id"]: _pair(by_cell.get((seed, comparison["left"])),
                                                    by_cell.get((seed, comparison["right"])), comparison)
                            for comparison in manifest["comparisons"]}
    expected = {(seed, condition) for seed in manifest["seeds"] for condition in manifest["conditions"]}
    all_attempts_recorded = set(by_cell) == expected
    report = {"schema": "oeh.eval.report.v2", "benchmark": manifest["benchmark"], "split": manifest["split"],
              "task": manifest["task"], "planned_seeds": manifest["seeds"],
              "scope": "single-task pilot; not a full benchmark score",
              "planned_conditions": manifest["conditions"], "planned_comparisons": manifest["comparisons"],
              "all_attempts_recorded": all_attempts_recorded,
              "comparisons_valid": all(pair["status"] == "matched" for seed in pairs.values() for pair in seed.values()),
              "conditions": conditions, "matched_comparisons": pairs, "attempts": rows,
              "official_summary": str(root / "official-view/_summary.md")
              if (root / "official-view/_summary.md").is_file() else None}
    overrides = sorted({spec["budgets"]["native_step_limit"] for spec in manifest["condition_specs"].values()
                        if "step_limit_override" in (spec.get("budgets") or {})})
    if overrides:  # results run past the task file's limit are labelled so they are recorded apart (absent otherwise)
        report["step_limit"] = {"override": overrides, "label": "无行数上限",
                                "text": "; ".join(f"step_limit={n}（无行数上限）" for n in overrides)}
    if write:
        if manifest["split"] == "sealed" and not all_attempts_recorded:
            raise ValueError("sealed report remains closed until all planned attempts are recorded")
        atomic_json(root / "report.json", report)
    return report
