"""YAML-controlled campaign matrix: benchmarks × frozen panel cases × conditions 1/2/3.

``compile_matrix`` expands the spec (schema ``oeh.eval.matrix.v1``) into one campaign
config per selected panel case, in the exact schema each adapter loads, freezes the OEH
policy configs, and hashes every input and output into ``matrix.lock.json``. Configs are
final before any episode runs, so resuming never needs a config edit. ``run_matrix``
verifies the lock and runs the cases in order through ``run_campaign``, reusing every
sealed attempt; ``matrix_status`` prints the cases × conditions grid.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from . import compute, serving
from .campaign import _attempt_id, run_campaign
from .report import seal_failure_class
from .contracts import safe_id
from .matrix_emit import (CASE_KNOBS, ESCALATION_FIELDS, NVIDIA_SMI, PROVISIONAL, CompileError, EmitContext, PodState,
                          ROLES, block_keys, emitter_for, host_directory, parse_gpu, spec_check_for, tracked_diff)
from .panel import BENCHMARKS as PANEL_BENCHMARKS, SCHEMA as PANEL_SCHEMA
from .record import RERUN_CLASSES, plain, sha_file
from .registry import applied, launch_environment, load_config
from .report import _field
from .tables import CASE_SCHEMA, benchmark_key, read_case_list

SPEC_SCHEMA = "oeh.eval.matrix.v1"
LOCK_SCHEMA = "oeh.eval.matrix_lock.v1"
PROGRESS_SCHEMA = "oeh.eval.matrix_progress.v1"
TOP_KEYS = {"schema", "campaign_id", "roots", "panel", "state", "roles", "defaults", "conditions", "brain",
            "escalation", "comparisons", "benchmarks"}
# Optional top-level blocks: `analysis` fixes how results are counted before any is seen (frozen into the lock);
# `condition_order` says in which order each case runs its conditions (see condition_order()); `review` configures
# the oeh_review condition's teacher; `hybrid_v4` when OEH hybrid v4 consults that teacher (its on_stall block).
OPTIONAL_TOP_KEYS = {"analysis", "condition_order", "review", "hybrid_v4"}
CONDITION_ORDERS = ("seeded", "listed")
DEFAULT_CONDITION_ORDER = "seeded"
ANALYSIS_KEYS = {"primary_basis"}
PRIMARY_BASES = ("planned", "judged")
DEFAULT_ANALYSIS = {"primary_basis": "planned"}
DEFAULT_KEYS = {"split", "wall_seconds", "decision_seconds", "compute", "evidence"}
BRAIN_KEYS = {"provider", "model", "reasoning_effort", "codex_version", "providers", "max_calls", "max_tokens",
              "decision_seconds", "quota_stop_percent", "usage_source"}
ESCALATION_KEYS = {"review_period_s", "cooldown_s", "stall_window_s", "stall_min_travel_m", "stall_gripper_reversals"}
# `review` (in OPTIONAL_TOP_KEYS) configures an oeh_review condition's GPT teacher (oeh_policy review mode); required
# only when one is declared.
REVIEW_TEACHER_KEYS = {"model", "reasoning_effort"}
# Where each teacher transport's credentials live, as a path (never the credentials): an API's key file (OpenAI,
# Anthropic, an OpenAI-compatible endpoint), or the file listing Codex or Claude Code login directories.
REVIEW_CREDENTIAL_KEYS = {"openai_responses": "api_key_file", "codex_app_server": "codex_accounts_file",
                          "anthropic_messages": "api_key_file", "claude_code": "claude_accounts_file",
                          "openai_chat": "api_key_file", "dsh": "codex_accounts_file"}
PLACEHOLDER = re.compile(r"FILL_[A-Za-z0-9_]*")
ROOT_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class LockError(ValueError):
    """The compiled matrix no longer matches what was locked; recompile into a new directory."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


# ---------------------------------------------------------------- spec

def _substitute(value: Any, roots: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match) -> str:
            if match.group(1) not in roots:
                raise CompileError(f"unknown root ${{{match.group(1)}}} in {value!r}")
            return roots[match.group(1)]
        return ROOT_REFERENCE.sub(replace, value)
    if isinstance(value, list):
        return [_substitute(item, roots) for item in value]
    if isinstance(value, dict):
        return {key: _substitute(item, roots) for key, item in value.items()}
    return value


def _require(mapping: Any, keys: Iterable[str], where: str, *, exact: bool = False) -> None:
    if not isinstance(mapping, Mapping):
        raise CompileError(f"{where} must be a mapping")
    missing = sorted(set(keys) - set(mapping))
    unknown = sorted(set(mapping) - set(keys)) if exact else []
    if missing or unknown:
        raise CompileError(f"{where}: " + "; ".join(filter(None, (
            f"missing {missing}" if missing else "", f"unknown {unknown}" if unknown else ""))))


def _positive(value: Any, where: str, *, integer: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)) or value <= 0:
        raise CompileError(f"{where} must be a positive {'integer' if integer else 'number'}, got {value!r}")


def _mappings(items: Any, where: str) -> list[Mapping[str, Any]]:
    if not isinstance(items, list) or any(not isinstance(item, Mapping) for item in items):
        raise CompileError(f"{where} must be a list of mappings")
    return items


def load_spec(path: Path, roots: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Parse and validate a matrix spec; ``${root}`` references resolve from ``roots`` (CLI) or the spec."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CompileError(f"{path}: not valid JSON: {exc}") from exc
    else:
        try:
            import yaml
        except ImportError as exc:
            raise CompileError("PyYAML is required for YAML matrix specs: pip install 'oeh-eval[matrix]'") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise CompileError(f"{path}: not valid YAML: {exc}") from exc
    _require(data, TOP_KEYS, "matrix spec")
    unknown = sorted(set(data) - TOP_KEYS - OPTIONAL_TOP_KEYS)
    if unknown:
        raise CompileError(f"matrix spec: unknown {unknown}")
    # The primary basis is the one the headline reports (review 2026-09-28: the two bases can disagree in sign);
    # `planned` counts every planned attempt that is not excluded as infrastructure or a benchmark void.
    analysis = data.get("analysis", DEFAULT_ANALYSIS)
    _require(analysis, ANALYSIS_KEYS, "analysis", exact=True)
    if analysis["primary_basis"] not in PRIMARY_BASES:
        raise CompileError(f"analysis.primary_basis must be one of {list(PRIMARY_BASES)}")
    if data.get("condition_order", DEFAULT_CONDITION_ORDER) not in CONDITION_ORDERS:
        raise CompileError(f"condition_order must be one of {list(CONDITION_ORDERS)}")
    if data["schema"] != SPEC_SCHEMA or not safe_id(str(data["campaign_id"])):
        raise CompileError(f"expected {SPEC_SCHEMA} with a safe campaign_id")
    declared = data["roots"]
    if not isinstance(declared, Mapping) or any(not isinstance(value, str) or not value for value in declared.values()):
        raise CompileError("roots must map root names to paths")
    merged = {**{str(k): v for k, v in declared.items()}, **dict(roots or {})}
    unknown = sorted(set(roots or {}) - set(declared))
    if unknown:
        raise CompileError(f"--root names roots the spec does not declare: {unknown}")
    spec = _substitute({key: value for key, value in data.items() if key != "roots"}, merged)
    spec["roots"] = merged
    for key in ("panel", "state"):
        if not isinstance(spec[key], str) or not spec[key]:
            raise CompileError(f"{key} must be a path")
    _require(spec["defaults"], DEFAULT_KEYS, "defaults", exact=True)
    defaults = spec["defaults"]
    if defaults["split"] not in {"development", "sealed"}:
        raise CompileError("defaults.split must be development or sealed")
    if defaults["wall_seconds"] is not None:
        _positive(defaults["wall_seconds"], "defaults.wall_seconds", integer=True)
    elif not _unbounded_wall({name for name, block in spec["benchmarks"].items() if block.get("enabled")}):
        raise CompileError("null defaults.wall_seconds is supported only for RoboDojo-only specs")
    _positive(defaults["decision_seconds"], "defaults.decision_seconds")
    _require(defaults["compute"], (), "defaults.compute")
    if "serving" in defaults["compute"]:
        from . import serving
        layout = defaults["compute"]["serving"]
        flavor = layout.get("flavor", "official") if isinstance(layout, Mapping) else "official"
        problems = serving.static_issues(defaults["compute"], flavor)
        if problems:
            raise CompileError("defaults.compute: " + "; ".join(problems))
    _require(defaults["evidence"], {"direct", "oeh"}, "defaults.evidence", exact=True)
    if any(not isinstance(items, list) or not all(isinstance(item, str) for item in items)
           for items in defaults["evidence"].values()):
        raise CompileError("defaults.evidence must list evidence names per condition kind")
    _require(spec["brain"], BRAIN_KEYS, "brain", exact=True)
    for key in ("max_calls", "max_tokens"):
        _positive(spec["brain"][key], f"brain.{key}", integer=True)
    _positive(spec["brain"]["decision_seconds"], "brain.decision_seconds")
    _require(spec["escalation"], ESCALATION_KEYS, "escalation", exact=True)
    for key, value in spec["escalation"].items():
        _positive(value, f"escalation.{key}", integer=key == "stall_gripper_reversals")
    conditions = _mappings(spec["conditions"], "conditions")
    declared = [str(item.get("role")) for item in conditions]
    # Each role at most once, at least one: a direct-only campaign (rdmem-v1) declares only direct, and its OEH arm
    # is compiled later into its own lock, on the same panel cases and compute, declaring only its OEH role(s).
    if not declared or len(set(declared)) != len(declared) or set(declared) - set(ROLES):
        raise CompileError(f"conditions must declare one or more of {list(ROLES)}, each at most once")
    teacher_roles = [role for role in declared if role in ("oeh_review", "oeh_hybrid_v4")]
    if "oeh_hybrid_v4" in declared:
        # OEH hybrid v4: the review block's teacher as slow brain, consulted only when OpenWAM stalls.
        v4 = spec.get("hybrid_v4")
        if not isinstance(v4, Mapping) or set(v4) != {"on_stall"} or not isinstance(v4["on_stall"], Mapping):
            raise CompileError("an oeh_hybrid_v4 condition needs the spec's hybrid_v4 block with exactly on_stall")
        try:
            from oeh_policy.takeover import validate_on_stall
        except ImportError:  # the freeze, in the policy environment, checks it then
            validate_on_stall = None
        if validate_on_stall is not None:
            try:
                validate_on_stall(v4["on_stall"])
            except ValueError as exc:
                raise CompileError(f"hybrid_v4: {exc}") from None
        if {"schedule", "on_stall"} & set(spec.get("review") or {}):
            raise CompileError("the review block is the every-chunk teacher's; hybrid_v4 sets the on_stall schedule")
    elif "hybrid_v4" in spec:
        raise CompileError("hybrid_v4 configures an oeh_hybrid_v4 condition; the spec declares none")
    if teacher_roles:
        review = spec.get("review")
        if not isinstance(review, Mapping) or not isinstance(review.get("teacher"), Mapping):
            raise CompileError(f"an {teacher_roles[0]} condition needs the spec's review block with its teacher")
        api = review["teacher"].get("api", "openai_responses")
        if api not in REVIEW_CREDENTIAL_KEYS:
            raise CompileError(f"review.teacher.api must be one of {sorted(REVIEW_CREDENTIAL_KEYS)}, got {api!r}")
        _require(review["teacher"], REVIEW_TEACHER_KEYS | {REVIEW_CREDENTIAL_KEYS[api]}, "review.teacher")
        if "task" in review:
            raise CompileError("review.task is set per case by compile, not in the spec")
    elif "review" in spec:
        raise CompileError("review configures an oeh_review or oeh_hybrid_v4 condition; the spec declares none")
    for item in conditions:
        _require(item, {"id", "role", "display_name"}, f"condition {item.get('id')}", exact=True)
        if not safe_id(item["id"]) or not isinstance(item["display_name"], str) or not item["display_name"].strip():
            raise CompileError(f"condition {item['id']!r} needs a safe id and a display name")
    if len({item["id"] for item in conditions}) != len(conditions):
        raise CompileError("condition ids must be unique")
    for item in _mappings(spec["comparisons"], "comparisons"):
        _require(item, {"id", "left", "right", "match_on", "require_equal"}, f"comparison {item.get('id')}")
        if item["left"] not in declared or item["right"] not in declared:
            raise CompileError(f"comparison {item['id']} must name declared condition roles {declared}")
    if not isinstance(spec["roles"], list) or not spec["roles"] or not all(isinstance(r, str) for r in spec["roles"]):
        raise CompileError("roles must list the panel case roles to compile (e.g. [pilot, real])")
    if not isinstance(spec["benchmarks"], Mapping):
        raise CompileError("benchmarks must map benchmark names to blocks")
    benchmarks = {}
    for name, block in spec["benchmarks"].items():
        key = benchmark_key(name)
        if key not in PANEL_BENCHMARKS:
            raise CompileError(f"unknown benchmark {name!r}; expected one of {list(PANEL_BENCHMARKS)}")
        if not isinstance(block, Mapping):
            raise CompileError(f"benchmarks.{name} must be a mapping")
        adapter = benchmark_key(block.get("adapter", key))
        emitter_for(adapter)
        required, optional = block_keys(adapter)
        _require(block, set(required), f"benchmarks.{name}")
        unknown = sorted(set(block) - set(required) - optional - {"adapter"})
        if unknown:
            raise CompileError(f"benchmarks.{name}: unknown keys {unknown}")
        check = spec_check_for(adapter)  # a bench row's Provider checks its own block (RoboTwin: robotwin_provider)
        if check is not None and block.get("enabled", True):
            check(spec, block, declared, name)
        for knob in ("first_decision_seconds", "decision_seconds", "native_step_limit"):
            if knob in block:
                _positive(block[knob], f"benchmarks.{name}.{knob}", integer=knob == "native_step_limit")
        overrides = block.get("case_overrides") or {}
        if not isinstance(overrides, Mapping):
            raise CompileError(f"benchmarks.{name}.case_overrides must map panel case ids to knobs")
        for case_id, knobs in overrides.items():
            if not isinstance(knobs, Mapping) or not knobs or set(knobs) - set(CASE_KNOBS):
                raise CompileError(f"benchmarks.{name}.case_overrides.{case_id} may set only {list(CASE_KNOBS)}")
            for knob, value in knobs.items():
                _positive(value, f"benchmarks.{name}.case_overrides.{case_id}.{knob}",
                          integer=knob == "native_step_limit")
        launch = block.get("launch_environment") or {}
        if not isinstance(launch, Mapping) or any(
                not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable) or
                not isinstance(value, str) for variable, value in launch.items()):
            raise CompileError(f"benchmarks.{name}.launch_environment must map variable names to strings")
        benchmarks[key] = {**block, "adapter": adapter}
    spec["benchmarks"] = benchmarks
    return spec


def _unbounded_wall(enabled: set) -> bool:
    """Whether a spec whose enabled benchmark blocks are named `enabled` may set a null defaults.wall_seconds: one or
    more, and the bench row of every one declares the capability unbounded_wall (oeh_eval.plugins; RoboDojo's row only,
    so the refusal's text still names it). The names are the spec's keys as written, as before the capability."""
    from . import plugins
    return bool(enabled) and enabled <= set(plugins.declaring("unbounded_wall"))


def _panel_cases(panel: Any, panel_path: Path) -> dict[str, dict[str, Any]]:
    """The panel's frozen benchmarks, with every case a mapping that names its id and role."""
    if panel.get("schema") != PANEL_SCHEMA or not isinstance(panel.get("benchmarks"), Mapping):
        raise CompileError(f"{panel_path}: expected a {PANEL_SCHEMA} task panel with benchmarks")
    for name, entry in panel["benchmarks"].items():
        if not isinstance(entry, Mapping):
            raise CompileError(f"{panel_path}: benchmarks.{name} must be a mapping")
        for case in _mappings(entry.get("cases") or [], f"{panel_path}: benchmarks.{name}.cases"):
            if not isinstance(case.get("case_id"), str) or not isinstance(case.get("role"), str):
                raise CompileError(f"{panel_path}: every {name} case needs a case_id and a role")
    return panel["benchmarks"]


def _placeholders(value: Any) -> list[str]:
    return sorted(set(PLACEHOLDER.findall(json.dumps(value))))


# ---------------------------------------------------------------- compile

def config_compute(config: Mapping[str, Any]) -> dict[str, str]:
    """The GPU model and driver of the host that runs a case (one host runs a whole case), as every condition of its
    campaign config froze them. With remote serving in every condition the policy runs on the inference pod's GPU,
    which may differ: the runner's host is the simulator's (env_gpu_model); the service checks its own GPU."""
    frozen, remote = set(), []
    for condition in (config.get("conditions") or {}).values():
        compute = condition.get("compute") or {}
        remote.append(serving.is_remote(compute))
        frozen.add((compute.get("policy_gpu_model"), compute.get("env_gpu_model"), compute.get("driver_version")))
    if len(frozen) != 1:
        raise ValueError(f"the conditions freeze different GPUs or drivers: {sorted(map(str, frozen))}")
    policy_gpu, env_gpu, driver = frozen.pop()
    if not policy_gpu or not env_gpu or not driver or (env_gpu != policy_gpu and not all(remote)):
        raise ValueError(f"the conditions do not freeze one GPU model and driver ({policy_gpu}, {env_gpu}, {driver})")
    return {"gpu_model": env_gpu, "driver_version": driver}


def uniformity_issues(spec: Mapping[str, Any], block: Mapping[str, Any], config: Mapping[str, Any],
                      frozen: Mapping[str, Path | str]) -> list[str]:
    """Condition 3's thresholds and budgets are the same on every benchmark (plan section 1).

    Every frozen OEH config's runtime wall is the campaign attempt wall (defaults.wall_seconds, which every
    condition's budgets carry too): the runtime starts after the attempt does, so its equal limit never ends an
    episode before the campaign's own, which all three conditions share. Every hybrid's slow brain, its decision
    limit (brain.decision_seconds) and its escalation thresholds are the spec's; only control_hz is per benchmark.
    """
    wall, brain, issues = spec["defaults"]["wall_seconds"], spec["brain"], []
    for condition_id, condition in (config.get("conditions") or {}).items():
        if (condition.get("budgets") or {}).get("wall_seconds") != wall:
            issues.append(f"{condition_id}: budgets.wall_seconds is not the spec's attempt wall {wall}")
    for role, path in frozen.items():
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        if cfg.get("wall_seconds") != wall:
            issues.append(f"{role}: the frozen OEH config's wall_seconds {cfg.get('wall_seconds')!r} is not the "
                          f"campaign attempt wall {wall}")
        if role in ("oeh_review", "oeh_hybrid_v4"):
            wanted = dict(spec.get("review") or {})
            if role == "oeh_hybrid_v4":
                wanted.update(schedule="on_stall", on_stall=(spec.get("hybrid_v4") or {}).get("on_stall"))
            different = _subset_differences(wanted, cfg.get("review") or {}, "review")
            if different:
                issues.append(f"{role}: frozen settings {different} differ from the spec's review block")
            elif role == "oeh_review" and "schedule" in (cfg.get("review") or {}):
                issues.append("oeh_review: the frozen config sets a review schedule; the review arm has none")
            continue
        if role != "oeh_hybrid":
            continue
        if cfg.get("decision_seconds") != brain["decision_seconds"]:
            issues.append(f"oeh_hybrid: decision_seconds {cfg.get('decision_seconds')!r} is not the slow brain's "
                          f"limit brain.decision_seconds {brain['decision_seconds']}")
        frozen_brain = cfg.get("brain") or {}
        different = [key for key in ("provider", "model", "max_calls", "max_tokens") if frozen_brain.get(key) != brain[key]]
        if different:
            issues.append(f"oeh_hybrid: brain {different} differ from the spec's brain")
        escalation = {key: value for key, value in (cfg.get("escalation") or {}).items() if key != "control_hz_source"}
        expected = {"control_hz": block.get("control_hz"), **{key: spec["escalation"][key] for key in ESCALATION_FIELDS}}
        if escalation != expected:
            issues.append(f"oeh_hybrid: escalation {escalation} is not the spec's {expected}")
    return issues


def _subset_differences(wanted: Mapping[str, Any], frozen: Mapping[str, Any], where: str) -> list[str]:
    """The spec's settings that the frozen config does not hold; keys the spec leaves out take the runtime's
    defaults (frozen explicitly) and are not compared."""
    different = []
    for key, value in wanted.items():
        if isinstance(value, Mapping) and isinstance(frozen.get(key), Mapping):
            different += _subset_differences(value, frozen[key], f"{where}.{key}")
        elif frozen.get(key) != value:
            different.append(f"{where}.{key}")
    return sorted(different)


def compile_matrix(spec_path: Path, out: Path, *, state: Path | None = None, roles: Sequence[str] | None = None,
                   benchmarks: Sequence[str] | None = None, roots: Mapping[str, str] | None = None,
                   references: Mapping[str, Path] | None = None, host_state: Path | None = None,
                   case_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Emit every selected case's final campaign config and frozen policy configs, then the lock.

    The compute identity (GPU model, driver) is the compiling host's record, ``<state>/hosts/<hostname>/``, or
    ``host_state``: another pod's record, to compile for that pod. ``run_matrix`` runs a case only on a host
    whose own record matches it.
    """
    spec_path = Path(spec_path).resolve()
    spec_sha = sha_file(spec_path)
    spec = load_spec(spec_path, roots)
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise CompileError(f"{out} is not empty; compile into a new directory (configs are never edited in place)")
    if _placeholders(spec):
        raise CompileError(f"the spec itself holds placeholders: {_placeholders(spec)}")
    selected_roles = list(roles or spec["roles"])
    names = [benchmark_key(item) for item in benchmarks] if benchmarks else \
        [name for name, block in spec["benchmarks"].items() if block.get("enabled", True)]
    unknown = sorted(set(names) - set(spec["benchmarks"]))
    if unknown or not names:
        raise CompileError(f"benchmarks {unknown or names} are not declared in the spec")
    pod = PodState(Path(state) if state else Path(spec["state"]), host_state)
    compute_host = pod.host_record()
    panel_path = Path(spec["panel"]).expanduser().resolve()
    panel = pod.json(panel_path)
    if not isinstance(panel, Mapping):
        raise CompileError(f"{panel_path}: expected a {PANEL_SCHEMA} task panel")
    panel_benchmarks = _panel_cases(panel, panel_path)
    panel_sha = pod.sources[str(panel_path)]
    out.mkdir(parents=True, exist_ok=True)
    cases, errors, warnings, emitted_files = [], [], [], {}
    pins: dict[str, dict[str, dict[str, str]]] = {}
    launches: dict[str, dict[str, str]] = {}  # the launch_environment every case config of a benchmark carries
    order = [name for name in PANEL_BENCHMARKS if name in names]
    listed: set[str] = set()
    for name in order:
        block = spec["benchmarks"][name]
        entry = panel_benchmarks.get(name) or {}
        if entry.get("status") != "frozen":
            errors.append(f"{name}: the task panel is not frozen for this benchmark")
            continue
        panel_cases = [case for case in entry.get("cases") or [] if case.get("role") in selected_roles]
        if case_ids is not None:  # --cases-from: only these panel cases enter the lock
            panel_cases = [case for case in panel_cases if case["case_id"] in set(case_ids)]
            listed.update(case["case_id"] for case in panel_cases)
        if not panel_cases:
            errors.append(f"{name}: the panel has no case with role in {selected_roles}")
        unknown_cases = sorted(set(block.get("case_overrides") or {}) -
                               {case["case_id"] for case in entry.get("cases") or []})
        if unknown_cases:
            errors.append(f"{name}: case_overrides name cases the panel does not hold: {unknown_cases}")
        reference = (references or {}).get(name)
        ctx = EmitContext(spec, name, block, pod, panel_path, panel_sha, out,
                          Path(reference).expanduser().resolve() if reference else None)
        for case in panel_cases:
            try:
                emitted = emitter_for(block["adapter"])(ctx, case)
            except CompileError as exc:
                errors.append(f"{name}/{case.get('case_id')}: {exc}")
                continue
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                errors.append(f"{name}/{case.get('case_id')}: malformed panel case or spec block "
                              f"({type(exc).__name__}: {exc})")
                continue
            config_path = out / "configs" / name / f"{case['case_id']}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(emitted.config, indent=2) + "\n", encoding="utf-8")
            for path in [config_path] + [Path(item[key]) for item in emitted.policy_configs.values()
                                         for key in ("template", "path")]:
                emitted_files[str(path)] = sha_file(path)
            warnings += [f"{name}/{case['case_id']}: {item}" for item in emitted.warnings]
            pins.setdefault(name, {}).update(emitted.pins)
            ordering = spec.get("condition_order", DEFAULT_CONDITION_ORDER)
            launches.setdefault(name, dict(emitted.config.get("launch_environment") or {}))
            cases.append({"benchmark": name, "case_id": case["case_id"], "case_role": case.get("role"),
                          "domain": case.get("domain"), "task": emitted.campaign_task, "seeds": emitted.seeds,
                          "config": str(config_path), "config_sha256": emitted_files[str(config_path)],
                          "output": str(out / name / case["case_id"]), "condition_roles": emitted.condition_roles,
                          "condition_order": {str(seed): condition_order(ordering, spec["campaign_id"], name,
                                                                         case["case_id"], seed,
                                                                         list(emitted.condition_roles))
                                              for seed in emitted.seeds},
                          "display_names": {item["id"]: item["display_name"] for item in spec["conditions"]},
                          "policy_configs": {role: {"path": item["path"], "sha256": item["sha256"]}
                                             for role, item in emitted.policy_configs.items()},
                          "unfrozen": emitted.unfrozen})
            try:
                cases[-1]["compute"] = config_compute(emitted.config)
            except ValueError as exc:
                errors.append(f"{name}/{case['case_id']}: {exc}")
                continue
            if not compute.same_compute(cases[-1]["compute"]["gpu_model"], cases[-1]["compute"]["driver_version"],
                                        compute_host["gpu_model"], compute_host["driver_version"]):
                errors.append(f"{name}/{case['case_id']}: froze {cases[-1]['compute']}, not the compute host's "
                              f"record {compute_host['nvidia_smi']}")
            errors += [f"{name}/{case['case_id']}: {issue}" for issue in uniformity_issues(
                spec, block, emitted.config, {role: item["path"] for role, item in emitted.policy_configs.items()})]
    if case_ids is not None and set(case_ids) - listed:
        errors.append(f"--cases-from names cases no selected benchmark's panel holds with role in {selected_roles}: "
                      f"{sorted(set(case_ids) - listed)}")
    placeholders = [f"{path}: {', '.join(found)}" for path in emitted_files
                    if (found := sorted(set(PLACEHOLDER.findall(Path(path).read_text(encoding="utf-8")))))]
    if placeholders:
        errors.append("unresolved placeholders:\n  " + "\n  ".join(placeholders))
    for case in cases if not errors else []:
        try:
            loaded = load_config(Path(case["config"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{case['benchmark']}/{case['case_id']}: the adapter refuses the emitted config: {exc}")
            continue
        panel_case = getattr(loaded, "panel", None)
        if panel_case is not None and panel_case.case_id != case["case_id"]:
            errors.append(f"{case['benchmark']}/{case['case_id']}: config binds panel case {panel_case.case_id}")
        if case["benchmark"] not in {name for name, block in spec["benchmarks"].items()
                                     if block["adapter"] in PROVISIONAL}:
            # Cheap here (no checkpoint hashing): pinned loop files, task identity, git heads, protocol drift.
            try:
                loaded.freeze_shared()
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
                errors.append(f"{case['benchmark']}/{case['case_id']}: the adapter's shared freeze fails: "
                              f"{type(exc).__name__}: {exc}")
        launch = getattr(loaded, "openwam_launch", None)
        for condition in loaded.conditions.values() if launch else ():
            policy_config = condition.configuration.get("policy_config")
            if policy_config:
                frozen = json.loads(Path(policy_config).read_text(encoding="utf-8")).get("openwam") or {}
                for key, variable in (("openwam_root", "OPENWAM_ROOT"), ("openwam_deploy_config", "OPENWAM_DEPLOY_CONFIG")):
                    if str(Path(str(frozen.get(key))).resolve()) != str(Path(launch[variable]).resolve()):
                        errors.append(f"{case['benchmark']}/{case['case_id']}: {condition.id} freezes openwam.{key} "
                                      f"{frozen.get(key)!r}, but every launcher is given {launch[variable]!r}")
        for comparison in loaded.comparisons:
            for side in (comparison.left, comparison.right):
                spec_view = plain(loaded.conditions[side])
                unresolved = [item for item in comparison.require_equal if _field(spec_view, item) is None]
                if unresolved:
                    errors.append(f"{case['benchmark']}/{case['case_id']}: comparison {comparison.id} requires "
                                  f"{unresolved} equal, which {side}'s sealed condition spec does not hold; the pair "
                                  "could never match")
    if errors:
        raise CompileError(f"matrix compile failed ({len(errors)} problem(s)); nothing is locked, remove {out} "
                           "before compiling again:\n- " + "\n- ".join(errors))
    lock = {"schema": LOCK_SCHEMA, "matrix_id": spec["campaign_id"], "compiled_utc": _now(),
            "spec": {"path": str(spec_path), "sha256": spec_sha},
            "roots": spec["roots"], "panel": {"path": str(panel_path), "sha256": panel_sha},
            "state": str(pod.directory), "roles": selected_roles, "output_root": str(out),
            **({"case_ids": sorted(set(case_ids))} if case_ids is not None else {}),
            "conditions": spec["conditions"],
            "condition_order": spec.get("condition_order", DEFAULT_CONDITION_ORDER),
            "benchmarks": {name: {"adapter": spec["benchmarks"][name]["adapter"], "pins": pins.get(name, {}),
                                  "emitter": "provisional" if spec["benchmarks"][name]["adapter"] in PROVISIONAL
                                  else "final",
                                  "launch_environment": launches.get(name, {})}
                           for name in order},
            "analysis": dict(spec.get("analysis", DEFAULT_ANALYSIS)),
            "brain": spec["brain"], "compute_host": compute_host, "cases": cases, "files": emitted_files,
            "sources": dict(sorted(pod.sources.items())), "warnings": warnings}
    lock["body_sha256"] = hashlib.sha256(_canonical(lock)).hexdigest()
    _write_json(out / "matrix.lock.json", lock)
    return lock


def condition_order(ordering: str, campaign_id: str, benchmark: str, case_id: str, seed: int,
                    conditions: Sequence[str]) -> list[str]:
    """The order one case runs its conditions for one seed (ledger ORDER).

    ``listed``: the emitted order (direct first), as before. ``seeded``: a permutation that depends only on the
    campaign id, benchmark, case and seed (each condition ranked by a sha256 of those and its id), so any cache,
    warm-up or time-of-day effect no longer lines up with one arm, and a recompile reproduces it. The lock records
    the order of every case; the run follows the recorded order, never this function.
    """
    if ordering == "listed":
        return list(conditions)
    return sorted(conditions, key=lambda condition: hashlib.sha256(
        "\0".join((campaign_id, benchmark, case_id, str(seed), condition)).encode()).hexdigest())


# ---------------------------------------------------------------- lock

def verify_lock(path: Path) -> dict[str, Any]:
    """Every hash the compile recorded must still hold before anything runs."""
    path = Path(path).resolve()
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schema") != LOCK_SCHEMA:
        raise LockError(f"{path}: expected {LOCK_SCHEMA}")
    body = {key: value for key, value in lock.items() if key != "body_sha256"}
    problems = []
    if hashlib.sha256(_canonical(body)).hexdigest() != lock.get("body_sha256"):
        problems.append("matrix.lock.json was edited after compile")
    for label, item in (("spec", lock["spec"]), ("panel", lock["panel"])):
        if not Path(item["path"]).is_file() or sha_file(Path(item["path"])) != item["sha256"]:
            problems.append(f"{label} changed: {item['path']}")
    for kind in ("files", "sources"):
        for name, digest in lock[kind].items():
            if not Path(name).is_file():
                problems.append(f"{kind[:-1]} missing: {name}")
            elif sha_file(Path(name)) != digest:
                problems.append(f"{kind[:-1]} changed: {name}")
    for benchmark, pins in sorted(lock["benchmarks"].items()):
        for key, pin in sorted(pins.get("pins", {}).items()):
            process = subprocess.run(["git", "-C", pin["root"], "rev-parse", "HEAD"], capture_output=True, text=True,
                                     check=False)
            if process.returncode != 0 or process.stdout.strip() != pin["head"]:
                problems.append(f"{benchmark}: {key} checkout {pin['root']} is at "
                                f"{process.stdout.strip() or 'no git head'}, locked at {pin['head']}")
            elif "diff_sha256" in pin:  # locks compiled before PIN-DIFF hold the head only
                try:
                    live = tracked_diff(pin["root"])
                except CompileError as exc:
                    problems.append(f"{benchmark}: {key} checkout {pin['root']}: {exc}")
                    continue
                if live["diff_sha256"] != pin["diff_sha256"]:
                    problems.append(f"{benchmark}: {key} checkout {pin['root']} has tracked edits other than the "
                                    f"locked ones: now {live['dirty'] or 'clean'}, locked "
                                    f"{pin['dirty'] or 'clean'} (git diff HEAD sha256 {live['diff_sha256']}, "
                                    f"locked {pin['diff_sha256']})")
    if problems:
        raise LockError("lock verification failed; recompile into a new directory:\n- " + "\n- ".join(problems))
    return lock


def _lock_sha(path: Path) -> str:
    return sha_file(Path(path).resolve())


def parse_shard(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(value))
    if not match or not 1 <= int(match.group(1)) <= int(match.group(2)):
        raise ValueError(f"--shard must be i/n with 1 <= i <= n, got {value!r}")
    return int(match.group(1)), int(match.group(2))


def select_cases(lock: Mapping[str, Any], benchmarks: Sequence[str] = (), cases: Sequence[str] = (),
                 shard: tuple[int, int] | None = None) -> list[dict]:
    """Locked cases in lock order, filtered by benchmark and case id, then shard i/n: every n-th case from the i-th."""
    wanted = {benchmark_key(item) for item in benchmarks}
    selected = [case for case in lock["cases"] if (not wanted or case["benchmark"] in wanted) and
                (not cases or case["case_id"] in cases)]
    missing = sorted(set(cases) - {case["case_id"] for case in lock["cases"]})
    if missing or (wanted - {case["benchmark"] for case in lock["cases"]}):
        raise ValueError(f"not in the lock: {missing or sorted(wanted)}")
    if shard is not None:
        index, count = shard
        selected = [case for position, case in enumerate(selected) if position % count == index - 1]
    if not selected:
        raise ValueError("the selection matches no locked case")
    return selected


def _condition_ids(case: Mapping[str, Any], wanted: Sequence[str]) -> list[str] | None:
    if not wanted:
        return None
    by_role = {role: condition for condition, role in case["condition_roles"].items()}
    ids = [by_role.get(item, item) for item in wanted]
    unknown = sorted(set(ids) - set(case["condition_roles"]))
    if unknown:
        raise ValueError(f"{case['case_id']}: unknown condition {unknown}; use an id or a role {list(ROLES)}")
    return ids


# ---------------------------------------------------------------- run

def _case_record(lock: Mapping[str, Any], case: Mapping[str, Any], lock_sha: str) -> dict[str, Any]:
    return {"schema": CASE_SCHEMA, "matrix_id": lock["matrix_id"], "benchmark": case["benchmark"],
            "case_id": case["case_id"], "case_role": case["case_role"], "domain": case["domain"],
            "task": case["task"], "seeds": case["seeds"], "condition_roles": case["condition_roles"],
            "display_names": case["display_names"], "config": case["config"],
            "config_sha256": case["config_sha256"], "lock_sha256": lock_sha,
            **({"condition_order": case["condition_order"]} if "condition_order" in case else {})}


def _unsealed(output: Path) -> list[Path]:
    attempts = output / "attempts"
    return sorted(path for path in attempts.iterdir() if path.is_dir() and not (path / "seal.json").is_file()) \
        if attempts.is_dir() else []


def _attempt_status(output: Path, task: str, seed: int, condition: str) -> str:
    path = output / "attempts" / _attempt_id(task, seed, condition)
    if (path / "seal.json").is_file():
        try:
            return str(json.loads((path / "seal.json").read_text(encoding="utf-8")).get("status"))
        except json.JSONDecodeError:
            return "unreadable_seal"
    return "unsealed" if path.is_dir() else "pending"


def case_statuses(case: Mapping[str, Any], output: Path | None = None) -> dict[str, str]:
    """Sealed status per condition (never the outcome, so a sealed split stays closed)."""
    output = Path(output or case["output"])
    return {condition: ";".join(_attempt_status(output, case["task"], seed, condition) for seed in case["seeds"])
            for condition in case["condition_roles"]}


class _Stop:
    """First SIGINT/SIGTERM: finish the running attempt, then stop. Second: abort that attempt too.

    ``external()`` (optional) is asked wherever a signal is: a reason it returns (e.g. a budget the caller enforces)
    stops the run the way a first signal does, after the running attempt seals.
    """

    def __init__(self, external: Callable[[], str | None] | None = None) -> None:
        self.signal: str | None = None
        self.refusal: str | None = None  # a provider refused the operator's key, model or budget: stop, say why
        self.external = external

    def requested(self) -> bool:
        if self.signal is None and self.external is not None:
            reason = self.external()
            if reason:
                self.signal = str(reason)
                print(f"[matrix] {self.signal}: stopping after the current attempt seals", file=sys.stderr, flush=True)
        return self.signal is not None

    def __call__(self, signum, frame) -> None:
        name = signal.Signals(signum).name
        if self.signal is None:
            self.signal = name
            print(f"[matrix] {name}: stopping after the current attempt seals; send it again to abort the attempt "
                  "(its directory then stays unsealed)", file=sys.stderr, flush=True)
            return
        raise KeyboardInterrupt(name)


@contextlib.contextmanager
def _signals(handler: _Stop) -> Iterator[None]:
    previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


CLAIM = ".claim"
CLAIM_SCHEMA = "oeh.eval.matrix_claim.v1"
# A runner renews its claim's modification time while it runs the case. Only this host can check a process, so a
# claim from another host is stale only once it has gone this long without a renewal (ten heartbeats; the pods'
# clocks agree to within seconds). Before this, --release-stale-claims took every other host's claim as dead and
# stole live ones from pods sharing the lock (LIBERO-Plus sweep, 2026-09-27: two attempts aborted and were rerun).
CLAIM_HEARTBEAT_SECONDS = 60
CLAIM_STALE_SECONDS = 600
# The bench capability (oeh_eval.plugins CAPABILITY_KEYS) of the adapters whose attempts run on the GPU a bound runner
# names (compute.bound): `matrix run --gpu k` on a multi-GPU pod (docs/robodojo-multigpu/README.md); RoboDojo's row
# declares it. Any other adapter would still use the lock's policy_gpu/env_gpu, so a bound runner refuses its cases.
GPU_BINDING = "gpu_binding"


def default_runner_id() -> str:
    """The host name, as a safe id: runners on different pods of one volume must differ."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", socket.gethostname()).strip("-.") or "runner"
    return name if re.match(r"[A-Za-z0-9]", name) else "runner-" + name


def runner_identity(runner_id: str | None = None, gpu: int | None = None) -> dict[str, Any]:
    runner_id = runner_id or default_runner_id()
    if not safe_id(runner_id):
        raise ValueError(f"--runner-id must be a safe id ([A-Za-z0-9][A-Za-z0-9_.-]*), got {runner_id!r}")
    return {"runner_id": runner_id, "host": socket.gethostname(), "pid": os.getpid(),
            **({"gpu": gpu} if gpu is not None else {})}


def check_gpu_binding(lock: Mapping[str, Any], selected: Sequence[Mapping[str, Any]], gpu: int,
                      live: Callable[[], Mapping[str, Any]] | None = None) -> None:
    """Refuse a runner bound to GPU ``gpu`` (``matrix run --gpu``) that could not run there: not an index of this host's
    GPUs, or a selected case whose adapter's row does not declare the binding (GPU_BINDING)."""
    from . import plugins
    if type(gpu) is not int or gpu < 0:
        raise ValueError(f"--gpu must be a GPU index (0, 1, ...), got {gpu!r}")
    binding = frozenset(plugins.declaring(GPU_BINDING))
    unbound = sorted({case["benchmark"] for case in selected
                      if lock["benchmarks"][case["benchmark"]]["adapter"] not in binding})
    if unbound:
        raise ValueError(f"--gpu binds a runner to one GPU for {sorted(binding)} only; {unbound} would still run "
                         "on the lock's policy_gpu/env_gpu")
    observed = (live or compute.live_gpu)()
    if not observed.get("error") and gpu >= len(observed["gpus"]):
        raise ValueError(f"--gpu {gpu}: this host has {len(observed['gpus'])} GPU(s), indices 0-{len(observed['gpus']) - 1}")


@contextlib.contextmanager
def _bound_runner(gpu: int | None) -> Iterator[None]:
    """Export this runner's GPU (or clear a stray one) for the attempts it starts, and restore it afterwards."""
    saved = os.environ.get(compute.RUNNER_GPU_ENV)
    if gpu is None:
        os.environ.pop(compute.RUNNER_GPU_ENV, None)
    else:
        os.environ[compute.RUNNER_GPU_ENV] = str(gpu)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(compute.RUNNER_GPU_ENV, None)
        else:
            os.environ[compute.RUNNER_GPU_ENV] = saved


def read_claim(case: Mapping[str, Any]) -> dict[str, Any] | None:
    """The claim on a case, None if unclaimed; a claim still being written reads as unreadable, never as free."""
    path = Path(case["output"]) / CLAIM
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return {"unreadable": True}
    try:
        data = json.loads(text)
    except ValueError:
        return {"unreadable": True}
    return data if isinstance(data, dict) else {"unreadable": True}


def describe_claim(claim: Mapping[str, Any] | None) -> str:
    if claim is None:
        return ""
    if claim.get("unreadable"):
        return "claimed (claim unreadable or still being written)"
    text = f"{claim.get('runner_id')} on {claim.get('host')} pid {claim.get('pid')} since {claim.get('started_at')}"
    if claim.get("host") == socket.gethostname() and not _alive(claim.get("pid")):
        text += " (stale: that process is gone)"
    return text


def _own(claim: Mapping[str, Any] | None, runner: Mapping[str, Any]) -> bool:
    return bool(claim) and all(claim.get(key) == runner[key] for key in ("runner_id", "host", "pid"))


def claim_case(case: Mapping[str, Any], runner: Mapping[str, Any], lock_sha: str) -> bool:
    """Atomically claim a case on the shared filesystem (O_EXCL create; no flock). False if already claimed."""
    path = Path(case["output"]) / CLAIM
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": CLAIM_SCHEMA, **runner, "started_at": _now(), "lock_sha": lock_sha}
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return True


def release_claim(case: Mapping[str, Any], runner: Mapping[str, Any]) -> None:
    """Remove this process's own claim (never another runner's)."""
    if _own(read_claim(case), runner):
        (Path(case["output"]) / CLAIM).unlink(missing_ok=True)


def _claim_age(path: Path) -> float | None:
    """Seconds since the claim was written or last renewed; None when there is no claim file."""
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _claim_heartbeat(case: Mapping[str, Any], runner: Mapping[str, Any],
                     interval: float = CLAIM_HEARTBEAT_SECONDS) -> Iterator[None]:
    """Renew this runner's claim while it runs the case, so runners on other hosts can tell it is alive."""
    path = Path(case["output"]) / CLAIM
    done = threading.Event()

    def beat() -> None:
        while not done.wait(interval):
            claim = read_claim(case)
            if claim is not None and claim.get("unreadable"):
                continue  # a network-volume hiccup or a half-read file: try again next round, never stop renewing
            if not _own(claim, runner):
                return  # gone, or readable and someone else's
            with contextlib.suppress(OSError):
                os.utime(path)

    thread = threading.Thread(target=beat, name="oeh-eval-claim-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=5)


def release_stale_claim(case: Mapping[str, Any], runner: Mapping[str, Any]) -> str | None:
    """Set aside a stale claim; None when released or unclaimed, else why not.

    The claim moves to <case>/claims-released/ (kept). Never released: a claim still being written, one held by a
    live process on this host, and one from another host renewed within CLAIM_STALE_SECONDS (its runner's
    heartbeat), so the flag is safe while other pods run the same lock.
    """
    path = Path(case["output"]) / CLAIM
    claim = read_claim(case)
    if claim is None or _own(claim, runner):
        return None
    if claim.get("unreadable"):
        return "the claim is unreadable or still being written; check it and retry"
    if claim.get("host") == socket.gethostname() and _alive(claim.get("pid")):
        return f"claimed by a live process on this host ({describe_claim(claim)})"
    if claim.get("host") != socket.gethostname():
        age = _claim_age(path)
        if age is not None and age < CLAIM_STALE_SECONDS:
            return (f"claimed by {describe_claim(claim)}, renewed {age:.0f} s ago: a claim from another host is "
                    f"stale only after {CLAIM_STALE_SECONDS} s without its runner's heartbeat")
    released = path.parent / "claims-released"
    released.mkdir(exist_ok=True)
    target = released / f"{_now().replace(':', '')}-{claim.get('runner_id')}-{secrets.token_hex(3)}.json"
    try:
        os.rename(path, target)
    except FileNotFoundError:
        return None
    if json.loads(target.read_text(encoding="utf-8")) != claim:  # another runner re-claimed between our read and the rename
        try:
            os.link(target, path)
            target.unlink()
        except FileExistsError:
            pass
        return "the case was re-claimed while the stale claim was being released; retry"
    print(f"[matrix] released stale claim on {case['benchmark']}/{case['case_id']}: {describe_claim(claim)}",
          file=sys.stderr, flush=True)
    return None


class _Progress:
    """This runner's progress file, <root>/progress/<runner_id>.json (status never reads it for outcomes)."""

    def __init__(self, path: Path, lock: Mapping[str, Any], lock_sha: str, selected: Sequence[Mapping[str, Any]],
                 selection: Mapping[str, Any], runner: Mapping[str, Any]):
        self.path, self.selected = path, selected
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"schema": PROGRESS_SCHEMA, "matrix_id": lock["matrix_id"], "lock_sha256": lock_sha,
                     "runner": dict(runner), "selection": dict(selection), "started_utc": _now(),
                     "state": "running", "current": None, "message": None, "skipped": {}, "cases": {}}

    def update(self, state: str | None = None, current: Mapping[str, Any] | None = None,
               message: str | None = None) -> None:
        if state:
            self.data["state"] = state
        if current is not None or state in {"finished", "incomplete", "stopped", "interrupted", "failed"}:
            self.data["current"] = {"benchmark": current["benchmark"], "case_id": current["case_id"]} \
                if current else None
        if message is not None:
            self.data["message"] = message
        self.data["cases"] = {f"{case['benchmark']}/{case['case_id']}": case_statuses(case) for case in self.selected}
        self.data["updated_utc"] = _now()
        _write_json(self.path, self.data)

    def skip(self, case: Mapping[str, Any], reason: str) -> None:
        self.data["skipped"][f"{case['benchmark']}/{case['case_id']}"] = reason
        print(f"[matrix] skipping {case['benchmark']}/{case['case_id']}: {reason}", file=sys.stderr, flush=True)
        self.update()


def run_matrix(lock_path: Path, *, benchmarks: Sequence[str] = (), cases: Sequence[str] = (),
               shard: tuple[int, int] | None = None, conditions: Sequence[str] = (),
               rerun_interrupted: bool = False, allow_provisional: bool = False, runner_id: str | None = None,
               release_stale_claims: bool = False, rerun_infrastructure: bool = False,
               max_infrastructure_reruns: int | None = None,
               prior_infrastructure: Mapping[str, Mapping[str, int]] | None = None,
               should_stop: Callable[[], str | None] | None = None, gpu: int | None = None) -> int:
    """Run the selected cases in lock order, each under this runner's claim.

    0: every selected case ran; 2: some were skipped (claimed by another runner, a stale claim,
    interrupted attempts awaiting --rerun-interrupted, or attempts left to run on a host whose GPU
    record differs from the case's compute identity); 3: stopped after an attempt that a hosted model's
    provider refused (the operator's key, model or budget; no later attempt could use it); 130: stopped or
    interrupted.
    Several runners (pods) may share one compiled matrix on one filesystem: a case is run only
    by the runner that holds its claim. ``should_stop()`` (optional) is asked before each case and each
    attempt; a reason it returns stops the run like a first SIGINT (130, after the running attempt seals).
    ``max_infrastructure_reruns`` (a study card's design.max_infrastructure_reruns) caps --rerun-infrastructure: an
    attempt already set aside that many times stays sealed as infrastructure instead of running again.
    ``prior_infrastructure`` (case id -> attempt name -> tries) counts the tries a study this one continues already
    spent on an attempt (study.continues): they count against the same cap.
    ``gpu`` binds this runner to one GPU of a multi-GPU pod: its attempts run there whatever the lock's policy_gpu and
    env_gpu say (check_gpu_binding), and the runner identity in claims, progress and every attempt's execution event
    records it.
    """
    lock_path = Path(lock_path).resolve()
    lock = verify_lock(lock_path)
    lock_sha = _lock_sha(lock_path)
    selected = select_cases(lock, benchmarks, cases, shard)
    provisional = sorted({case["benchmark"] for case in selected
                          if lock["benchmarks"][case["benchmark"]]["emitter"] == "provisional"})
    if provisional and not allow_provisional:
        raise ValueError(f"{provisional} were emitted against loaders still being rewritten; pass "
                         "--allow-provisional only for a deliberate fixture or smoke run")
    for case in selected:
        _condition_ids(case, conditions)
    if gpu is not None:
        check_gpu_binding(lock, selected, gpu)
    runner = runner_identity(runner_id, gpu)
    root = Path(lock["output_root"])
    progress = _Progress(root / "progress" / f"{runner['runner_id']}.json", lock, lock_sha, selected,
                         {"benchmarks": list(benchmarks), "cases": list(cases),
                          "shard": f"{shard[0]}/{shard[1]}" if shard else None, "conditions": list(conditions)},
                         runner)
    progress.update()
    stop = _Stop(should_stop)
    with _signals(stop), _bound_runner(gpu):
        try:
            for case in selected:
                if stop.refusal or stop.requested():
                    break
                verify_lock(lock_path)  # the checkouts and adapters must still be the locked ones
                # the compute identity is the running pod's; infrastructure seals about to rerun are work too (COMP-2)
                prior = (prior_infrastructure or {}).get(case["case_id"])
                problem = host_problem(lock, case, conditions, rerun_infrastructure=rerun_infrastructure,
                                       max_infrastructure_reruns=max_infrastructure_reruns, prior_infrastructure=prior)
                if problem:
                    progress.skip(case, problem)
                    continue
                output = Path(case["output"])
                output.mkdir(parents=True, exist_ok=True)
                if release_stale_claims:
                    problem = release_stale_claim(case, runner)
                    if problem:
                        progress.skip(case, problem)
                        continue
                if not claim_case(case, runner, lock_sha):
                    progress.skip(case, "claimed by " + describe_claim(read_claim(case)) +
                                  "; if that runner is gone, rerun with --release-stale-claims")
                    continue
                try:
                    with _claim_heartbeat(case, runner):
                        _run_claimed(case, output, lock, lock_sha, runner, conditions, rerun_interrupted, stop,
                                     progress, rerun_infrastructure=rerun_infrastructure,
                                     max_infrastructure_reruns=max_infrastructure_reruns, prior_infrastructure=prior)
                finally:
                    release_claim(case, runner)
        except KeyboardInterrupt as exc:
            progress.update("interrupted", message=f"{exc or 'SIGINT'}: the running attempt was aborted and "
                            "left unsealed; rerun with --rerun-interrupted")
            return 130
        except BaseException as exc:
            progress.update("failed", message=f"{type(exc).__name__}: {exc}")
            raise
    if stop.refusal:
        message = (f"a hosted model's provider refused the operator's account, key, model or budget ({stop.refusal}): "
                   "raise the provider budget or fix the key, then resume with --rerun-infrastructure")
        print(f"[matrix] stopped: {message}", file=sys.stderr, flush=True)
        progress.update("stopped", message=message)
        return 3
    if stop.signal:
        progress.update("stopped", message=f"{stop.signal}: stopped after a sealed attempt; rerun to resume")
        return 130
    if progress.data["skipped"]:
        progress.update("incomplete", message=f"{len(progress.data['skipped'])} selected case(s) skipped")
        return 2
    progress.update("finished", message="every selected case ran")
    return 0


def host_problem(lock: Mapping[str, Any], case: Mapping[str, Any], conditions: Sequence[str] = (),
                 hostname: str | None = None, *, rerun_infrastructure: bool = False,
                 max_infrastructure_reruns: int | None = None, prior_infrastructure: Mapping[str, int] | None = None,
                 live: Callable[[], Mapping[str, Any]] | None = None) -> str | None:
    """Why this host may not run the case's remaining attempts; None when it may, or nothing is left to run.

    The running host's own record, <state>/hosts/<hostname>/nvidia-smi.txt (ops/pod/00_system.sh writes it on
    every pod), must show the GPU model and driver the case froze into its compute identity, and so must nvidia-smi
    asked now (``live``, default compute.live_gpu) wherever it can be asked: the record is written once at pod setup.
    With ``rerun_infrastructure`` a sealed attempt that run_matrix is about to set aside and rerun is remaining work
    too; before, the check found nothing pending and let a mismatched host rerun it (harness audit 2026-10-02, COMP-2).
    """
    ids = _condition_ids(case, conditions) or list(case["condition_roles"])
    output = Path(case["output"])
    rerun = {path.name for path in _infrastructure_attempts(output, max_infrastructure_reruns, prior_infrastructure)} \
        if rerun_infrastructure else set()
    if not any(_attempt_status(output, case["task"], seed, condition) in {"pending", "unsealed"} or
               _attempt_id(case["task"], seed, condition) in rerun
               for seed in case["seeds"] for condition in ids):
        return None
    expected = case.get("compute") or config_compute(json.loads(Path(case["config"]).read_text(encoding="utf-8")))
    locked = f"{expected['gpu_model']} driver {expected['driver_version']}"
    hostname = hostname or socket.gethostname()
    path = host_directory(lock["state"], hostname) / NVIDIA_SMI
    try:
        gpu, driver = parse_gpu(path.read_text(encoding="utf-8"), str(path))
    except FileNotFoundError:
        return (f"this host ({hostname}) has no GPU record {path}; run ops/pod/00_system.sh on it (the case is "
                f"locked to {locked})")
    except (OSError, UnicodeError, ValueError) as exc:
        return f"this host's GPU record is unusable: {exc} (the case is locked to {locked})"
    if not compute.same_compute(expected["gpu_model"], expected["driver_version"], gpu, driver):
        return (f"this host ({hostname}) records {gpu} driver {driver} ({path}), but the case is locked to {locked}; "
                f"run it on a matching pod, or compile a matrix for this host (matrix compile --host-state)")
    observed = (live or compute.live_gpu)()
    if observed.get("error"):  # no nvidia-smi to ask (a fixture host): the record above is all there is
        return None
    if not compute.same_compute(expected["gpu_model"], expected["driver_version"], observed.get("gpu_model"),
                                observed.get("driver_version")):
        shown = ", ".join(sorted({f"{gpu['name']} driver {gpu['driver_version']}" for gpu in observed["gpus"]}))
        return (f"nvidia-smi on this host ({hostname}) reports {shown} now, but the case is locked to {locked} (its "
                f"record {path} says {gpu} driver {driver}); run it on a matching pod")
    return None


def _run_claimed(case: Mapping[str, Any], output: Path, lock: Mapping[str, Any], lock_sha: str,
                 runner: Mapping[str, Any], conditions: Sequence[str], rerun_interrupted: bool, stop: _Stop,
                 progress: _Progress, *, rerun_infrastructure: bool = False,
                 max_infrastructure_reruns: int | None = None,
                 prior_infrastructure: Mapping[str, int] | None = None) -> None:
    """One case, under this runner's claim: no other runner can be executing it now."""
    record = _case_record(lock, case, lock_sha)
    if (output / "case.json").is_file():
        if json.loads((output / "case.json").read_text(encoding="utf-8")) != record:
            raise ValueError(f"{output} belongs to another matrix compile; use its own lock")
    else:
        _write_json(output / "case.json", record)
    unsealed = _unsealed(output)
    if unsealed and not rerun_interrupted:
        progress.skip(case, f"interrupted attempts never sealed: {[path.name for path in unsealed]}; pass "
                            f"--rerun-interrupted to move them to {output / 'interrupted'} (kept) and run them again")
        return
    for path in unsealed:
        target = output / "interrupted" / f"{path.name}.{_now().replace(':', '')}"
        target.parent.mkdir(exist_ok=True)
        shutil.move(str(path), str(target))
    # Every sealed attempt whose failure class is infrastructure reruns, whatever its arm: a rule by status, never by
    # outcome, so it stays condition-blind; the other arms' sealed attempts stay (review 2026-09-28, R3). The old
    # attempt is kept in superseded-infra/ and listed by the tables' retry ledger.
    for path in _infrastructure_attempts(output, max_infrastructure_reruns, prior_infrastructure) \
            if rerun_infrastructure else ():
        target = output / "superseded-infra" / f"{path.name}.{_now().replace(':', '')}"
        target.parent.mkdir(exist_ok=True)
        shutil.move(str(path), str(target))
    progress.update("running", current=case)
    config = load_config(Path(case["config"]))
    with applied(launch_environment(Path(case["config"]))):
        report = run_campaign(config, output, conditions=_condition_ids(case, conditions),
                              order={int(seed): ids for seed, ids in (case.get("condition_order") or {}).items()},
                              should_stop=stop.requested,
                              on_attempt=lambda _interim: progress.update(current=case), runner=runner)
    stop.refusal = report.get("provider_refusal")


def _infrastructure_attempts(output: Path, max_reruns: int | None = None,
                             prior: Mapping[str, int] | None = None) -> list[Path]:
    """Sealed attempts --rerun-infrastructure sets aside: infrastructure, and the harness's own faults (harness,
    cleanup_lost), whatever the arm; with ``max_reruns``, not those already set aside that many times, counting the
    ``prior`` tries (attempt name -> tries) the studies a continuation continues spent on the same attempt."""
    found = []
    for path in sorted((output / "attempts").glob("*/seal.json")):
        with contextlib.suppress(OSError, ValueError, KeyError):
            if seal_failure_class(json.loads(path.read_text(encoding="utf-8"))) in RERUN_CLASSES and \
                    (max_reruns is None or
                     infrastructure_reruns(path.parent) + (prior or {}).get(path.parent.name, 0) < max_reruns):
                found.append(path.parent)
    return found


def infrastructure_reruns(attempt: Path) -> int:
    """How many times --rerun-infrastructure has set this attempt aside (its copies in the case's superseded-infra/)."""
    folder = Path(attempt).parent.parent / "superseded-infra"
    return len(list(folder.glob(f"{Path(attempt).name}.*"))) if folder.is_dir() else 0


# ---------------------------------------------------------------- status

def matrix_status(lock_path: Path) -> dict[str, Any]:
    """Cases x conditions from the sealed attempts and the case claims (progress files are only listed)."""
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    if lock.get("schema") != LOCK_SCHEMA:
        raise ValueError(f"{lock_path}: expected {LOCK_SCHEMA}")
    rows = []
    for case in lock["cases"]:
        statuses = case_statuses(case)
        claim = read_claim(case)
        rows.append({"benchmark": case["benchmark"], "case_id": case["case_id"], "case_role": case["case_role"],
                     "roles": {case["condition_roles"][condition]: status
                               for condition, status in statuses.items()},
                     "claim": claim, "claimed_by": describe_claim(claim)})
    counts: dict[str, int] = {}
    for row in rows:
        for status in row["roles"].values():
            for item in status.split(";"):
                counts[item] = counts.get(item, 0) + 1
    runners = {}
    for path in sorted((Path(lock["output_root"]) / "progress").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            runners[path.stem] = {key: data.get(key) for key in ("state", "updated_utc", "message", "runner")}
        except (OSError, ValueError):
            runners[path.stem] = {"state": "unreadable"}
    return {"matrix_id": lock["matrix_id"], "lock": str(Path(lock_path).resolve()), "rows": rows,
            "counts": dict(sorted(counts.items())), "runners": runners, "compute_host": lock.get("compute_host")}


def _alive(pid: Any) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def format_status(status: Mapping[str, Any]) -> str:
    # The three original columns always (a direct-only lock shows its OEH roles as not planned); oeh_review only when
    # some case of the lock plans it, so the status of every earlier lock prints as before.
    roles = tuple(role for role in ROLES if role not in ("oeh_review", "oeh_hybrid_v4")
                  or any(role in row["roles"] for row in status["rows"]))
    header = ("benchmark", "case", "role") + roles + ("claimed by",)
    table = [header] + [(row["benchmark"], row["case_id"], row["case_role"] or "") +
                        tuple(row["roles"].get(role, "not planned") for role in roles) + (row["claimed_by"],)
                        for row in status["rows"]]
    widths = [max(len(str(line[index])) for line in table) for index in range(len(header))]
    lines = [f"matrix {status['matrix_id']}: " + ", ".join(f"{count} {name}" for name, count in
                                                          status["counts"].items())]
    host = status.get("compute_host")
    if host:
        lines.append(f"compute: {host['gpu_model']} driver {host['driver_version']} (recorded by {host['hostname']}); "
                     "runs only on pods whose state/hosts/<hostname>/nvidia-smi.txt matches")
    for name, runner in status["runners"].items():
        state = runner.get("state")
        identity = runner.get("runner") or {}
        if state == "running" and identity.get("host") == socket.gethostname() and not _alive(identity.get("pid")):
            state = "running (stale: its process is gone; the pod stopped or it was killed)"
        lines.append(f"runner {name}: {state} at {runner.get('updated_utc')}"
                     + (f" ({runner['message']})" if runner.get("message") else ""))
    lines += ["  ".join(str(value).ljust(width) for value, width in zip(line, widths)).rstrip() for line in table]
    return "\n".join(lines)
