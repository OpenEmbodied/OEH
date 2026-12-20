"""One command per study: a study card (``oeh.eval.study.v1``) is checked, compiled and run through the matrix.

A study card is the experiment card every teammate fills in the same shape (the paper's Study questions Q1, Q2 and
Q2.1-Q2.5 each get one): what question it answers, the single factor its arms differ in, which panel cases, how many
episodes and why (the smallest effect worth detecting and the power for it), the model and compute identity the run
must have, the budget and where the results go. ``oeh-eval study run --config <card>`` then:

1. checks the card, the matrix spec and panel it names, the pod (GPU record, roots, code) and the plan (tasks, cases,
   arms, attempts, power, time and cost) and refuses to start on any error;
2. freezes the card into ``<output>/study.json`` (a later run with a changed card is refused);
3. compiles the matrix once into ``<output>/lock`` (``oeh-eval matrix compile``), or verifies the existing lock;
4. runs this runner's cases through ``oeh-eval matrix run`` with a live console and log file, stopping on a
   ``<output>/STOP`` file, the runner-hour budget or repeated infrastructure failures;
5. when every planned attempt is sealed, writes the results (``oeh_eval.study_report``).

Nothing here changes how an attempt is run, sealed or counted: that is the matrix and campaign code of eval/stable.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from . import study_stats
from .compute import same_compute
from .console import ApiSpend, AttemptWatcher, Console, Tee, attempt_id, duration, utc
from .contracts import safe_id
from .record import sha_file

SCHEMA = "oeh.eval.study.v1"
FROZEN_SCHEMA = "oeh.eval.study_frozen.v1"
QUESTIONS = ("Q1", "Q2", "Q2.1", "Q2.2", "Q2.3", "Q2.4", "Q2.5", "Q3", "alpha", "infra")
SPLITS = {"development": "development", "test": "sealed"}  # card split -> matrix defaults.split
GOALS = ("superiority", "equivalence")
METRICS = ("success", "score")  # native success (0/1), or the native score (1.0 for a success, else partial credit)
BASES = ("planned", "judged")
TOP = {"schema", "study", "matrix", "design", "expect", "budget", "run"}
SECTION_KEYS = {
    "study": ({"id", "question", "title", "factor", "split"}, {"owner", "notes", "continues"}),
    "matrix": ({"spec"}, {"roles", "cases", "roots", "state"}),
    "design": ({"benchmark", "tasks", "cases", "reference", "comparisons"},
               {"episodes_per_case", "metric", "basis", "alpha", "power", "max_infrastructure_reruns"}),
    "expect": (set(), {"model", "compute", "serving"}),
    "budget": ({"usd_per_gpu_hour", "minutes_per_attempt", "max_usd"},
               {"max_runner_hours", "max_consecutive_infra_failures", "evidence_gb_per_attempt",
                "api_usd_per_attempt", "max_api_usd"}),
    "run": ({"output"}, {"runners"}),
}
COMPARISON_KEYS = ({"treatment", "goal", "effect_pp"},
                   {"assumed_loss_pp", "assumed_discordance_pp", "assumed_sd_pp", "note"})
# Planning defaults, each overridable in the card; the numbers they come from are in the eval-config page.
DEFAULTS = {"episodes_per_case": 1, "metric": "success", "basis": "planned", "alpha": 0.05, "power": 0.8,
            "max_runner_hours": 24.0, "max_consecutive_infra_failures": 3, "evidence_gb_per_attempt": 0.6,
            "runners": 1, "assumed_loss_pp": 5.0, "assumed_discordance_pp": 6.0, "assumed_sd_pp": 50.0}
# Episode overhead the matrix adds per case on top of the episode itself: `matrix run` re-verifies the lock before
# every case (REVERIFY in docs/eval-stable/known-issues.md, about 80 s a case).
CASE_OVERHEAD_SECONDS = 80
STOP_FILE = "STOP"
COMPILE_GUARD = ".compile-guard"
LOCK_DIR = "lock"


class StudyError(ValueError):
    """The study card, its plan or the pod is not fit to run; nothing was started."""


# ---------------------------------------------------------------- card

def _yaml(path: Path) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise StudyError("PyYAML is required: pip install 'oeh-eval[matrix]'") from exc
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StudyError(f"{path}: not valid YAML: {exc}") from exc


def _keys(value: Any, where: str, required: set[str], optional: set[str]) -> dict:
    if not isinstance(value, Mapping):
        raise StudyError(f"{where} must be a mapping")
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
    if missing or unknown:
        raise StudyError(f"{where}: " + "; ".join(filter(None, (f"missing {missing}" if missing else "",
                                                                 f"unknown {unknown}" if unknown else ""))))
    return dict(value)


def _number(value: Any, where: str, *, low: float | None = None, high: float | None = None,
            integer: bool = False, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)) or \
            (isinstance(value, float) and not math.isfinite(value)):
        raise StudyError(f"{where} must be a{'n integer' if integer else ' number'}, got {value!r}")
    if positive and value <= 0 or low is not None and value < low or high is not None and value > high:
        bounds = "positive" if positive else f"in [{low}, {high}]"
        raise StudyError(f"{where} must be {bounds}, got {value!r}")
    return value


def _path(value: Any, where: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise StudyError(f"{where} must be a path")
    path = Path(os.path.expandvars(value)).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_card(path: Path, *, output: Path | None = None) -> dict[str, Any]:
    """Parse and validate a study card; relative paths resolve against the card's directory."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise StudyError(f"study card not found: {path}")
    data = _yaml(path)
    data = _keys(data, "study card", TOP - {"expect"}, {"expect"})
    if data["schema"] != SCHEMA:
        raise StudyError(f"expected schema {SCHEMA}, got {data['schema']!r}")
    base = path.parent
    card: dict[str, Any] = {}
    for section, (required, optional) in SECTION_KEYS.items():
        card[section] = _keys(data.get(section, {}) if section == "expect" else data[section], section,
                              required, optional)
    study = card["study"]
    if not safe_id(str(study["id"])):
        raise StudyError(f"study.id must be a safe id ([A-Za-z0-9][A-Za-z0-9_.-]*), got {study['id']!r}")
    if study["question"] not in QUESTIONS:
        raise StudyError(f"study.question must be one of {list(QUESTIONS)}, got {study['question']!r}")
    if study["split"] not in SPLITS:
        raise StudyError(f"study.split must be development or test, got {study['split']!r}")
    for key in ("title", "factor"):
        if not isinstance(study[key], str) or not study[key].strip():
            raise StudyError(f"study.{key} must be a nonempty sentence")
    if study.get("continues") is not None:
        study["continues"] = _path(study["continues"], "study.continues", base)
        if study["continues"] == path:
            raise StudyError("study.continues names this card itself")
    matrix = card["matrix"]
    matrix["spec"] = _path(matrix["spec"], "matrix.spec", base)
    roles = matrix.get("roles")
    if roles is not None and (not isinstance(roles, list) or not roles or not all(isinstance(r, str) for r in roles)):
        raise StudyError("matrix.roles must list panel case roles (e.g. [pilot, real])")
    cases = matrix.get("cases")
    if isinstance(cases, str):
        matrix["cases"] = _path(cases, "matrix.cases", base)
    elif cases is not None and (not isinstance(cases, list) or not cases or
                                not all(isinstance(item, str) and item for item in cases)):
        raise StudyError("matrix.cases must be null, a list of panel case ids or a file of case ids")
    roots = matrix.get("roots") or {}
    if not isinstance(roots, Mapping) or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in roots.items()):
        raise StudyError("matrix.roots must map spec root names to paths")
    matrix["roots"] = {key: str(_path(value, f"matrix.roots.{key}", base)) for key, value in roots.items()}
    if matrix.get("state") is not None:  # a state overlay: this checkout's oeh-identity.json (root, head, kernel)
        if not isinstance(matrix["state"], str) or not matrix["state"]:
            raise StudyError("matrix.state must be the path of a pod state directory")
        matrix["state"] = str(_path(matrix["state"], "matrix.state", base))
    design = card["design"]
    for key in ("episodes_per_case", "metric", "basis", "alpha", "power"):
        design.setdefault(key, DEFAULTS[key])
    design["tasks"] = int(_number(design["tasks"], "design.tasks", integer=True, positive=True))
    design["cases"] = int(_number(design["cases"], "design.cases", integer=True, positive=True))
    design["episodes_per_case"] = int(_number(design["episodes_per_case"], "design.episodes_per_case", integer=True,
                                              positive=True))
    if design["metric"] not in METRICS:
        raise StudyError(f"design.metric must be one of {list(METRICS)}")
    if design["basis"] not in BASES:
        raise StudyError(f"design.basis must be one of {list(BASES)}")
    _number(design["alpha"], "design.alpha", low=0.001, high=0.2)
    _number(design["power"], "design.power", low=0.5, high=0.99)
    # Declared before the study starts: an attempt still sealed as infrastructure after this many
    # --rerun-infrastructure passes leaves its pair out of every comparison for good (the report lists it) instead of
    # waiting for another rerun. Absent: no limit, the pair waits (the study stays interim) until a rerun seals it.
    if design.get("max_infrastructure_reruns") is not None:
        _number(design["max_infrastructure_reruns"], "design.max_infrastructure_reruns", integer=True, low=0)
    if not isinstance(design["reference"], str) or not safe_id(design["reference"]):
        raise StudyError("design.reference must be a condition id")
    comparisons = design["comparisons"]
    if not isinstance(comparisons, list) or not comparisons:
        raise StudyError("design.comparisons must list at least one treatment")
    normalized = []
    for index, item in enumerate(comparisons):
        where = f"design.comparisons[{index}]"
        item = _keys(item, where, *COMPARISON_KEYS)
        if not isinstance(item["treatment"], str) or not safe_id(item["treatment"]) or \
                item["treatment"] == design["reference"]:
            raise StudyError(f"{where}.treatment must be a condition id other than the reference")
        if item["goal"] not in GOALS:
            raise StudyError(f"{where}.goal must be superiority or equivalence")
        _number(item["effect_pp"], f"{where}.effect_pp", positive=True, high=100)
        # Success: superiority is planned from the loss rate (pairs only the reference solves), equivalence from the
        # discordance (pairs the arms disagree on). Score: both from the SD of the per-case score difference (points
        # on the 0-100 scale). Each comparison takes only its own planning assumption.
        if design["metric"] == "score":
            own = "assumed_sd_pp"
        else:
            own = "assumed_loss_pp" if item["goal"] == "superiority" else "assumed_discordance_pp"
        others = sorted({"assumed_loss_pp", "assumed_discordance_pp", "assumed_sd_pp"} - {own} & set(item))
        if others:
            raise StudyError(f"{where}.{others[0]} does not apply to metric {design['metric']} with goal "
                             f"{item['goal']}; use {own}")
        item.setdefault(own, DEFAULTS[own])
        _number(item[own], f"{where}.{own}", low=0 if own == "assumed_loss_pp" else 0.1,
                high=100 if own == "assumed_sd_pp" else 50)
        normalized.append(item)
    treatments = [item["treatment"] for item in normalized]
    if len(set(treatments)) != len(treatments):
        raise StudyError("design.comparisons name a treatment twice")
    design["comparisons"] = normalized
    expect = card["expect"]
    if "model" in expect:
        expect["model"] = _keys(expect["model"], "expect.model", {"id"}, {"revision"})
    if "compute" in expect:
        expect["compute"] = _keys(expect["compute"], "expect.compute", {"gpu_model", "driver_version"}, set())
    if "serving" in expect:
        expect["serving"] = _keys(expect["serving"], "expect.serving", {"mode"}, {"sessions_per_gpu", "service_pool"})
        if expect["serving"]["mode"] not in ("exclusive", "shared"):
            raise StudyError("expect.serving.mode must be exclusive or shared")
    budget = card["budget"]
    for key in ("max_runner_hours", "max_consecutive_infra_failures", "evidence_gb_per_attempt"):
        budget.setdefault(key, DEFAULTS[key])
    _number(budget["usd_per_gpu_hour"], "budget.usd_per_gpu_hour", positive=True)
    _number(budget["max_usd"], "budget.max_usd", positive=True)
    _number(budget["max_runner_hours"], "budget.max_runner_hours", positive=True)
    _number(budget["max_consecutive_infra_failures"], "budget.max_consecutive_infra_failures", integer=True,
            positive=True)
    _number(budget["evidence_gb_per_attempt"], "budget.evidence_gb_per_attempt", low=0)
    minutes = budget["minutes_per_attempt"]
    if isinstance(minutes, Mapping):
        for arm, value in minutes.items():
            _number(value, f"budget.minutes_per_attempt.{arm}", positive=True)
    else:
        _number(minutes, "budget.minutes_per_attempt", positive=True)
    api = budget.setdefault("api_usd_per_attempt", 0)
    if isinstance(api, Mapping):
        for arm, value in api.items():
            _number(value, f"budget.api_usd_per_attempt.{arm}", low=0)
    else:
        _number(api, "budget.api_usd_per_attempt", low=0)
    if budget.get("max_api_usd") is not None:
        _number(budget["max_api_usd"], "budget.max_api_usd", low=0)
    run = card["run"]
    run.setdefault("runners", DEFAULTS["runners"])
    _number(run["runners"], "run.runners", integer=True, positive=True)
    run["output"] = Path(output).expanduser().resolve() if output else _path(run["output"], "run.output", base)
    return {"path": path, "sha256": sha_file(path), "card": card}


def arms(card: Mapping[str, Any]) -> list[str]:
    design = card["design"]
    return [design["reference"]] + [item["treatment"] for item in design["comparisons"]]


def api_for(card: Mapping[str, Any], arm: str) -> float:
    value = card["budget"].get("api_usd_per_attempt", 0)
    return float(value.get(arm, 0) if isinstance(value, Mapping) else value)


def minutes_for(card: Mapping[str, Any], arm: str) -> float:
    value = card["budget"]["minutes_per_attempt"]
    if isinstance(value, Mapping):
        if arm not in value:
            raise StudyError(f"budget.minutes_per_attempt has no value for arm {arm!r}")
        return float(value[arm])
    return float(value)


# ---------------------------------------------------------------- plan

def checkout_root() -> Path | None:
    """The OEH checkout this code runs from (python/oeh-eval/oeh_eval/study.py), when it is one."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / "python/oeh-eval").is_dir() and (root / "Cargo.toml").is_file() else None


def _git(root: Path, *args: str) -> str | None:
    process = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
    return process.stdout.strip() if process.returncode == 0 else None


def checkout_identity(root: Path | None) -> dict[str, Any]:
    if root is None:
        return {"root": None, "head": None, "dirty": None}
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {"root": str(root), "head": head, "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


def _read_cases(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, Path):
        from .matrix import read_case_list
        if not value.is_file():
            raise StudyError(f"matrix.cases file not found: {value}")
        return read_case_list(value)
    return list(value)


def sealed_for_good(attempt: Path) -> bool:
    """A sealed attempt that is not waiting for a rerun (its failure class is not infrastructure or the harness's)."""
    from .console import read_seal
    from .record import RERUN_CLASSES
    from .report import seal_failure_class
    seal = read_seal(attempt) if (attempt / "seal.json").is_file() else None
    return seal is not None and seal_failure_class(seal) not in RERUN_CLASSES


def continuation(card: Mapping[str, Any], earlier_path: Path, panel_sha256: str | None) -> dict[str, Any]:
    """The earlier studies a card continues (study.continues): the same design, arms and panel, run before on another
    serving layout or driver. The card it names may continue another study in turn: ``chain`` lists them all, the
    first study first (the formal round's RoboTwin ran exclusive, then shared, then split serving, 2026-10-08). Every
    attempt they sealed counts, each arm from the first study that sealed it; the continuation runs the cases with an
    arm none of them sealed (or the cases its matrix.cases lists, e.g. to replicate sealed ones) and the report pools
    them all. ``earlier_id`` and ``earlier_output`` name the study this card names."""
    errors: list[str] = []
    warnings: list[str] = []
    found = {"card": str(earlier_path), "resolved": False, "chain": [], "earlier_cases": [], "incomplete": [],
             "errors": errors, "warnings": warnings}
    cards: list[tuple[Path, dict[str, Any]]] = []
    path: Path | None = Path(earlier_path).resolve()
    while path is not None:
        if any(path == seen for seen, _ in cards):
            errors.append(f"study.continues: the chain of continued studies loops back to {path}")
            return found
        try:
            earlier = load_card(path)["card"]
        except StudyError as exc:
            errors.append(f"study.continues: {exc}")
            return found
        cards.append((path, earlier))
        path = earlier["study"].get("continues")
    cards.reverse()  # the first study first
    found.update(earlier_id=cards[-1][1]["study"]["id"], earlier_output=str(cards[-1][1]["run"]["output"]))
    ids = [earlier["study"]["id"] for _, earlier in cards] + [card["study"]["id"]]
    if len(set(ids)) != len(ids):
        errors.append(f"study.continues: every study of the chain needs its own study.id ({' <- '.join(ids)}); the "
                      "report names each attempt's study by it")
    outputs = [Path(earlier["run"]["output"]).resolve() for _, earlier in cards] + \
        [Path(card["run"]["output"]).resolve()]
    if len(set(outputs)) != len(outputs):
        errors.append("study.continues: run.output must be a directory of its own")
    locks = []
    for path, earlier in cards:
        name = earlier["study"]["id"]
        link: dict[str, Any] = {"id": name, "card": str(path), "output": str(earlier["run"]["output"]),
                                "resolved": False, "cases": []}
        found["chain"].append(link)
        try:  # until its lock is read: the card's own selection (None: every panel case of its roles)
            link["cases"] = _read_cases(earlier["matrix"].get("cases"))
        except (OSError, StudyError) as exc:
            errors.append(f"study.continues: {exc}")
        if earlier["design"] != card["design"]:
            changed = sorted(key for key in set(earlier["design"]) | set(card["design"])
                             if earlier["design"].get(key) != card["design"].get(key))
            errors.append(f"study.continues: the design differs from {name}'s ({', '.join(changed)}); a continuation "
                          "completes the same study")
        if arms(earlier) != arms(card):
            errors.append(f"study.continues: arms {arms(card)} differ from {name}'s {arms(earlier)}")
        if card["study"]["split"] != earlier["study"]["split"]:
            errors.append(f"study.continues: split {card['study']['split']} differs from {name}'s")
        output = Path(earlier["run"]["output"])
        frozen_path, lock_file = output / "study.json", output / LOCK_DIR / "matrix.lock.json"
        if not frozen_path.is_file() or not lock_file.is_file():
            warnings.append(f"study.continues: {name} has no study.json and lock under {output} on this host; the "
                            "cases to run are known only where its output is")
            continue
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        locks.append(lock)
        link.update(resolved=True, lock=str(lock_file), lock_sha256=sha_file(lock_file),
                    root=str(lock["output_root"]), head=(frozen.get("checkout") or {}).get("head"),
                    cases=[case["case_id"] for case in lock["cases"]])
        if panel_sha256 is not None and (frozen.get("panel") or {}).get("sha256") != panel_sha256:
            errors.append(f"study.continues: {name} ran panel {(frozen.get('panel') or {}).get('path')}, not this "
                          "card's panel (by content)")
    found["earlier_cases"] = found["chain"][0]["cases"]  # the pooled study's cases: the first study's
    if len(locks) != len(cards):
        return found
    found["resolved"] = True
    sealed = {(item["case_id"], item["condition"], item["seed"])
              for lock in locks for item in planned_attempts(lock, lock["cases"])
              if sealed_for_good(Path(item["path"]))}
    found["incomplete"] = [case["case_id"] for case in locks[0]["cases"]
                           if not all((item["case_id"], item["condition"], item["seed"]) in sealed
                                      for item in planned_attempts(locks[0], [case]))]
    return found


def chain_text(continued: Mapping[str, Any]) -> str:
    """The studies a continuation continues, the one its card names first: "B (out), which continues A (out)"."""
    return ", which continues ".join(f"{link['id']} ({link['output']})" for link in reversed(continued["chain"]))


def prior_infrastructure(continued: Mapping[str, Any] | None, lock: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """The tries the studies a continuation continues lost to infrastructure on each of this lock's attempts (the
    same case, condition and seed): an attempt they sealed in a rerun class, and every copy --rerun-infrastructure
    set aside there. Case id -> attempt name -> tries. They count against design.max_infrastructure_reruns like the
    continuation's own reruns: the user's rule (2026-10-07) is a first pass and at most that many reruns per attempt,
    and a chain of studies is one study."""
    from .matrix import infrastructure_reruns
    if not continued or not continued.get("resolved"):
        return {}
    lost: Counter = Counter()
    for link in continued["chain"]:
        earlier = json.loads(Path(link["lock"]).read_text(encoding="utf-8"))
        for item in planned_attempts(earlier, earlier["cases"]):
            attempt = Path(item["path"])
            sealed_in_rerun_class = (attempt / "seal.json").is_file() and not sealed_for_good(attempt)
            lost[(item["case_id"], item["condition"], item["seed"])] += \
                infrastructure_reruns(attempt) + sealed_in_rerun_class
    found: dict[str, dict[str, int]] = {}
    for item in planned_attempts(lock, lock["cases"]):
        tries = lost.get((item["case_id"], item["condition"], item["seed"]))
        if tries:
            found.setdefault(item["case_id"], {})[Path(item["path"]).name] = tries
    return found


def plan(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None,
         state: str | Path | None = None) -> dict[str, Any]:
    """Everything the run will do, computed without running anything; ``errors`` block a run."""
    from .matrix import load_spec
    from .matrix_emit import CompileError
    from .panel import SCHEMA as PANEL_SCHEMA
    card = loaded["card"]
    design, study = card["design"], card["study"]
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    effective_roots = {**card["matrix"]["roots"], **dict(roots or {})}
    result: dict[str, Any] = {"card_path": str(loaded["path"]), "card_sha256": loaded["sha256"], "card": card,
                              "output": Path(card["run"]["output"]), "roots": effective_roots, "errors": errors,
                              "warnings": warnings, "notes": notes}
    spec_path = card["matrix"]["spec"]
    if not spec_path.is_file():
        errors.append(f"matrix spec not found: {spec_path}")
        return result
    try:
        spec = load_spec(spec_path, effective_roots)
    except CompileError as exc:
        errors.append(f"matrix spec {spec_path}: {exc}")
        return result
    result["spec_path"], result["spec_sha256"], result["spec"] = spec_path, sha_file(spec_path), spec
    result["roots"] = dict(spec["roots"])
    # The pod state the lock is compiled from: its oeh-identity.json names the OEH checkout and kernel every attempt
    # runs. A line with its own checkout on a shared volume (never the shared /workspace/oeh) keeps its own overlay.
    result["state"] = str(Path(state or card["matrix"].get("state") or spec["state"]).expanduser())
    benchmark = str(design["benchmark"]).lower().replace("-", "_")
    result["benchmark"] = benchmark
    block = spec["benchmarks"].get(benchmark)
    if block is None:
        errors.append(f"design.benchmark {benchmark!r} is not a benchmark of the spec ({sorted(spec['benchmarks'])})")
        return result
    if not block.get("enabled", True):
        errors.append(f"benchmark {benchmark} is disabled in the spec")
    # Arms: the card must name every condition the spec declares, so nothing runs that the study does not analyse.
    conditions = {item["id"]: item["role"] for item in spec["conditions"]}
    result["condition_roles"] = conditions
    wanted = arms(card)
    missing = [arm for arm in wanted if arm not in conditions]
    extra = [arm for arm in conditions if arm not in wanted]
    if missing:
        errors.append(f"the card names conditions the spec does not declare: {missing} (spec: {sorted(conditions)})")
    if extra:
        errors.append(f"the spec declares conditions the card does not analyse: {extra}; list each as the reference "
                      "or a comparison, or use a spec without them")
    result["arms"] = wanted
    # Split: the card decides; a spec with the other default is overridden in a derived copy (recorded).
    result["matrix_split"] = SPLITS[study["split"]]
    result["split_override"] = spec["defaults"]["split"] != result["matrix_split"]
    if result["split_override"]:
        notes.append(f"study.split {study['split']} runs the matrix as {result['matrix_split']} (the spec says "
                     f"{spec['defaults']['split']}); a derived copy of the spec with only that value changed is "
                     "compiled and recorded in study.json")
    # The card's primary basis is frozen into the lock (spec analysis.primary_basis), so the tables' headline and the
    # study's comparison are on the same basis.
    spec_basis = (spec.get("analysis") or {}).get("primary_basis", "planned")
    result["basis_override"] = spec_basis != design["basis"]
    if result["basis_override"]:
        notes.append(f"design.basis {design['basis']} is frozen into the lock as analysis.primary_basis (the spec says "
                     f"{spec_basis}) through the derived copy of the spec")
    # Model identity the card expects.
    checkpoint = block.get("checkpoint") or {}
    expected_model = card["expect"].get("model")
    result["model"] = {"id": checkpoint.get("model_id") or checkpoint.get("name"),
                       "revision": checkpoint.get("revision"), "label": checkpoint.get("label")}
    if expected_model:
        if expected_model["id"] not in (checkpoint.get("model_id"), checkpoint.get("name")):
            errors.append(f"expect.model.id {expected_model['id']!r} is not the spec's checkpoint "
                          f"{checkpoint.get('model_id') or checkpoint.get('name')!r}")
        if expected_model.get("revision") and expected_model["revision"] != checkpoint.get("revision"):
            errors.append(f"expect.model.revision {expected_model['revision']} is not the spec's "
                          f"{checkpoint.get('revision')}")
    # How the arms reach OpenWAM: one serving layout for every arm (the spec's defaults.compute), so the layout is
    # never a second factor of a comparison; the card may pin it.
    from . import serving as serving_layout
    layout = serving_layout.block(spec["defaults"]["compute"])
    result["serving"] = layout
    expected_serving = card["expect"].get("serving")
    if expected_serving:
        for key, value in expected_serving.items():
            if layout.get(key) != value:
                errors.append(f"expect.serving.{key} is {value!r}, the spec's defaults.compute.serving has "
                              f"{layout.get(key)!r}")
    # Panel and case selection.
    panel_path = Path(spec["panel"]).expanduser().resolve()
    result["panel_path"] = panel_path
    if not panel_path.is_file():
        errors.append(f"the panel file {panel_path} does not exist: freeze it on a pod first (the matrix spec's "
                      "header gives the commands), commit it, then check again")
        notes.append(f"the power and budget lines use design.cases ({design['cases']}); the panel is not checked yet")
        _size(result, card, design["cases"] * design["episodes_per_case"], [])
        return result
    try:
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        errors.append(f"{panel_path}: not JSON ({exc})")
        return result
    result["panel_sha256"] = sha_file(panel_path)
    entry = (panel.get("benchmarks") or {}).get(benchmark) if panel.get("schema") == PANEL_SCHEMA else None
    if not isinstance(entry, Mapping):
        errors.append(f"{panel_path}: not a {PANEL_SCHEMA} panel covering {benchmark}")
        return result
    if entry.get("status") != "frozen":
        errors.append(f"{panel_path}: {benchmark} is not frozen (status {entry.get('status')!r})")
    roles = card["matrix"].get("roles") or list(spec["roles"])
    result["roles"] = roles
    try:
        listed = _read_cases(card["matrix"].get("cases"))
    except (OSError, StudyError) as exc:
        errors.append(str(exc))
        listed = None
    continued = None
    if study.get("continues") is not None:
        continued = continuation(card, study["continues"], result.get("panel_sha256"))
        result["continues"] = continued
        errors.extend(continued.pop("errors"))
        warnings.extend(continued.pop("warnings"))
        if listed is None and continued["resolved"]:
            listed = continued["incomplete"]  # the pooled study's cases with an arm no earlier study sealed
        elif listed is None:
            listed = continued["earlier_cases"]  # offline: the first card's selection, for the plan's estimate
    result["case_ids"] = listed
    selected = [case for case in entry.get("cases") or [] if case.get("role") in roles and
                (listed is None or case.get("case_id") in set(listed))]
    if listed is not None:
        unknown = sorted(set(listed) - {case.get("case_id") for case in selected})
        if unknown:
            errors.append(f"matrix.cases names cases the panel does not hold with a role in {roles}: {unknown}")
    tasks = Counter(str(case.get("domain") or case.get("task") or case.get("case_id")) for case in selected)
    result["cases"] = [case["case_id"] for case in selected]
    result["tasks"] = dict(sorted(tasks.items()))
    if continued is not None:
        single = len(continued["chain"]) == 1
        if not continued["resolved"]:
            what = ("its lock is not on this host" if single else "not every study's lock is on this host") + \
                ", so the cases to run are not known yet (study check --pod on a pod of the line tells)"
        elif card["matrix"].get("cases") is not None:
            what = f"{len(result['cases'])} listed case(s) run here"
        else:
            whose = "its" if single else "the pooled study's"
            what = (f"{len(result['cases'])} of {whose} "
                    f"{len(continued['earlier_cases'])} cases have an arm still to seal and run here on this card's "
                    "spec; the report pools " +
                    ("both studies, each arm counted from the earlier study where it sealed there" if single else
                     f"all {len(continued['chain']) + 1} studies, each arm counted from the first study that "
                     "sealed it"))
        if continued["chain"]:
            notes.append(f"continues {chain_text(continued)}: {what}")
    elif len(selected) != design["cases"]:
        errors.append(f"design.cases is {design['cases']} but the selection holds {len(selected)} panel cases "
                      f"(roles {roles}{', listed ids' if listed is not None else ''})")
    if continued is None and len(tasks) != design["tasks"]:
        errors.append(f"design.tasks is {design['tasks']} but the selected cases cover {len(tasks)} tasks: "
                      f"{sorted(tasks)}")
    if benchmark == "robodojo" and design["episodes_per_case"] != 1:
        errors.append("RoboDojo runs one episode per case (one layout, one eval seed); more episodes of a task "
                      "come from more layouts, i.e. more panel cases, not repeats of a case")
    if continued is None and tasks and max(tasks.values()) != min(tasks.values()):
        warnings.append(f"tasks have unequal case counts {dict(tasks)}: rates pooled over cases weight tasks "
                        "unequally; the report also gives per-task results")
    # A continuation's power is the pooled study's (design.cases pairs); its budget is the cases it runs.
    _size(result, card, (design["cases"] if continued is not None else len(selected)) * design["episodes_per_case"],
          result["cases"], run_pairs=len(selected) * design["episodes_per_case"])
    return result


def _size(result: dict[str, Any], card: Mapping[str, Any], pairs: int, cases: Sequence[str],
          run_pairs: int | None = None) -> None:
    """Sample size and budget of the plan: every comparison's power at the planned pairs, time and cost (of
    ``run_pairs`` when this card runs fewer than it analyses: a continuation)."""
    design = card["design"]
    result["pairs"] = pairs
    result["attempts"] = pairs * len(result["arms"])
    result["power"] = [power_line(item, pairs, design) for item in design["comparisons"]]
    for line in result["power"]:
        if line["power"] + 1e-9 < design["power"]:
            result["warnings"].append(f"{line['treatment']}: {pairs} pairs give power {line['power']:.3f} for "
                                      f"{line['goal']} at {line['effect_pp']} pp (target {design['power']}); "
                                      f"{line['pairs_needed']} pairs reach it")
    run_pairs = pairs if run_pairs is None else run_pairs
    result["estimate"] = estimate(card, {**result, "pairs": run_pairs, "attempts": run_pairs * len(result["arms"]),
                                         "cases": cases or [None] * (run_pairs // max(1, design["episodes_per_case"]))})
    if result["estimate"]["usd"] > card["budget"]["max_usd"]:
        result["errors"].append(f"the planned run costs about ${result['estimate']['usd']:.0f} "
                                f"({result['estimate']['gpu_hours']:.1f} GPU-hours), above budget.max_usd "
                                f"{card['budget']['max_usd']}; raise the budget or plan fewer attempts")
    cap = card["budget"].get("max_api_usd")
    if cap is not None and result["estimate"]["api_usd"] > cap:
        result["errors"].append(f"the planned hosted-model spend is about ${result['estimate']['api_usd']:.0f}, above "
                                f"budget.max_api_usd {cap}; raise the cap or plan fewer attempts")


def power_line(item: Mapping[str, Any], pairs: int, design: Mapping[str, Any]) -> dict[str, Any]:
    """The power, pairs needed and detectable effect for one comparison (the sample-size reasoning, printed)."""
    alpha, target = design["alpha"], design["power"]
    effect = item["effect_pp"] / 100
    if design.get("metric") == "score":
        sd = item["assumed_sd_pp"] / 100
        base = {"treatment": item["treatment"], "goal": item["goal"], "effect_pp": item["effect_pp"],
                "assumed_sd_pp": item["assumed_sd_pp"], "pairs": pairs, "metric": "score"}
        if item["goal"] == "superiority":
            detectable = study_stats.detectable_mean(pairs, sd, alpha=alpha, power=target)
            return {**base, "power": study_stats.mean_power(pairs, effect, sd, alpha=alpha),
                    "pairs_needed": study_stats.pairs_needed_mean(effect, sd, alpha=alpha, power=target),
                    "detectable_pp": None if detectable is None else round(100 * detectable, 1),
                    "test": f"paired sign-flip permutation test at alpha {alpha} (power: normal approximation)"}
        needed = next((n for n in range(2, 5001)
                       if study_stats.equivalence_power_mean(n, sd, effect, alpha=alpha) >= target), None)
        return {**base, "power": study_stats.equivalence_power_mean(pairs, sd, effect, alpha=alpha),
                "pairs_needed": needed, "test": f"two one-sided tests at alpha {alpha} (margin ±{item['effect_pp']})"}
    if item["goal"] == "superiority":
        loss = item["assumed_loss_pp"] / 100
        power = study_stats.mcnemar_power(pairs, loss + effect, loss, alpha)
        needed = study_stats.pairs_needed(effect, loss, alpha=alpha, power=target)
        detectable = study_stats.detectable_effect(pairs, loss, alpha=alpha, power=target)
        return {"treatment": item["treatment"], "goal": "superiority", "effect_pp": item["effect_pp"],
                "assumed_loss_pp": item["assumed_loss_pp"], "pairs": pairs, "power": power,
                "pairs_needed": needed, "detectable_pp": None if detectable is None else round(100 * detectable, 1),
                "test": f"exact two-sided McNemar at alpha {alpha}"}
    discordance = item["assumed_discordance_pp"] / 100
    power = study_stats.equivalence_power(pairs, discordance, effect, alpha=alpha)
    needed = next((n for n in range(2, 5001) if study_stats.equivalence_power(n, discordance, effect, alpha=alpha)
                   >= target), None)
    return {"treatment": item["treatment"], "goal": "equivalence", "effect_pp": item["effect_pp"],
            "assumed_discordance_pp": item["assumed_discordance_pp"], "pairs": pairs, "power": power,
            "pairs_needed": needed, "test": f"two one-sided tests at alpha {alpha} (margin ±{item['effect_pp']} pp)"}


def estimate(card: Mapping[str, Any], planned: Mapping[str, Any]) -> dict[str, Any]:
    """GPU-hours, wall hours and dollars the plan should take (planning values from the card's budget)."""
    pairs = planned["pairs"]
    minutes = sum(minutes_for(card, arm) for arm in planned["arms"]) * pairs
    overhead = CASE_OVERHEAD_SECONDS * len(planned.get("cases") or []) / 60
    gpu_hours = (minutes + overhead) / 60
    runners = card["run"]["runners"]
    budget = card["budget"]
    api_usd = pairs * sum(api_for(card, arm) for arm in planned["arms"])
    return {"attempts": planned["attempts"], "gpu_hours": gpu_hours, "wall_hours": gpu_hours / runners,
            "usd": gpu_hours * budget["usd_per_gpu_hour"], "api_usd": api_usd, "runners": runners,
            "evidence_gb": planned["attempts"] * budget["evidence_gb_per_attempt"],
            "basis": f"{', '.join(f'{arm} {minutes_for(card, arm):g} min' for arm in planned['arms'])} per attempt, "
                     f"plus {CASE_OVERHEAD_SECONDS} s lock re-verification per case, at "
                     f"${budget['usd_per_gpu_hour']}/GPU-hour"}


AUTO = "auto"


def environment(planned: Mapping[str, Any], *, hostname: str | None = None,
                code_root: Path | str | None = AUTO, runner_host: bool = True) -> tuple[list[str], list[str]]:
    """Pod-side checks: state and GPU record, the roots and benchmark directories, the code, disk space.

    ``runner_host`` False: an inference pod of remote serving (``study serve`` with ``service_pool``), whose GPU is
    not the one the card's expect.compute names (that is the runners'); the service checks its own GPU against the
    spec's policy_gpu_model and every attempt checks the service before it leases.

    ``code_root`` is the checkout whose oeh-* code this process runs (default: found from this file; None skips the
    comparison, for fixtures whose spec root is a stand-in tree)."""
    from .matrix_emit import NVIDIA_SMI, host_directory, parse_gpu
    errors: list[str] = []
    warnings: list[str] = []
    spec = planned.get("spec")
    if spec is None:
        return errors, warnings
    card = planned["card"]
    continued = planned.get("continues")
    for link in (continued or {}).get("chain") or ():
        if not link["resolved"]:
            errors.append(f"study.continues: {link['id']}'s study.json and lock are not under {link['output']} on "
                          "this host; a continuation runs where the study it continues ran")
    state = Path(planned.get("state") or spec["state"]).expanduser()
    hostname = hostname or socket.gethostname()
    if not state.is_dir():
        errors.append(f"pod state directory {state} not found: bootstrap the pod first (ops/pod)")
    else:
        record = host_directory(str(state), hostname) / NVIDIA_SMI
        if not record.is_file():
            errors.append(f"this host ({hostname}) has no GPU record {record}: run ops/pod/00_system.sh on it")
        else:
            try:
                gpu, driver = parse_gpu(record.read_text(encoding="utf-8"), str(record))
            except ValueError as exc:
                errors.append(f"GPU record unusable: {exc}")
            else:
                planned["host_compute"] = {"gpu_model": gpu, "driver_version": driver, "hostname": hostname}
                expected = card["expect"].get("compute") if runner_host else None
                if expected and not same_compute(expected["gpu_model"], expected["driver_version"], gpu, driver):
                    errors.append(f"this host records {gpu} driver {driver}, the card expects "
                                  f"{expected['gpu_model']} driver {expected['driver_version']}: run on a matching pod "
                                  "(cases are bound to one GPU model and driver)")
    for name, value in (planned.get("roots") or {}).items():
        if not Path(value).is_dir():
            errors.append(f"spec root {name} = {value} does not exist on this host")
    block = spec["benchmarks"].get(planned.get("benchmark")) or {}
    for key in ("root", "xpolicylab_root"):
        if block.get(key) and not Path(block[key]).is_dir():
            errors.append(f"benchmarks.{planned['benchmark']}.{key} {block[key]} does not exist")
    checkpoint = (block.get("checkpoint") or {}).get("dir")
    if checkpoint and not Path(checkpoint).is_dir():
        errors.append(f"checkpoint directory {checkpoint} does not exist")
    # The simulator and policy processes run the oeh-* code under the spec's `oeh` root (its launch environment);
    # the campaign loop runs this checkout. They must be the same tree, or the lock hashes one and the run uses two.
    here = checkout_root() if code_root == AUTO else (Path(code_root).resolve() if code_root else None)
    oeh_root = (planned.get("roots") or {}).get("oeh")
    if here is not None and oeh_root and Path(oeh_root).resolve() != here:
        errors.append(f"the spec's oeh root {oeh_root} is not the checkout running this command ({here}); set "
                      f"matrix.roots.oeh or pass --root oeh={here}")
    if here is not None and checkout_identity(here).get("dirty"):
        warnings.append(f"{here} has uncommitted changes to tracked files: the study records only the commit, so this "
                        "run is not reproducible from it (commit or discard them first)")
    for module in ("numpy", "PIL", "yaml"):
        try:
            __import__(module)
        except ImportError:
            errors.append(f"python module {module} is missing in this environment")
    output = Path(planned["output"])
    probe = output if output.exists() else next((p for p in output.parents if p.exists()), None)
    if probe is not None:
        free = shutil.disk_usage(probe).free / 1e9
        need = planned.get("estimate", {}).get("evidence_gb", 0)
        if free < need:
            warnings.append(f"{free:.0f} GB free under {probe}, the plan's evidence needs about {need:.0f} GB")
    return errors, warnings


# ---------------------------------------------------------------- freeze and compile

def _identity(planned: Mapping[str, Any]) -> dict[str, Any]:
    """What must not change once a study started (budget, runner count, owner and notes may)."""
    card = json.loads(json.dumps(planned["card"], default=str))
    for section, key in (("study", "owner"), ("study", "notes"), ("run", "runners")):
        card[section].pop(key, None)
    card.pop("budget", None)
    return {"card": card, "spec_sha256": planned.get("spec_sha256"), "panel_sha256": planned.get("panel_sha256"),
            "roots": planned.get("roots"), "state": planned.get("state"), "arms": planned.get("arms"),
            "cases": planned.get("cases")}


def freeze(planned: Mapping[str, Any]) -> dict[str, Any]:
    """Write <output>/study.json on the first run; afterwards refuse a study whose identity changed."""
    output = Path(planned["output"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "study.json"
    identity = _identity(planned)
    if path.is_file():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen.get("identity") != identity:
            changed = sorted(key for key in identity if frozen.get("identity", {}).get(key) != identity[key])
            raise StudyError(f"{path}: the study changed after its first run ({', '.join(changed)}); results of one "
                             "study come from one card: restore it, or use a new study.id and output directory")
        _same_code(frozen, path)
        return frozen
    derived = None
    spec_path = Path(planned["spec_path"])
    if planned["split_override"] or planned.get("basis_override"):
        raw = _yaml(spec_path)
        changed = {}
        if planned["split_override"]:
            raw["defaults"]["split"] = changed["defaults.split"] = planned["matrix_split"]
        if planned.get("basis_override"):
            raw["analysis"] = {"primary_basis": planned["card"]["design"]["basis"]}
            changed["analysis.primary_basis"] = planned["card"]["design"]["basis"]
        derived_path = output / "spec.derived.json"
        derived_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        derived = {"path": str(derived_path), "sha256": sha_file(derived_path), "changed": changed}
    frozen = {"schema": FROZEN_SCHEMA, "study_id": planned["card"]["study"]["id"], "created_utc": utc(),
              "card_file": {"path": planned["card_path"], "sha256": planned["card_sha256"]},
              "spec": {"path": str(spec_path), "sha256": planned["spec_sha256"]}, "derived_spec": derived,
              "panel": {"path": str(planned["panel_path"]), "sha256": planned["panel_sha256"]},
              "checkout": checkout_identity(checkout_root()), "identity": identity,
              "power": planned.get("power"), "estimate": planned.get("estimate")}
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps(frozen, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return frozen


def _same_code(frozen: Mapping[str, Any], path: Path) -> None:
    """One study runs one code version, on every pod: a campaign refuses changed execution code for a case it already
    holds ("campaign config changed"), a fix can change how an ending counts (eval/stable 5c148b7: a simulator crash
    became infrastructure), and the report and trajectory index name the study's first commit."""
    before, now = frozen.get("checkout") or {}, checkout_identity(checkout_root())
    if before.get("head") and now.get("head") and before["head"] != now["head"]:
        raise StudyError(f"{path}: this study started at commit {before['head'][:12]}; this checkout is at "
                         f"{now['head'][:12]}. One study runs one code version. To resume: git -C {now['root']} "
                         f"checkout {before['head']} and rerun this command. To use the new code: a new study.id and "
                         "run.output (a separate study, not pooled with this one)")


def compiled_spec(frozen: Mapping[str, Any]) -> Path:
    return Path((frozen.get("derived_spec") or frozen["spec"])["path"])


def lock_path(planned: Mapping[str, Any]) -> Path:
    return Path(planned["output"]) / LOCK_DIR / "matrix.lock.json"


def compile_once(planned: Mapping[str, Any], frozen: Mapping[str, Any], console: Console, *,
                 wait_seconds: float = 1800) -> dict[str, Any]:
    """Compile the study's matrix into <output>/lock unless it exists; other runners wait for the first."""
    from .matrix import compile_matrix
    from .matrix_emit import CompileError
    output = Path(planned["output"])
    path = lock_path(planned)
    guard = output / COMPILE_GUARD
    deadline = time.monotonic() + wait_seconds
    while not path.is_file():
        try:
            descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if time.monotonic() > deadline:
                raise StudyError(f"another runner has been compiling for {wait_seconds / 60:.0f} min ({guard}); if it "
                                 "died, remove the guard file and the partial lock directory, then rerun")
            time.sleep(5)
            continue
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "utc": utc()}) + "\n")
        try:
            target = output / LOCK_DIR
            if target.exists() and any(target.iterdir()):
                raise StudyError(f"{target} holds a partial compile without matrix.lock.json; move it aside and rerun")
            console.info(f"compiling {compiled_spec(frozen).name} into {target} "
                         f"({len(planned['cases'])} cases x {len(planned['arms'])} conditions)")
            started = time.monotonic()
            try:
                lock = compile_matrix(compiled_spec(frozen), target, roots=planned["roots"],
                                      state=Path(planned["state"]) if planned.get("state") else None,
                                      roles=planned["roles"], benchmarks=[planned["benchmark"]],
                                      case_ids=planned["case_ids"])
            except CompileError as exc:
                failed = output / "failed-compiles" / datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y%m%dT%H%M%SZ")
                if target.exists():
                    failed.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(target), str(failed))
                raise StudyError(f"matrix compile failed (partial output kept in {failed}):\n{exc}") from exc
            for warning in lock["warnings"]:
                console.warning(f"compile: {warning}")
            console.success(f"compiled {len(lock['cases'])} cases in {duration(time.monotonic() - started)}; lock "
                            f"{path} (body {lock['body_sha256'][:12]})", event="compiled", lock=str(path))
        finally:
            guard.unlink(missing_ok=True)
    return json.loads(path.read_text(encoding="utf-8"))


def lock_problems(planned: Mapping[str, Any], frozen: Mapping[str, Any], lock: Mapping[str, Any]) -> list[str]:
    """The compiled lock must be this study's: its spec, panel, cases, conditions and episodes per case."""
    problems = []
    spec = compiled_spec(frozen)
    if Path(lock["spec"]["path"]).resolve() != spec.resolve():
        problems.append(f"the lock was compiled from {lock['spec']['path']}, not {spec}")
    if lock["panel"]["sha256"] != planned.get("panel_sha256"):
        problems.append("the lock's panel differs from the card's panel")
    if sorted(case["case_id"] for case in lock["cases"]) != sorted(planned.get("cases") or []):
        problems.append("the lock's cases differ from the card's selection")
    if sorted(item["id"] for item in lock["conditions"]) != sorted(planned.get("arms") or []):
        problems.append("the lock's conditions differ from the card's arms")
    episodes = planned["card"]["design"]["episodes_per_case"]
    uneven = sorted(case["case_id"] for case in lock["cases"] if len(case["seeds"]) != episodes)
    if uneven:
        problems.append(f"cases whose seeds are not {episodes} per condition: {uneven[:5]}")
    frozen_basis = (lock.get("analysis") or {}).get("primary_basis")
    if frozen_basis is not None and frozen_basis != planned["card"]["design"]["basis"]:
        problems.append(f"the lock froze primary basis {frozen_basis}, the card declares "
                        f"{planned['card']['design']['basis']}")
    expected = planned["card"]["expect"].get("compute")
    host = lock.get("compute_host") or {}
    if expected and not same_compute(expected["gpu_model"], expected["driver_version"], host.get("gpu_model"),
                                     host.get("driver_version")):
        problems.append(f"the lock is bound to {host.get('gpu_model')} driver {host.get('driver_version')}, the card "
                        f"expects {expected['gpu_model']} driver {expected['driver_version']}")
    return problems


# ---------------------------------------------------------------- run

def planned_attempts(lock: Mapping[str, Any], cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per planned attempt of the given lock cases, in lock order, with its directory and step limit."""
    rows = []
    for case in cases:
        try:
            config = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        for condition in case["condition_roles"]:
            limit = (((config.get("conditions") or {}).get(condition) or {}).get("budgets") or {}).get(
                "native_step_limit")
            for seed in case["seeds"]:
                rows.append({"case_id": case["case_id"], "benchmark": case["benchmark"], "domain": case.get("domain"),
                             "condition": condition, "role": case["condition_roles"][condition], "seed": seed,
                             "path": str(Path(case["output"]) / "attempts" / attempt_id(case["task"], seed,
                                                                                         condition)),
                             "step_limit": limit})
    return rows


def _claimed_by(runner_id: str):
    def mine(case_output: Path) -> bool:
        try:
            return json.loads((case_output / ".claim").read_text(encoding="utf-8")).get("runner_id") == runner_id
        except (OSError, ValueError):
            return False
    return mine


def resume_command(planned: Mapping[str, Any], runner_id: str, shard: tuple[int, int] | None,
                   extra: str = "", role: str | None = None) -> str:
    parts = ["oeh-eval study run --config", str(planned["card_path"]), "--runner-id", runner_id]
    if role:
        parts += ["--role", role]
    if shard:
        parts += ["--shard", f"{shard[0]}/{shard[1]}"]
    return " ".join(parts) + (f" {extra}" if extra else "")


def run(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None, state: str | Path | None = None,
        runner_id: str | None = None,
        shard: tuple[int, int] | None = None, rerun_interrupted: bool = False, release_stale_claims: bool = False,
        heartbeat_seconds: float = 300.0, poll_seconds: float = 2.0, hostname: str | None = None,
        code_root: Path | str | None = AUTO, role: str | None = None, rerun_infrastructure: bool = False,
        only_arms: Sequence[str] = (), gpu: int | None = None) -> int:
    """The one command: check, freeze, compile once, run this runner's cases, report when everything is sealed.

    ``role`` runs only the lock's cases of that panel role (e.g. ``pilot`` first; the full run then reuses their
    seals). 0: this runner's cases are all sealed; 1: refused before anything ran (card, plan, pod or lock); 2: cases were
    skipped (claims, interrupted attempts, another GPU); 3: stopped by the budget (STOP file, runner hours,
    repeated infrastructure failures) or by a provider refusing the key, model or budget; 130: stopped by a signal.
    Rerunning the same command resumes. ``only_arms`` runs only those arms' attempts (e.g. a continuation that
    replicates sealed direct attempts on a new serving layout); the study then stays incomplete.
    """
    from .matrix import default_runner_id, infrastructure_reruns, run_matrix, select_cases
    runner_id = runner_id or default_runner_id()
    planned = plan(loaded, roots=roots, state=state)
    output = Path(planned["output"])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = output / "logs" / f"{runner_id}-{stamp}.log"
    console = Console(log_path, output / "logs" / f"{runner_id}-{stamp}.events.jsonl")
    card = planned["card"]
    try:
        describe(planned, console)
        env_errors, env_warnings = environment(planned, hostname=hostname, code_root=code_root)
        for text in planned["warnings"] + env_warnings:
            console.warning(text)
        errors = planned["errors"] + env_errors
        if errors:
            for text in errors:
                console.error(text, event="refused")
            console.error(f"refused: {len(errors)} problem(s); nothing was started (log {log_path})")
            return 1
        frozen = freeze(planned)
        lock = compile_once(planned, frozen, console)
        problems = lock_problems(planned, frozen, lock)
        if problems:
            for text in problems:
                console.error(f"lock: {text}", event="refused")
            return 1
        path = lock_path(planned)
        chosen = () if role is None else [case["case_id"] for case in lock["cases"] if case["case_role"] == role]
        if role is not None and not chosen:
            raise StudyError(f"the lock holds no case with role {role!r} "
                             f"(roles: {sorted({case['case_role'] for case in lock['cases']})})")
        selected = select_cases(lock, [planned["benchmark"]], chosen, shard)
        unknown = sorted(set(only_arms) - set(planned["arms"]))
        if unknown:
            raise StudyError(f"--arm {unknown} is not an arm of this study ({planned['arms']})")
        attempts = [item for item in planned_attempts(lock, selected)
                    if not only_arms or item["condition"] in only_arms]
        everything = planned_attempts(lock, lock["cases"])
        sealed_split = planned["matrix_split"] == "sealed"
        watcher = AttemptWatcher(console, attempts, sealed_split=sealed_split, mine=_claimed_by(runner_id),
                                 interval=poll_seconds, heartbeat=heartbeat_seconds,
                                 estimate_seconds=60 * sum(minutes_for(card, arm) for arm in planned["arms"])
                                 / len(planned["arms"]))
        already = watcher.sealed()
        console.info(f"runner {runner_id}{f' shard {shard[0]}/{shard[1]}' if shard else ''}: {len(selected)} cases, "
                     f"{len(attempts)} attempts, {already} already sealed, {len(attempts) - already} to run",
                     event="runner_started", runner_id=runner_id, attempts=len(attempts), sealed=already)
        console.info(f"stop after the current attempt: touch {output / STOP_FILE} (all runners) or Ctrl-C once; "
                     "Ctrl-C twice aborts the attempt (it stays unsealed)")
        started = time.monotonic()
        budget = card["budget"]
        reasons: list[str] = []
        spend = ApiSpend()
        api_cap = budget.get("max_api_usd")

        def should_stop() -> str | None:
            reason = None
            if (output / STOP_FILE).exists():
                reason = f"STOP file {output / STOP_FILE}"
            elif (time.monotonic() - started) / 3600 >= budget["max_runner_hours"]:
                reason = f"budget: this runner reached max_runner_hours {budget['max_runner_hours']}"
            elif api_cap is not None and spend.total(everything) >= api_cap:
                reason = (f"budget: the study's sealed attempts recorded ${spend.total(everything):.2f} of hosted-model "
                          f"spend, at or above max_api_usd {api_cap}")
            else:
                watcher._scan()
                # Not transient, and the arms without a hosted model keep completing in between (resetting the
                # consecutive count): stop at once instead of sealing the rest of the panel as infrastructure.
                if watcher.provider_refused:
                    reason = (f"the model provider refused the operator's key, model or budget "
                              f"({watcher.provider_refused}): raise the provider budget or fix the key, then resume "
                              "with --rerun-infrastructure")
                elif watcher.consecutive_infra >= budget["max_consecutive_infra_failures"]:
                    reason = (f"{watcher.consecutive_infra} consecutive infrastructure failures (preflight_failed or "
                              "aborted): check the pod before resuming")
            if reason and not reasons:
                reasons.append(reason)
            return reason

        reruns_allowed = card["design"].get("max_infrastructure_reruns")
        prior = prior_infrastructure(planned.get("continues"), lock) if reruns_allowed is not None else {}
        watcher.start()
        tee_out, tee_err = Tee(console, sys.stdout), Tee(console, sys.stderr)
        try:
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                code = run_matrix(path, benchmarks=[planned["benchmark"]], cases=chosen, shard=shard,
                                  conditions=list(only_arms), runner_id=runner_id,
                                  rerun_interrupted=rerun_interrupted, release_stale_claims=release_stale_claims,
                                  should_stop=should_stop, **({"gpu": gpu} if gpu is not None else {}),
                                  **({"rerun_infrastructure": True}
                                                              if rerun_infrastructure else {}),
                                  **({"max_infrastructure_reruns": reruns_allowed} if reruns_allowed is not None
                                     else {}), **({"prior_infrastructure": prior} if prior else {}))
        except ValueError as exc:
            if "campaign config changed" not in str(exc):
                raise
            head = (frozen.get("checkout") or {}).get("head") or "unknown"
            raise StudyError(f"the matrix refused a case this study already started: {exc}. Its code (uncommitted "
                             "changes count) or a file the campaign freezes differs from the first run; "
                             "--rerun-infrastructure cannot rerun into it either. Restore them (the study started at "
                             f"commit {head}) and rerun, or run the new code as a new study (new study.id and "
                             "run.output)") from exc
        finally:
            watcher.finish()
        elapsed = time.monotonic() - started
        statuses = Counter(watcher.session_statuses)
        if spend.total(everything):
            console.info(f"hosted-model spend recorded by the study's sealed attempts: ${spend.total(everything):.2f}"
                         + (f" (cap ${api_cap})" if api_cap is not None else ""))
        console.info(f"session: {len(watcher.session_statuses)} attempts sealed in {duration(elapsed)} "
                     f"({', '.join(f'{count} {status}' for status, count in sorted(statuses.items())) or 'none'}); "
                     f"about ${elapsed / 3600 * budget['usd_per_gpu_hour']:.2f} of GPU time on this pod",
                     event="runner_finished", code=code, statuses=dict(statuses), seconds=elapsed)
        remaining = [item for item in everything if not (Path(item["path"]) / "seal.json").is_file()]
        from .console import infrastructure, read_seal
        waiting = [item for item in everything if (Path(item["path"]) / "seal.json").is_file()
                   and infrastructure(read_seal(Path(item["path"])) or {})]
        exhausted = [item for item in waiting if reruns_allowed is not None and
                     infrastructure_reruns(Path(item["path"])) + prior.get(item["case_id"], {}).get(
                         Path(item["path"]).name, 0) >= reruns_allowed]
        if exhausted:
            console.warning(f"{len(exhausted)} attempt(s) are still infrastructure after "
                            f"design.max_infrastructure_reruns = {reruns_allowed} rerun(s); their cases stay out of "
                            "every comparison and the report lists them: "
                            + ", ".join(Path(item["path"]).name for item in exhausted))
        waiting = [item for item in waiting if item not in exhausted]
        if waiting:
            console.warning(f"{len(waiting)} attempt(s) ended in an infrastructure failure and leave their cases out "
                            "of every comparison until rerun (any arm, whatever the outcome): "
                            + resume_command(planned, runner_id, shard, "--rerun-infrastructure", role=role))
        if code == 3:  # the matrix's own stop (eval/stable f5dec26): a provider refused the key, model or budget
            message = _progress(lock, runner_id).get("message") or (reasons[0] if reasons else "provider refusal")
            console.warning(f"stopped: {message}; after that: "
                            + resume_command(planned, runner_id, shard, "--rerun-infrastructure", role=role))
            return 3
        if code == 130 and reasons:
            console.warning(f"stopped: {reasons[0]}; resume with: {resume_command(planned, runner_id, shard, role=role)}")
            return 3
        if code == 130:
            console.warning("stopped by a signal; resume with: " + resume_command(planned, runner_id, shard, role=role) +
                            " (add --rerun-interrupted if an attempt was aborted and left unsealed)")
            return 130
        if code == 2:
            progress = _progress(lock, runner_id)
            for case, reason in (progress.get("skipped") or {}).items():
                console.warning(f"skipped {case}: {reason}")
            console.warning("some cases were skipped (reasons above); fix and rerun: "
                            + resume_command(planned, runner_id, shard, role=role))
        if remaining:
            console.info(f"{len(everything) - len(remaining)}/{len(everything)} attempts of the study are sealed; "
                         f"{len(remaining)} remain (other runners or skipped cases). Status: oeh-eval study status "
                         f"--config {planned['card_path']}")
            return 2 if code == 2 else 0
        from .study_report import write_report
        written = write_report(planned, frozen, console=console)
        console.success(f"every planned attempt is sealed; results: {written['summary_md']}", event="report",
                        **{key: str(value) for key, value in written.items()})
        return 0 if code == 0 else 2
    except StudyError as exc:
        console.error(str(exc), event="refused")
        return 1
    finally:
        console.info(f"log: {log_path}")
        console.close()


def _progress(lock: Mapping[str, Any], runner_id: str) -> dict[str, Any]:
    try:
        return json.loads((Path(lock["output_root"]) / "progress" / f"{runner_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def describe(planned: Mapping[str, Any], console: Console) -> None:
    """The plan in a few lines: what runs, how much, why, for how long and for how much."""
    card = planned["card"]
    study, design = card["study"], card["design"]
    console.info(f"study {study['id']} ({study['question']}): {study['title']}")
    console.info(f"factor: {study['factor']}; split {study['split']}"
                 + (f" (matrix runs {planned.get('matrix_split')})" if planned.get("matrix_split") else ""))
    console.info(f"card {planned['card_path']} (sha256 {planned['card_sha256'][:12]})")
    if planned.get("spec_path"):
        console.info(f"spec {planned['spec_path']} (sha256 {planned['spec_sha256'][:12]}); panel "
                     f"{planned.get('panel_path')}")
    if planned.get("state"):
        console.info(f"code: oeh root {(planned.get('roots') or {}).get('oeh')}, pod state {planned['state']}")
    if planned.get("cases") is not None:
        console.info(f"tasks {len(planned['tasks'])} × cases {len(planned['cases'])} ({planned['tasks']}); "
                     f"{design['episodes_per_case']} episode(s) per case per arm; arms {planned['arms']} "
                     f"(reference {design['reference']}); {planned['attempts']} attempts")
    model = planned.get("model")
    if model:
        console.info(f"model {model.get('id')} @ {str(model.get('revision'))[:12]}")
    for line in planned.get("power") or []:
        if line.get("metric") == "score":
            aim = (f"+{line['effect_pp']} score points" if line["goal"] == "superiority"
                   else f"within ±{line['effect_pp']} score points")
            console.info(f"power: {line['treatment']} vs {design['reference']}, mean native score, {aim}: "
                         f"{line['pairs']} pairs → {line['power']:.2f} (assumed SD of the per-case difference "
                         f"{line['assumed_sd_pp']} points; {line['test']}); {line['pairs_needed']} pairs for the target"
                         + (f"; detectable at {design['power']}: +{line['detectable_pp']} points"
                            if line.get("detectable_pp") is not None else ""))
            continue
        if line["goal"] == "superiority":
            console.info(f"power: {line['treatment']} vs {design['reference']}: {line['pairs']} pairs → "
                         f"{line['power']:.2f} to detect +{line['effect_pp']} pp (assumed loss "
                         f"{line['assumed_loss_pp']} pp; {line['test']}); detectable at {design['power']}: "
                         f"+{line['detectable_pp']} pp; {line['pairs_needed']} pairs for +{line['effect_pp']} pp")
        else:
            console.info(f"power: {line['treatment']} ≈ {design['reference']} within ±{line['effect_pp']} pp: "
                         f"{line['pairs']} pairs → {line['power']:.2f} (assumed discordance "
                         f"{line['assumed_discordance_pp']} pp; {line['test']})")
    est = planned.get("estimate")
    if est:
        console.info(f"budget: about {est['gpu_hours']:.1f} GPU-hours, ${est['usd']:.0f}, {est['wall_hours']:.1f} h "
                     f"wall on {est['runners']} runner(s), {est['evidence_gb']:.0f} GB evidence ({est['basis']}); "
                     f"cap ${card['budget']['max_usd']}, {card['budget']['max_runner_hours']} h per runner")
        if est.get("api_usd") or card["budget"].get("max_api_usd") is not None:
            console.info(f"hosted-model spend: about ${est.get('api_usd', 0):.0f} planned"
                         + (f"; the run stops at ${card['budget']['max_api_usd']} recorded (usage rows' cost_usd)"
                            if card["budget"].get("max_api_usd") is not None else ""))
    if design.get("max_infrastructure_reruns") is not None:
        console.info(f"infrastructure reruns: at most {design['max_infrastructure_reruns']} --rerun-infrastructure "
                     "pass(es) per attempt; a case still infrastructure after that is left out for every arm")
    console.info(f"output {planned['output']}")
    for note in planned.get("notes") or []:
        console.info(note)


def check(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None, state: str | Path | None = None,
          pod: bool = False,
          console: Console | None = None) -> int:
    """``study check``: the plan and (with ``pod``) the pod; 0 when a run would start, 1 otherwise."""
    console = console or Console()
    planned = plan(loaded, roots=roots, state=state)
    describe(planned, console)
    errors, warnings = list(planned["errors"]), list(planned["warnings"])
    if pod:
        env_errors, env_warnings = environment(planned)
        errors += env_errors
        warnings += env_warnings
    for text in warnings:
        console.warning(text)
    for text in errors:
        console.error(text)
    if errors:
        console.error(f"{len(errors)} problem(s): a run would be refused")
        return 1
    console.success("the card is valid" + (" and this pod can run it" if pod else
                                            " (pod checks not run: pass --pod on the pod)"))
    return 0


def status(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None,
           state: str | Path | None = None) -> dict[str, Any]:
    """Counts per arm and status (outcomes only for a development split), runners, and what remains."""
    planned = plan(loaded, roots=roots, state=state)
    path = lock_path(planned)
    if not path.is_file():
        return {"study_id": planned["card"]["study"]["id"], "compiled": False, "output": str(planned["output"])}
    lock = json.loads(path.read_text(encoding="utf-8"))
    sealed_split = planned.get("matrix_split") == "sealed"
    counts: dict[str, Counter] = {}
    seconds: dict[str, list[float]] = {}
    from .console import attempt_seconds, read_seal
    for item in planned_attempts(lock, lock["cases"]):
        attempt = Path(item["path"])
        state = "pending"
        if (attempt / "seal.json").is_file():
            seal = read_seal(attempt) or {}
            state = str(seal.get("status"))
            if not sealed_split and state == "completed":
                state = "success" if (seal.get("native_outcome") or {}).get("success") else "failure"
            spent = attempt_seconds(attempt, seal)
            if spent is not None:
                seconds.setdefault(item["condition"], []).append(spent)
        elif attempt.is_dir():
            state = "running_or_unsealed"
        counts.setdefault(item["condition"], Counter())[state] += 1
    runners = {}
    for progress in sorted((Path(lock["output_root"]) / "progress").glob("*.json")):
        try:
            data = json.loads(progress.read_text(encoding="utf-8"))
            runners[progress.stem] = {key: data.get(key) for key in ("state", "updated_utc", "message", "current")}
        except (OSError, ValueError):
            runners[progress.stem] = {"state": "unreadable"}
    return {"study_id": planned["card"]["study"]["id"], "compiled": True, "lock": str(path),
            "sealed_split": sealed_split, "arms": {arm: dict(counts.get(arm, {})) for arm in planned["arms"]},
            "mean_minutes": {arm: round(sum(v) / len(v) / 60, 1) for arm, v in seconds.items() if v},
            "runners": runners, "stop_file": (Path(planned["output"]) / STOP_FILE).exists()}


def format_status(found: Mapping[str, Any]) -> str:
    if not found.get("compiled"):
        return f"study {found['study_id']}: not compiled yet (output {found['output']})"
    lines = [f"study {found['study_id']}: lock {found['lock']}"
             + (" (sealed split: outcomes withheld until every attempt is sealed)" if found["sealed_split"] else "")]
    for arm, counts in found["arms"].items():
        total = sum(counts.values())
        text = ", ".join(f"{count} {name}" for name, count in sorted(counts.items()))
        minutes = found["mean_minutes"].get(arm)
        lines.append(f"  {arm}: {total} planned: {text}" + (f"; {minutes} min per sealed attempt" if minutes else ""))
    for name, runner in found["runners"].items():
        current = runner.get("current") or {}
        lines.append(f"  runner {name}: {runner.get('state')} at {runner.get('updated_utc')}"
                     + (f" on {current.get('case_id')}" if current.get("case_id") else "")
                     + (f" ({runner['message']})" if runner.get("message") else ""))
    if found.get("stop_file"):
        lines.append("  STOP file present: runners stop after their current attempt")
    return "\n".join(lines)


# ---------------------------------------------------------------- shared serving and continuation parity

def serve(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None, state: str | Path | None = None,
          gpu: int | None = None, warmup_obs: Path | None = None, instance: int = 0, print_only: bool = False,
          console: Console | None = None) -> int:
    """``study serve``: this GPU's shared OpenWAM service for a study whose spec declares shared serving. It checks
    and freezes the study and compiles its lock once, as `study run` does (the service is built from a compiled case
    config), then replaces this process with `oeh-eval serve-openwam` (or prints that command). Start it before the
    runners; they find it through the manifest it writes once ready."""
    from .serving import service_command
    console = console or Console()
    planned = plan(loaded, roots=roots, state=state)
    if (planned.get("serving") or {}).get("mode") != "shared":
        console.error("the study's spec does not declare shared serving (defaults.compute.serving.mode: shared)")
        return 1
    remote = bool(planned["serving"].get("service_pool"))
    env_errors, env_warnings = environment(planned, runner_host=not remote)
    for text in planned["warnings"] + env_warnings:
        console.warning(text)
    errors = planned["errors"] + env_errors
    if errors:
        for text in errors:
            console.error(text)
        return 1
    frozen = freeze(planned)
    lock = compile_once(planned, frozen, console)
    problems = lock_problems(planned, frozen, lock)
    if problems:
        for text in problems:
            console.error(f"lock: {text}")
        return 1
    command = service_command(Path(lock["cases"][0]["config"]), gpu=gpu, warmup_obs=warmup_obs,
                              instance=instance)
    if print_only:
        print(json.dumps(command, indent=2, sort_keys=True))
        return 0
    console.info(f"serving GPU {gpu if gpu is not None else 'of the condition'} for {planned['card']['study']['id']}; "
                 f"manifest {command['manifest']}")
    print(f"[oeh-eval study serve] {' '.join(command['argv'])}", flush=True)
    os.chdir(command["cwd"])
    os.execve(command["argv"][0], command["argv"], {**os.environ, **command["env"]})
    return 1  # not reached


def parity(loaded: Mapping[str, Any], *, roots: Mapping[str, str] | None = None,
           state: str | Path | None = None) -> dict[str, Any]:
    """``study parity``: every attempt this continuation sealed that a study it continues sealed too (same case,
    condition and seed; each earlier study of the chain in turn), compared on the initial observation's bytes and each
    proposed action's sha256. Outcomes are not read, so a test study stays closed. A pair where either attempt never
    ran its episode (sealed as infrastructure or the harness's fault) is listed as not compared and left out of the
    counts. Written to <output>/results/parity.json."""
    from .report import _row
    from .tables import replicate_parity
    planned = plan(loaded, roots=roots, state=state)
    continued = planned.get("continues")
    if continued is None or not continued["resolved"]:
        raise StudyError("study parity needs a card with study.continues, run where every study's output is")
    lock = json.loads(lock_path(planned).read_text(encoding="utf-8"))
    earlier: dict[tuple[str, str, Any], list[tuple[str, Path]]] = {}
    for link in continued["chain"]:
        earlier_lock = json.loads(Path(link["lock"]).read_text(encoding="utf-8"))
        for item in planned_attempts(earlier_lock, earlier_lock["cases"]):
            earlier.setdefault((item["case_id"], item["condition"], item["seed"]), []).append(
                (link["id"], Path(item["path"])))
    rows = []
    for item in planned_attempts(lock, lock["cases"]):
        here = Path(item["path"])
        if not (here / "seal.json").is_file():
            continue
        for study_id, there in earlier.get((item["case_id"], item["condition"], item["seed"]), ()):
            if not (there / "seal.json").is_file():
                continue
            new, old = _row(here, validate=False), _row(there, validate=False)
            rows.append({"case_id": item["case_id"], "condition": item["condition"], "seed": item["seed"],
                         "attempt": here.name, "against": study_id,
                         "status": [old["sealed_status"], new["sealed_status"]],
                         "serving": [(row["condition_spec"].get("compute") or {}).get("serving", {}).get(
                             "mode", "exclusive") for row in (old, new)],
                         "compute": [_execution(there).get("compute"), _execution(here).get("compute")],
                         **replicate_parity(old, new)})
    compared = [row for row in rows if row["compared"]]
    result = {"study_id": planned["card"]["study"]["id"], "continues": [link["id"] for link in continued["chain"]],
              "compared": len(compared), "not_compared": len(rows) - len(compared),
              "initial_identical": sum(bool(row["initial_observation_identical"]) for row in compared),
              "actions_identical": sum(bool(row["actions_identical"]) for row in compared), "attempts": rows}
    out = Path(planned["output"]) / "results" / "parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    result["path"] = str(out)
    return result


def _execution(attempt: Path) -> dict[str, Any]:
    """The attempt's execution event payload (runner, host, live compute), or {}."""
    from .report import _events
    try:
        return next((event["payload"] for event in _events(attempt) if event["kind"] == "execution"), {})
    except (OSError, ValueError):
        return {}


def format_parity(found: Mapping[str, Any]) -> str:
    both = "both" if len(found["continues"]) == 1 else "this study and an earlier one"
    lines = [f"{found['study_id']} vs {' and '.join(found['continues'])}: {found['compared']} attempt(s) ran in "
             f"{both}; initial image identical {found['initial_identical']}/{found['compared']}, every proposed action "
             f"identical {found['actions_identical']}/{found['compared']}"
             + (f"; {found['not_compared']} not compared (an episode never ran)" if found.get("not_compared") else ""),
             ""]
    for row in found["attempts"]:
        def label(compute: Any) -> str:
            return compute.get("driver_version") or "?" if isinstance(compute, Mapping) else "?"
        head = (f"{row['case_id']} {row['condition']} seed {row['seed']}: "
                + (f"{row['against']} " if len(found["continues"]) > 1 else "")
                + f"{row['serving'][0]} driver {label(row['compute'][0])} -> {row['serving'][1]} driver "
                f"{label(row['compute'][1])}; ")
        if not row["compared"]:
            lines.append(head + f"not compared: {row.get('not_compared') or 'no record to compare'}")
            continue
        lines.append(head + f"initial {'same' if row['initial_observation_identical'] else 'DIFFERENT'}; actions "
                     f"{row['actions'][0]}/{row['actions'][1]} "
                     + ("identical" if row["actions_identical"] else f"DIFFER from step {row['first_divergence']}"))
    return "\n".join(lines)
