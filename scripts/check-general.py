#!/usr/bin/env python3
"""The generality check of the general route (docs/general-trunk/README.md): eight checks, exit 1 when any fails.

    scripts/check-general.py [--json] [--only N ...]
    scripts/check-general.py --run-config <task>      # the run configuration of one task, for a diff of two

Run it at every freeze and on every merge request into the general trunk. It needs the repository's Python packages
on PYTHONPATH (python/oeh-eval, python/oeh-policy, python/oeh-sdk) and numpy, PyYAML, Pillow; no GPU, no simulator.

1. names      no task name, old recipe key, asset name, layout or seed id in the profile's code, prompts and specs
2. one config for every task the run configuration is byte for byte the same except the detailed description
3. no truth   no truth read, score diagnostics record, truth trajectory record or truth-backed locate stub configured
4. no assets  the profile imports no per-task module and opens no asset-made shape, glyph, size or calibration file
5. numbers    every number with a unit that the model is shown is a row of the provenance ledger, with an allowed source
6. fresh      nothing is configured that carries text, notes or a cache from one episode into another
7. cards      every skill a program may call has a skill card
8. boundary   the run reads observation fields and the official interface's results only: no step limit, executed
              count, task configuration, layout or seed off the environment object, and no remaining steps for the model
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "python/oeh-policy/oeh_policy"
EVAL = REPO / "python/oeh-eval"
DOCS = REPO / "docs/general-trunk"
REFERENCE = EVAL / "examples/matrix/robodojo-r2-generalization-5090.yaml"
GENERATOR = EVAL / "ops/campaigns/general-trunk/make_general_spec.py"
LADDER = EVAL / "ops/campaigns/review-ladder/make_spec.py"
LEDGER = DOCS / "provenance-ledger.md"
CARDS = DOCS / "skills"
# The one file where task names meet the general route: the official descriptions keyed by task (oeh_eval.general_shim).
SHIM = EVAL / "oeh_eval/general_shim/official_detailed_instructions.json"
SOURCES = ("robot public description", "calibration scene", "episode observation", "control design")
CARD_SECTIONS = ("Name and family", "When to use", "Arguments", "Observable return", "Self-check",
                 "Known failures and the way out", "Constants")
UNITS = {"cm": ("m", 0.01), "mm": ("m", 0.001), "m": ("m", 1.0), "rad": ("rad", 1.0), "degrees": ("deg", 1.0),
         "degree": ("deg", 1.0), "deg": ("deg", 1.0), "hz": ("Hz", 1.0), "s": ("s", 1.0), "px": ("px", 1.0),
         "rows": ("rows", 1.0), "row": ("rows", 1.0), "steps": ("rows", 1.0), "step": ("rows", 1.0),
         "kb": ("bytes", 1024.0), "characters": ("characters", 1.0), "decisions": ("decisions", 1.0),
         "takeovers": ("takeovers", 1.0), "packets": ("packets", 1.0), "programs": ("programs", 1.0)}
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*[–-]\s*(\d+(?:\.\d+)?))?\s*(" + "|".join(sorted(UNITS, key=len, reverse=True))
                    + r")\b", re.I)


def rel(path) -> str:
    """``path`` relative to the repository when it is inside it."""
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def general_files() -> list[Path]:
    """The profile's own code, prompts and spec generator: what a run of the profile is made of beyond the shared
    review mechanism."""
    files = sorted((POLICY / "general").rglob("*.py")) + sorted((POLICY / "teacher/general").glob("*"))
    files += [GENERATOR, EVAL / "oeh_eval/general_shim/__init__.py"]
    return [path for path in files if path.is_file() and "__pycache__" not in path.parts]


def system_specs():
    import yaml
    make = load(GENERATOR, "make_general_spec")
    reference = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    return make, {(arm, panel): make.build(reference, arm=arm, panel=panel) for arm in make.CONDITIONS for panel in make.PANELS}


def placed(review: dict) -> dict:
    """The spec's review block with its ``${campaign}`` path made absolute, as a compile does: a path, not the system."""
    review = json.loads(json.dumps(review))
    review["teacher"]["codex_accounts_file"] = "/campaign/" + review["teacher"]["codex_accounts_file"].split("/")[-1]
    return review


def shown_texts() -> dict[str, str]:
    """Every text the model is shown that the profile fixes ahead of an episode: the prompt, the tool, the guard's
    sentences and the takeover instruction. (A packet's numbers are the episode's own observations.)"""
    from oeh_policy import review_judgement, review_rescue_cell
    from oeh_policy.contracts import validate_review
    from oeh_policy.general import profile, prompt, takeover
    from oeh_policy.review import tool_spec
    from oeh_policy.review_guard import ReviewGuard
    make, specs = system_specs()
    review = placed(specs[("system", "generalization")]["review"])
    review["task_text"] = {"source": "observation"}
    review = validate_review(review)
    cfg = {"mode": "review", "review": review}
    tool = review_rescue_cell.decorate_tool(review_judgement.decorate_tool(tool_spec()), cfg)
    bounds = {arm: [[-1.0, 1.0]] * 3 for arm in ("left", "right")}
    guard = ReviewGuard(review["guard"], review["limits"]["student_max_steps"], bounds, baseline_text=True, base=profile.BASE)
    tool = profile.neutral(tool)  # as context.action_contract.runtime_tool does under the profile
    return {"prompt": prompt.text(), "tool": json.dumps(tool, ensure_ascii=False),
            "guard": "\n".join(guard.sentences.values()),
            "takeover": takeover.INSTRUCTIONS.format(budget=review["takeover_program"]["budget_steps"]) + takeover.FIRST}


# ---------------------------------------------------------------------------------------------------------- checks

def check_names() -> list[str]:
    import yaml
    problems = []
    tasks = sorted(json.loads(SHIM.read_text(encoding="utf-8"))["tasks"])
    ladder = load(LADDER, "ladder_make_spec")
    keys = sorted({key for review in ladder.LEVEL_REVIEW.values()
                   for key in ((review.get("takeover_program") or {}).get("recipes") or {})})
    assets = set()
    for name in ("arrange_glyphs.json", "hang_assets.json", "store_assets.json", "toast_assets.json"):
        data = json.loads((POLICY / "perception" / name).read_text(encoding="utf-8"))
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                assets.update(str(k) for k in item if re.search(r"\d", str(k)) and len(str(k)) >= 5)
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*", item) and len(item) >= 5:
                assets.add(item)
    patterns = [(f"task name {name}", re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")) for name in tasks]
    patterns += [(f"old recipe key {key!r}", re.compile(re.escape(key), re.I)) for key in keys]
    patterns += [(f"asset name {name}", re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")) for name in sorted(assets)]
    patterns += [("layout or seed id", re.compile(r"__g\d+__l\d+|\bg\d+ ?l\d+\b|\blayout[_ ]?(?:id[_ ]?)?\d+\b|\b(?:eval_)?seed[_ ]?\d+\b", re.I))]
    make, specs = system_specs()
    texts = {rel(path): path.read_text(encoding="utf-8") for path in general_files()}
    texts.update({f"shown text: {name}": text for name, text in shown_texts().items()})
    for (arm, panel), spec in specs.items():
        body = {key: value for key, value in spec.items() if key != "panel"}  # the panel file's name says which category list
        texts[f"generated spec {arm}/{panel}"] = yaml.safe_dump(body, sort_keys=False).replace(spec["campaign_id"], "")
    for where, text in texts.items():
        for label, pattern in patterns:
            found = pattern.search(text)
            if found:
                line = text.count("\n", 0, found.start()) + 1
                problems.append(f"{where}:{line}: {label}")
    if len(tasks) < 42 or len(keys) < 20:
        problems.append(f"the name lists look incomplete: {len(tasks)} task names, {len(keys)} old recipe keys")
    return problems


def run_config(task: str, specs=None, table=None) -> dict:
    """The system's run configuration for ``task`` as the spec generator and the profile define it: the validated
    review block with the task's official description, and the backend. (The compiled policy configuration adds the
    template's task-independent keys; python/oeh-eval/tests/test_general_spec.py compares those on a fixture pod.)"""
    from oeh_eval import general_shim
    from oeh_policy.contracts import validate_review
    from oeh_policy.general import profile
    specs = specs or system_specs()[1]
    review = placed(specs[("system", "generalization")]["review"])
    review["task_text"] = general_shim.resolve_task_text(review["task_text"], task)
    cfg = {"mode": "review", "review": validate_review({**review, "control_hz": 25}),
           "backend": dict(specs[("system", "generalization")]["benchmarks"]["robodojo"]["backend"])}
    return cfg


def check_one_config() -> list[str]:
    from oeh_eval import general_shim
    from oeh_policy.general import profile
    problems = []
    make, specs = system_specs()
    table = general_shim.load()
    blobs, hashes = {}, set()
    for task in sorted(table["tasks"]):
        if table["tasks"][task]["placeholders"]:
            continue  # the environment completes this text at reset; the shim refuses it (oeh_eval.general_shim)
        cfg = run_config(task, specs, table)
        agent = profile.agent_config(cfg)
        stripped = profile.canonical(profile.without_description(agent))
        blobs[task] = stripped
        hashes.add(profile.config_sha256(cfg))
        if re.search(rb"(?<![A-Za-z0-9_])" + re.escape(task.encode()) + rb"(?![A-Za-z0-9_])", stripped):
            problems.append(f"{task}: its name is in the run configuration outside the description")
        if cfg["review"]["task_text"]["detailed_instruction"] != table["tasks"][task]["detailed_instruction"]:
            problems.append(f"{task}: the description in the configuration is not the table's text")
    if len(set(blobs.values())) != 1:
        first = next(iter(blobs))
        differing = [task for task, blob in blobs.items() if blob != blobs[first]]
        problems.append(f"the run configuration differs beyond the description for {len(differing)} tasks, e.g. {differing[:3]}")
    if len(hashes) != 1:
        problems.append(f"{len(hashes)} configuration hashes over the tasks; one is required")
    systems = {make.system_sha256(spec) for (arm, _), spec in specs.items() if arm == "system"}
    if len(systems) != 1:
        problems.append("the system differs between the panels' specs")
    check_one_config.detail = {"tasks": len(blobs), "config_sha256": sorted(hashes), "system_sha256": sorted(systems)}
    return problems


def check_no_truth() -> list[str]:
    problems = []
    make, specs = system_specs()
    for (arm, panel), spec in specs.items():
        where = f"spec {arm}/{panel}"
        text = json.dumps(spec)
        for word in ("sim_truth", "rescue_auto", "truth_in_cell\": true", "score_diagnostics", "OEH_SCORE_DIAGNOSTICS",
                     "stmem-hooks", "OEH_STMEM_CALIBRATION", "dev_stub", "pose_provider", "step_limit_override",
                     "replay_prefix", "truth_carry_slip", "truth_release_check"):
            if word in text:
                problems.append(f"{where}: {word}")
        review = spec.get("review")
        if arm == "system":
            program = review["takeover_program"]
            if not (program["observed_only"] and program["advisory"] and program["triggers"] == {"truth": [], "start": False, "model": True}):
                problems.append(f"{where}: the takeover is not advisory, observed-only and trigger-free")
            if review["rescue_skills"]["truth_in_cell"] is not False or review["rescue_skills"]["locate"]["provider"] != "general":
                problems.append(f"{where}: a program could read the truth or a stub locate")
            if "recipes" in program:
                problems.append(f"{where}: recipes")
    return problems


def check_no_assets() -> list[str]:
    from oeh_policy.general import profile
    problems = []
    forbidden = set(profile.FORBIDDEN_MODULES)
    for path in general_files():
        if path.suffix != ".py":
            if path.suffix != ".md":
                problems.append(f"{rel(path)}: a data file in the profile's package")
            continue
        source = path.read_text(encoding="utf-8")
        package = ".".join(path.relative_to(POLICY.parent).with_suffix("").parts[:-1]) if POLICY in path.parents else ""
        for node in ast.walk(ast.parse(source)):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level and package:
                    parts = package.split(".")
                    base = ".".join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
                names = [base] + [f"{base}.{alias.name}" for alias in node.names]
            for name in names:
                if name in forbidden:
                    problems.append(f"{rel(path)}:{node.lineno}: imports {name}")
        for name in profile.FORBIDDEN_FILES:
            if Path(name).name in source and path.name != "profile.py":
                problems.append(f"{rel(path)}: names the file {name}")
    probe = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "loads_no_per_task_module",
                            str(REPO / "python/oeh-policy/tests/test_general_profile.py")], capture_output=True, text=True,
                           cwd=REPO / "python/oeh-policy")
    if probe.returncode != 0:
        problems.append("the fresh-interpreter probe failed: " + (probe.stdout + probe.stderr).strip().splitlines()[-1][:300])
    return problems


def ledger_rows() -> list[dict]:
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 6 or cells[0] in ("Constant", "") or set(cells[0]) <= {"-", ":"}:
            continue
        row = dict(zip(("name", "value", "unit", "where", "source", "how"), cells))
        row["names"] = re.findall(r"`([^`]+)`", row["name"]) or [row["name"]]
        rows.append(row)
    return rows


def check_numbers() -> list[str]:
    problems = []
    rows = ledger_rows()
    allowed = set()
    for row in rows:
        if row["source"] not in SOURCES:
            problems.append(f"ledger row {row['name']}: source {row['source']!r} is not one of {list(SOURCES)}")
        for value in re.findall(r"\d+(?:\.\d+)?", row["value"]):
            unit = UNITS.get(row["unit"].lower(), (row["unit"], 1.0))
            allowed.add((round(float(value) * unit[1], 9), unit[0]))
    if len(rows) < 20:
        problems.append(f"the ledger has only {len(rows)} rows")
    for row in rows:
        # A robot public description names its file and its version; "the old code had this number" is no source.
        if row["source"] == "robot public description" and not (
                re.search(r"`[^`]+\.(?:yml|yaml|py|urdf|json|md|usd)`", row["how"]) and re.search(r"@ ?`?[0-9a-f]{7,40}", row["how"])):
            problems.append(f"ledger row {row['name']}: a robot public description needs its file name and version "
                            "(`path/file.ext` @ commit) in the last column")
    for name, text in shown_texts().items():
        for found in NUMBER.finditer(text):
            unit, scale = UNITS[found.group(3).lower()]
            for value in (found.group(1), found.group(2)):
                if value is not None and (round(float(value) * scale, 9), unit) not in allowed:
                    problems.append(f"{name}: {found.group(0)!r} ({float(value) * scale:g} {unit}) is not in the ledger")
    return sorted(set(problems))


def check_fresh() -> list[str]:
    problems = []
    make, specs = system_specs()
    for (arm, panel), spec in specs.items():
        review = spec.get("review") or {}
        for key in ("notes_store", "decision_refs", "replay_prefix", "student_subgoal", "provider_reconstruction"):
            if key in review:
                problems.append(f"spec {arm}/{panel}: review.{key} carries something into the episode")
        teacher = review.get("teacher") or {}
        for key in ("context_policy", "reset_policy", "input_context"):
            if key in teacher:
                problems.append(f"spec {arm}/{panel}: review.teacher.{key}")
        for key in ("stmem", "semmem", "memory"):
            if key in spec:
                problems.append(f"spec {arm}/{panel}: {key}")
    # The profile's own modules keep no state at module level: whatever they hold lives on one episode's runtime.
    for path in sorted((POLICY / "general").glob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Dict, ast.List, ast.Set, ast.Call)):
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
                if isinstance(node.value, ast.Call) or any(not name.isupper() for name in names):
                    problems.append(f"{rel(path)}:{node.lineno}: module-level state {names}")
            if isinstance(node, (ast.Global,)):
                problems.append(f"{rel(path)}:{node.lineno}: global statement")
        if re.search(r"^\s*global\s", path.read_text(encoding="utf-8"), re.M):
            problems.append(f"{rel(path)}: a global statement")
    return problems


def check_cards() -> list[str]:
    from oeh_policy.general import profile
    problems = []
    registry = [*profile.SANDBOX_METHODS, *profile.PRIMITIVES]
    ledger = {name for row in ledger_rows() for name in row["names"]}
    for name in registry:
        card = CARDS / f"{name}.md"
        if not card.exists():
            problems.append(f"no skill card for {name} ({rel(card)})")
            continue
        text = card.read_text(encoding="utf-8")
        for section in CARD_SECTIONS:
            if f"## {section}" not in text:
                problems.append(f"{rel(card)}: no section {section!r}")
        for cited in re.findall(r"`([^`]+)`", text.split("## Constants", 1)[-1]):
            if cited not in ledger:
                problems.append(f"{rel(card)}: cites {cited}, which is not a ledger row")
    extra = sorted(path.stem for path in CARDS.glob("*.md") if path.stem not in registry)
    if extra:
        problems.append(f"skill cards without a skill: {extra}")
    return problems


# What the environment object is handed to in the eval-client adapter (oeh_policy/deploy.py), and why each is not a
# read by the system under the profile. Anything else there fails check 8. The list is closed: the one facility read
# (report_env) is kept by a ruling of the rules' owner (2026-11-16; evaluation facilities may read internal state for
# scheduling, records and reproduction, which is not the agent using it), and a new entry needs the same ruling.
ENV_HANDOVERS = {
    "NativeGateway": "the gateway: under the profile it passes on the official calls only (profile.OFFICIAL_ENV_CALLS)",
    "apply_step_limit_override": "returns before touching the environment unless a spec sets step_limit_override, which check 3 forbids",
    "sim_truth_probe": "returns None unless review.sim_truth is configured, which the profile refuses",
    "SimTruthProbe": "built inside sim_truth_probe only when review.sim_truth is configured, which the profile refuses",
    "build_sim_truth_probe": "the plugin trunk's form of SimTruthProbe: the truth.sim_probe row's constructor through the "
                             "plugin host, called inside sim_truth_probe only when review.sim_truth is configured, which "
                             "the profile refuses (ruling of the strategy line, 2026-11-18)",
    "RoboDojoClock": "the memory clock of review-stmem; not built without OEH_STMEM_CALIBRATION, which check 3 forbids",
    "report_env": "EVALUATION FACILITY: compares the environment's step_lim and num_envs with the frozen case and refuses "
                  "to start on a difference; written to the evaluator's sidecar, never sent to the policy process",
}
ENV_WORDS = ("step_lim", "take_action_cnt", "eval_cfg", "eval_seed", "env_seeds", "layout_id", "task_env",
             "remaining_steps", "max_episode_steps")


def check_boundary() -> list[str]:
    from oeh_policy.general import profile
    problems = []
    # (a) nothing the model is shown ahead of an episode speaks of a step limit or of steps remaining
    for name, text in shown_texts().items():
        for word in (*ENV_WORDS, "step limit", "steps remaining", "steps remain"):
            if word in text:
                problems.append(f"shown text {name}: {word!r}")
    # (b) the profile's own modules name no attribute of the environment object; the one step number they hold is the
    #     ceiling that is the same for every task
    for path in sorted((POLICY / "general").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for word in ENV_WORDS:
            if re.search(r"(?<![A-Za-z0-9_])" + word + r"(?![A-Za-z0-9_])", source):
                problems.append(f"{rel(path)}: names {word}")
        if "native_step_limit" in source and path.name != "profile.py":
            problems.append(f"{rel(path)}: reads the step limit")
    overrides = profile.policy_overrides()
    if overrides.get("native_step_limit") != profile.EPISODE_STEP_CEILING:
        problems.append("the policy configuration's step limit under the profile is not the one ceiling")
    # the RoboDojo part of the compile moved from matrix_emit.py to robodojo_emit.py on the plugin trunk (B8)
    emit = "".join((EVAL / "oeh_eval" / name).read_text(encoding="utf-8") for name in ("matrix_emit.py", "robodojo_emit.py")
                   if (EVAL / "oeh_eval" / name).exists())
    if "cfg.update(policy_overrides())" not in emit:
        problems.append("the compile does not write the profile's ceiling in place of the task file's step limit")
    # (c) the packet builder drops the two step fields under the profile
    runtime = (POLICY / "runtime.py").read_text(encoding="utf-8")
    if 'del packet["max_episode_steps"], packet["remaining_steps"]' not in runtime:
        problems.append("the packet keeps max_episode_steps / remaining_steps under the profile")
    # (d) the eval-client adapter asks the environment object for the official calls only
    tree = ast.parse((POLICY / "deploy.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            owner = node.value
            direct = isinstance(owner, ast.Name) and owner.id in ("task_env", "env")
            through = isinstance(owner, ast.Attribute) and owner.attr == "env" and isinstance(owner.value, ast.Name) and owner.value.id == "self"
            if (direct or through) and node.attr not in profile.OFFICIAL_ENV_CALLS:
                problems.append(f"python/oeh-policy/oeh_policy/deploy.py:{node.lineno}: reads .{node.attr} of the environment object")
        if isinstance(node, ast.Call):
            handed = any(isinstance(arg, ast.Name) and arg.id in ("task_env", "env") for arg in node.args)
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if handed and name not in ENV_HANDOVERS:
                problems.append(f"python/oeh-policy/oeh_policy/deploy.py:{node.lineno}: hands the environment object to {name}")
    if "OFFICIAL_ENV_CALLS" not in (POLICY / "deploy.py").read_text(encoding="utf-8"):
        problems.append("the gateway does not restrict what it passes on of the environment object under the profile")
    for (arm, panel), spec in system_specs()[1].items():
        if "step_limit_override" in json.dumps(spec):
            problems.append(f"spec {arm}/{panel}: step_limit_override")
    check_boundary.detail = {"facility_reads": {"report_env": ENV_HANDOVERS["report_env"]}}
    return problems


CHECKS = [("names", check_names), ("one config", check_one_config), ("no truth", check_no_truth),
          ("no assets", check_no_assets), ("numbers", check_numbers), ("fresh", check_fresh), ("cards", check_cards),
          ("boundary", check_boundary)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--only", type=int, nargs="*", choices=range(1, len(CHECKS) + 1))
    parser.add_argument("--run-config", metavar="TASK",
                        help="print the run configuration for one task (one key per line) and exit; diff two tasks' "
                             "outputs to see the one field that differs")
    args = parser.parse_args()
    for package in ("oeh-eval", "oeh-policy", "oeh-sdk", "oeh-backend-wallx"):
        sys.path.insert(0, str(REPO / "python" / package))
    if args.run_config:
        from oeh_policy.general import profile
        print(json.dumps(profile.agent_config(run_config(args.run_config)), sort_keys=True, indent=1, ensure_ascii=False))
        return 0
    report, failed = [], False
    for index, (name, check) in enumerate(CHECKS, 1):
        if args.only and index not in args.only:
            continue
        try:
            problems = check()
        except Exception as exc:  # noqa: BLE001 - a check that cannot run has failed
            problems = [f"the check could not run: {type(exc).__name__}: {exc}"]
        failed = failed or bool(problems)
        report.append({"check": index, "name": name, "ok": not problems, "problems": problems,
                       **({"detail": check.detail} if hasattr(check, "detail") else {})})
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        for item in report:
            print(f"{item['check']}. {item['name']}: {'ok' if item['ok'] else 'FAILED'}"
                  + (f"  {json.dumps(item['detail'])}" if item.get("detail") else ""))
            for problem in item["problems"][:40]:
                print(f"     {problem}")
            if len(item["problems"]) > 40:
                print(f"     ... and {len(item['problems']) - 40} more")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
