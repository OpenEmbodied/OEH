#!/usr/bin/env python3
"""G1 (OFF byte identity), one tree's half. Run under that tree's PYTHONPATH with the tree as cwd:

    PYTHONPATH=<tree>/python/oeh-*:... python g1_tree.py <label> <outdir> <fixture-tests-dir> [--tree <tree>]

(scripts/plugin-gates/g1.py builds the PYTHONPATH, materialises git refs and calls this for both sides.)

For every review-ladder level make_spec offers:
  make_spec    the spec bytes this tree's make_spec.py writes from robodojo-r2-generalization-5090.yaml (sha256 + file).
For the levels the 8 achieved tasks use and every WallX level (LEVELS_COMPILE):
  compile      the level's review / backend / step-limit / decision blocks grafted onto the panel60 review spec that
               tests/test_wallx_backend_spec.py compiles, compiled by this tree's oeh_eval.matrix.compile_matrix against the
               panel60 fixture pod (tests/test_default_spec.build_panel60_pod, taken from <fixture-tests-dir> so both trees
               use the same fixture code). Per case: the frozen policy config, validate_config(frozen) and its digest
               (configuration_sha256 as cli.check / runtime compute it), and the case config's launch environment.
Writes <outdir>/<label>/summary.json and the raw files. g1_diff.py compares two summaries; g1_cross.py revalidates one
tree's frozen files on the other tree.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import yaml

LABEL, OUT, FIXTURE = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
# The tree under test: --tree <dir>, else the current directory.
TREE = Path(sys.argv[sys.argv.index("--tree") + 1] if "--tree" in sys.argv else ".").resolve()
REF = TREE / "python/oeh-eval/examples/matrix/robodojo-r2-generalization-5090.yaml"
MAKE_SPEC = TREE / "python/oeh-eval/ops/campaigns/review-ladder/make_spec.py"
URL = "ws://127.0.0.1:21300"
# The 8 achieved tasks' levels (experiments/review-ladder/submissions/*.md; store_laptop PR #94, arrange PR #98) and
# their L9 aliases (make_spec.py); every WallX level is added below.
ACHIEVED = {"push_T": ["L3G", "L9PT"], "pour_liquid_into_cup": ["L3W", "L0W", "L9PL"],
            "put_bottles_into_dustbin": ["L3LR", "L9PB"], "cover_blocks": ["L3LM", "L9CB"],
            "fold_clothes": ["L3N1", "L9FC"], "play_tic_tac_toe": ["L3LRT1", "L3LR"],
            "store_laptop": ["L3WXSL9U"], "arrange_largest_number": ["L3WXA8U"]}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_make_spec():
    spec = importlib.util.spec_from_file_location(f"make_spec_{LABEL}", MAKE_SPEC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_make_spec(module, level, out):
    sys.argv = ["make_spec.py", "--reference", str(REF), "--level", level, "--out", str(out)]
    with contextlib.redirect_stdout(io.StringIO()):  # make_spec prints the path it wrote
        module.main()
    return out.read_bytes()


def graft(base: dict, level_spec: dict, ckpt: Path) -> dict:
    data = json.loads(json.dumps(base))
    robo, level_robo = data["benchmarks"]["robodojo"], level_spec["benchmarks"]["robodojo"]
    review = level_spec.get("review")
    backend = level_robo.get("backend")
    mode = "review" if review else "fast"
    model = "wallx" if backend else "openwam"
    data["conditions"] = [{"id": f"{model}_oeh_{mode}", "role": f"oeh_{mode}", "display_name": f"{model} {mode} (G1)"}]
    data["comparisons"] = []
    if review:
        data["review"] = review
    else:
        data.pop("review", None)
    data["defaults"]["decision_seconds"] = level_spec["defaults"]["decision_seconds"]
    if "first_decision_seconds" in level_robo:
        robo["first_decision_seconds"] = level_robo["first_decision_seconds"]
    if "step_limit_override" in level_robo:
        robo["step_limit_override"] = level_robo["step_limit_override"]
    if backend:
        robo["backend"] = {**backend, "ckpt_dir": str(ckpt)}
        serving = level_spec["defaults"]["compute"].get("serving") or {"mode": "external", "url": backend["url"]}
        data["defaults"]["compute"] = {"concurrency": 3, "policy_gpu": 0, "env_gpu": 0, "serving": serving}
    return data


def main():
    sys.path.insert(0, str(FIXTURE))
    from test_default_spec import STEP_LIM, build_panel60_pod
    from test_matrix import PINS, write
    from oeh_eval.matrix import compile_matrix
    from oeh_policy.contracts import digest, validate_config

    out = OUT / LABEL
    if out.exists():
        shutil.rmtree(out)
    (out / "make_spec").mkdir(parents=True)
    module = load_make_spec()
    levels = sorted({*module.LEVEL_REVIEW, *(k + "U" for k in module.BACKEND)})
    summary = {"tree": str(TREE), "label": LABEL, "pod": str(out / "pod"), "make_spec": {}, "compile": {}, "pod_heads": {}}
    specs = {}
    for level in levels:
        path = out / "make_spec" / f"{level}.yaml"
        try:
            data = run_make_spec(module, level, path)
            summary["make_spec"][level] = sha(data)
            specs[level] = yaml.safe_load(data)
        except BaseException as exc:  # noqa: BLE001 - recorded
            summary["make_spec"][level] = f"error: {type(exc).__name__}: {exc}"
    compile_levels = sorted({lvl for lvls in ACHIEVED.values() for lvl in lvls} | {lvl for lvl in levels if "WX" in lvl})
    summary["compile_levels"] = compile_levels
    summary["achieved"] = ACHIEVED

    tmp = out / "pod"
    pod = build_panel60_pod(tmp)
    summary["pod_heads"] = pod["heads"]
    for name in ("fast", "review"):
        template = f"python/oeh-policy/examples/openwam-{name}.template.json"
        shutil.copy(TREE / template, write(pod["oeh"] / template, ""))
    package = pod["oeh"] / "python/oeh-backend-wallx/oeh_backend_wallx"
    shutil.copytree(TREE / "python/oeh-backend-wallx/oeh_backend_wallx", package, ignore=shutil.ignore_patterns("__pycache__"))
    ckpt = tmp / "wallx-ckpt"
    write(ckpt / "checkpoint/model.safetensors", "w")
    write(ckpt / "checkpoint/normalizer_action.pth", "n")
    text = (FIXTURE.parent / "examples/matrix/robodojo-review-panel60.yaml").read_text(encoding="utf-8")
    for key, pin in pod["heads"].items():
        text = text.replace(PINS[key], pin)
    base = yaml.safe_load(text)
    base["benchmarks"]["robodojo"]["first_decision_seconds"] = 60
    os.environ["FAKE_STEP_LIM"] = str(STEP_LIM)

    for level in compile_levels:
        record = summary["compile"][level] = {}
        if level not in specs:
            record["error"] = "no make_spec output"
            continue
        try:
            grafted = graft(base, specs[level], ckpt)
            spec_path = write(tmp / f"g1-{level}.yaml", yaml.safe_dump(grafted, sort_keys=False))
            lock = compile_matrix(spec_path, tmp / f"compiled-{level}", roots=pod["roots"], state=pod["state"], roles=["pilot"])
            case = lock["cases"][0]
            config = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            record["case_id"] = case.get("case_id")
            record["launch_environment"] = config.get("launch_environment", {})
            record["policy_configs"] = {}
            for name, entry in case["policy_configs"].items():
                frozen_path = Path(entry["path"])
                raw = frozen_path.read_bytes()
                frozen = json.loads(raw)
                validated = validate_config(json.loads(raw))
                keep = out / "frozen" / level / f"{name}.json"
                keep.parent.mkdir(parents=True, exist_ok=True)
                keep.write_bytes(raw)
                record["policy_configs"][name] = {
                    "path": str(frozen_path), "kept": str(keep), "file_sha256": sha(raw), "frozen": frozen,
                    "validated": validated, "configuration_sha256": digest(validated),
                    "revalidate_equal": validated == frozen}
        except BaseException as exc:  # noqa: BLE001 - recorded; the other tree must fail the same way
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()[-2000:]
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str), encoding="utf-8")
    ok = sum(1 for r in summary["compile"].values() if "error" not in r)
    print(f"{LABEL}: make_spec {len(summary['make_spec'])} levels; compiled {ok}/{len(compile_levels)}")


if __name__ == "__main__":
    main()
