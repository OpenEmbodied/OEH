#!/usr/bin/env python3
"""G1 for the matrix compiler: every benchmark's compile output byte-identical between two trees.

    python3 scripts/plugin-gates/g1_bench.py --base origin/exp/plugin-trunk --cand HEAD --out <dir>

g1.py covers RoboDojo's make_spec levels and policy freezes. This covers what `oeh_eval.matrix.compile_matrix` writes for
every benchmark (RoboDojo, LIBERO / -Plus / -Pro, RoboTwin, RoboCasa365, RoboCasa GR1, VLABench, EBench): the case
configs, the frozen OEH policy configs with their templates, the matrix locks, and the text of every refused compile. A PR
that touches `matrix_emit.py`, `matrix.py`, an emitter or a `bench.adapter` Provider runs it, across all benchmarks,
because the compiler is shared.

How: each side (a git ref of --repo, or a directory) is unpacked into the same path, <out>/tree (refs by `git archive` of
the whole commit), one after the other, because case configs and locks name the tree and the fixture paths. Under that
tree's own PYTHONPATH, `g1_bench.py capture` runs the test modules that compile (every python/oeh-eval/tests/test_*.py that
calls compile_matrix, found in the base tree; --tests to choose) in one pytest process, with every compile_matrix call
wrapped: its whole output directory is copied to <out>/<label>/<test>/<n>/out/, or its refusal text to refused.txt. For
byte-comparable output across the two runs:
- pytest's basetemp is <out>/work/basetemp, and tempfile.TemporaryDirectory yields <out>/work/<test>-<k>, wiped first;
- the fixture repositories' commits carry fixed author and committer dates, so their heads are the same;
- each side runs its own tests (python/oeh-eval/tests of that tree), so a test the candidate adapts still runs.

`compare` then pairs the two captures file by file. A matrix.lock.json may differ only in the compile time and what is
computed from it: `compiled_utc`, `compute_host.pod.recorded` and `body_sha256` (LOCK_TIMESTAMPS). Every other file must be
byte-identical, every test must end the same way with the same number of compile calls, and no file may exist on one
side only. A test only the candidate has (one the PR adds) must pass; its output is listed, not compared. A test only the
base has fails the gate. Exit 0 = PASS, 1 = FAIL, 2 = the capture itself failed. <out>/g1-bench-report.md lists every
difference.

    python3 scripts/plugin-gates/g1_bench.py compare <out>/<base label> <out>/<cand label> [--report <file>]

Interpreter: --python, else $GATE_PYTHON, else the workspace's code/environments/icl/bin/python, else this one (the same
rule as g1.py; it needs pytest, PyYAML and what scripts/test-eval.sh needs). About three minutes per side on the Mac.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FIXED_DATE = "2026-11-11T00:00:00+0000"
# Lock fields that hold the compile's wall-clock time, or are computed from it (the body digest covers the whole lock).
LOCK_TIMESTAMPS = (".compiled_utc", ".compute_host.pod.recorded", ".body_sha256")
LOCK = "matrix.lock.json"


def default_python() -> str:
    if os.environ.get("GATE_PYTHON"):
        return os.environ["GATE_PYTHON"]
    for parent in HERE.parents:
        candidate = parent.parent / "environments/icl/bin/python"
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def label_of(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", spec.strip("/")).strip("-")[-60:] or "tree"


def safe(nodeid: str) -> str:
    """A pytest node id as one directory name: tests/test_matrix.py::MatrixTest::test_x -> test_matrix.MatrixTest.test_x."""
    text = nodeid.split("/")[-1].replace(".py::", ".").replace("::", ".")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


# ------------------------------------------------------------------ capture (runs inside the tree under test)

def capture(label: str, out: Path, modules: list[str]) -> int:
    os.environ.update(GIT_AUTHOR_DATE=FIXED_DATE, GIT_COMMITTER_DATE=FIXED_DATE)
    work, keep = out / "work", out / label
    for path in (work, keep):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
    state = {"test": "session", "temps": 0, "calls": 0}

    class FixedTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            state["temps"] += 1
            self.name = str(work / f"{state['test']}-{state['temps']}")
            if os.path.exists(self.name):
                shutil.rmtree(self.name)
            os.makedirs(self.name)

        def __enter__(self):
            return self.name

        def __exit__(self, *exc):
            self.cleanup()

        def cleanup(self):
            shutil.rmtree(self.name, ignore_errors=True)

    import tempfile
    tempfile.TemporaryDirectory = FixedTemporaryDirectory
    import oeh_eval.matrix as matrix  # patched before any test module imports the name
    real = matrix.compile_matrix

    def compile_matrix(spec_path, out_dir, *args, **kwargs):
        state["calls"] += 1
        target = keep / state["test"] / str(state["calls"])
        target.mkdir(parents=True, exist_ok=True)
        try:
            lock = real(spec_path, out_dir, *args, **kwargs)
        except BaseException as exc:
            (target / "refused.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            raise
        out_dir = Path(out_dir)
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                copy = target / "out" / path.relative_to(out_dir)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, copy)
        for case in lock["cases"]:  # a frozen policy config written outside the output directory
            for role, entry in case.get("policy_configs", {}).items():
                source = Path(entry["path"])
                if not source.is_relative_to(out_dir):
                    copy = target / "policy" / case["benchmark"] / case["case_id"] / f"{role}.json"
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, copy)
        return lock

    matrix.compile_matrix = compile_matrix
    results: dict[str, dict] = {}

    class Recorder:
        def pytest_runtest_setup(self, item):
            state.update(test=safe(item.nodeid), temps=0, calls=0)
            results[state["test"]] = {"outcome": "passed", "compiles": 0}

        def pytest_runtest_logreport(self, report):
            entry = results.setdefault(safe(report.nodeid), {"outcome": "passed", "compiles": 0})
            if report.failed:
                entry["outcome"] = f"failed in {report.when}"
            elif report.skipped and entry["outcome"] == "passed":
                entry["outcome"] = "skipped"

        def pytest_runtest_teardown(self, item):
            results[safe(item.nodeid)]["compiles"] = state["calls"]

    import pytest
    code = pytest.main(["-q", "-p", "no:cacheprovider", f"--basetemp={work / 'basetemp'}", *modules],
                       plugins=[Recorder()])
    (keep / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for entry in results.values():
        counts[entry["outcome"]] = counts.get(entry["outcome"], 0) + 1
    print(f"{label}: {len(results)} tests {counts}; {sum(e['compiles'] for e in results.values())} compile calls "
          f"(pytest exit {int(code)})", flush=True)
    return 0


# ------------------------------------------------------------------ compare (anywhere, stdlib only)

def json_differences(a, b, path="", found=None) -> list[str]:
    found = [] if found is None else found
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            json_differences(a.get(key, "<absent>"), b.get(key, "<absent>"), f"{path}.{key}", found)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for index, (x, y) in enumerate(zip(a, b)):
            json_differences(x, y, f"{path}[{index}]", found)
    elif a != b:
        found.append(path)
    return found


def kind_of(relative: Path) -> str:
    parts = relative.parts
    if parts[-1] == "refused.txt":
        return "refusal"
    if parts[-1] == LOCK:
        return "lock"
    if "configs" in parts:
        return "case config"
    if "policy" in parts:
        return "policy config"
    return "other"


def files_of(root: Path) -> dict[Path, Path]:
    return {path.relative_to(root): path for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "results.json"}


def compare(base: Path, cand: Path, report: Path | None) -> int:
    lines, problems = [f"# G1 bench compile: {base.name} vs {cand.name}", ""], []
    results = {side: json.loads((root / "results.json").read_text(encoding="utf-8")) for side, root in
               (("base", base), ("cand", cand))}
    # A test only the candidate has (one the PR adds) is new evidence: its outcome is checked, its files are not
    # compared. A test only the base has is a compile the candidate no longer runs: a difference.
    new_tests = sorted(set(results["cand"]) - set(results["base"]))
    gone_tests = sorted(set(results["base"]) - set(results["cand"]))
    outcome_diffs = sorted(test for test in set(results["base"]) & set(results["cand"])
                           if results["base"][test]["outcome"] != results["cand"][test]["outcome"])
    count_diffs = sorted(test for test in set(results["base"]) & set(results["cand"])
                         if results["base"][test]["compiles"] != results["cand"][test]["compiles"])
    calls = {side: sum(entry["compiles"] for entry in data.values()) for side, data in results.items()}
    outcomes = {side: {} for side in results}
    for side, data in results.items():
        for entry in data.values():
            outcomes[side][entry["outcome"]] = outcomes[side].get(entry["outcome"], 0) + 1
    files = {"base": files_of(base), "cand": {relative: path for relative, path in files_of(cand).items()
                                              if relative.parts[0] not in new_tests}}
    only_base = sorted(set(files["base"]) - set(files["cand"]))
    only_cand = sorted(set(files["cand"]) - set(files["base"]))
    identical, timestamp_only, different, by_kind = 0, 0, [], {}
    for relative in sorted(set(files["base"]) & set(files["cand"])):
        kind = kind_of(relative)
        tally = by_kind.setdefault(kind, [0, 0])
        tally[0] += 1
        a, b = files["base"][relative].read_bytes(), files["cand"][relative].read_bytes()
        if a == b:
            identical += 1
            tally[1] += 1
            continue
        if relative.name == LOCK:
            fields = json_differences(json.loads(a), json.loads(b))
            if fields and set(fields) <= set(LOCK_TIMESTAMPS):
                timestamp_only += 1
                tally[1] += 1
                continue
            different.append(f"{relative}: lock fields {[f for f in fields if f not in LOCK_TIMESTAMPS]}")
        else:
            different.append(f"{relative}: bytes differ")
    for test in outcome_diffs:
        problems.append(f"test outcome {test}: base {(results['base'].get(test) or {}).get('outcome')}, "
                        f"cand {(results['cand'].get(test) or {}).get('outcome')}")
    problems += [f"test only on base (the candidate no longer runs it): {test}" for test in gone_tests]
    problems += [f"new test on cand not passing: {test} ({results['cand'][test]['outcome']})" for test in new_tests
                 if results["cand"][test]["outcome"] not in ("passed", "skipped")]
    for test in count_diffs:
        problems.append(f"compile calls {test}: base {results['base'][test]['compiles']}, "
                        f"cand {results['cand'][test]['compiles']}")
    problems += [f"only on base: {path}" for path in only_base] + [f"only on cand: {path}" for path in only_cand]
    problems += different
    common = len(set(files["base"]) & set(files["cand"]))
    summary = [
        f"G1-bench tests: base {len(results['base'])} {outcomes['base']}, cand {len(results['cand'])} {outcomes['cand']}; "
        f"outcome differences {len(outcome_diffs)}, compile-count differences {len(count_diffs)}; only on base "
        f"{len(gone_tests)}, new on cand {len(new_tests)} (outcome checked, files not compared)",
        f"G1-bench compile calls: base {calls['base']}, cand {calls['cand']}",
        f"G1-bench files: {common} on both (only base {len(only_base)}, only cand {len(only_cand)}); byte-identical "
        f"{identical}, locks equal except {', '.join(f.lstrip('.') for f in LOCK_TIMESTAMPS)} {timestamp_only}, "
        f"different {len(different)}",
        "G1-bench by kind (equal/total): " + ", ".join(f"{kind} {done}/{total}" for kind, (total, done) in sorted(by_kind.items())),
    ]
    verdict = "PASS" if not problems else "FAIL"
    summary.append(f"G1-bench verdict: {verdict}")
    lines += summary + ["", "## Differences", ""] + ([f"- {item}" for item in problems] or ["none"])
    lines += ["", "## New tests on the candidate (outcome checked, files not compared)", ""] + (
        [f"- {test}: {results['cand'][test]['outcome']}, {results['cand'][test]['compiles']} compile calls"
         for test in new_tests] or ["none"])
    failing = sorted(test for test, entry in results["cand"].items() if entry["outcome"].startswith("failed"))
    lines += ["", "## Candidate tests not passing", ""] + ([f"- {test}" for test in failing] or ["none"])
    if report is not None:
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(summary), flush=True)
    return 0 if verdict == "PASS" else 1


# ------------------------------------------------------------------ driver

def materialise(spec: str, repo: Path, tree: Path) -> str:
    """Unpack one side into `tree` (always the same path); returns what was unpacked, for the report."""
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    path = Path(spec)
    if path.is_dir():
        shutil.copytree(path, tree, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".venv*", "node_modules"))
        return f"directory {path.resolve()}"
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", f"{spec}^{{commit}}"],
                            capture_output=True, text=True)
    if commit.returncode:
        sys.exit(f"{spec!r} is neither a directory nor a commit in {repo}")
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", commit.stdout.strip()],
                               stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(tree)], stdin=archive.stdout, check=True)
    if archive.wait():
        sys.exit(f"git archive {spec} failed")
    (tree / "HEAD.txt").write_text(commit.stdout, encoding="utf-8")
    return f"commit {commit.stdout.strip()}"


def compile_tests(tree: Path) -> list[str]:
    tests = tree / "python/oeh-eval/tests"
    return sorted(f"tests/{path.name}" for path in tests.glob("test_*.py")
                  if "compile_matrix" in path.read_text(encoding="utf-8"))


def pythonpath(tree: Path) -> str:
    return ":".join(str(p) for p in sorted((tree / "python").glob("oeh-*")) if p.is_dir())


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "capture":
        return capture(sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4:])
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        ap = argparse.ArgumentParser(prog="g1_bench.py compare")
        ap.add_argument("base", type=Path)
        ap.add_argument("cand", type=Path)
        ap.add_argument("--report", type=Path, default=None)
        args = ap.parse_args(sys.argv[2:])
        return compare(args.base, args.cand, args.report)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="reference tree: directory or git ref")
    ap.add_argument("--cand", required=True, help="tree under test: directory or git ref")
    ap.add_argument("--repo", default=".", help="git checkout that resolves refs (default: cwd)")
    ap.add_argument("--out", default=None, help="work directory (default: ./g1-bench-out)")
    ap.add_argument("--python", default=None)
    ap.add_argument("--tests", nargs="*", default=None,
                    help="test modules relative to python/oeh-eval (default: every tests/test_*.py of the base tree "
                         "that calls compile_matrix)")
    args = ap.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out or "g1-bench-out").resolve()
    out.mkdir(parents=True, exist_ok=True)
    python = args.python or default_python()
    labels = [label_of(args.base), label_of(args.cand)]
    if labels[0] == labels[1]:
        labels = [labels[0] + "-base", labels[1] + "-cand"]
    tree = out / "tree"
    modules = args.tests
    print(f"G1-bench python {python}\nG1-bench tree {tree} (both sides, one after the other)", flush=True)
    for label, spec in zip(labels, (args.base, args.cand)):
        what = materialise(spec, repo, tree)
        if modules is None:
            modules = compile_tests(tree)
            print(f"G1-bench test modules ({len(modules)}, from the base tree): {' '.join(modules)}", flush=True)
        print(f"G1-bench {label}: {spec} -> {what}", flush=True)
        env = {**os.environ, "PYTHONPATH": pythonpath(tree), "PYTHONDONTWRITEBYTECODE": "1",
               "MPLCONFIGDIR": str(out / "work-mpl")}
        done = subprocess.run([python, "-B", str(HERE / "g1_bench.py"), "capture", label, str(out), *modules],
                              cwd=tree / "python/oeh-eval", env=env)
        if done.returncode or not (out / label / "results.json").is_file():
            print(f"G1-bench verdict: ERROR (capture failed on {label})")
            return 2
    shutil.rmtree(tree, ignore_errors=True)
    shutil.rmtree(out / "work", ignore_errors=True)
    return compare(out / labels[0], out / labels[1], out / "g1-bench-report.md")


if __name__ == "__main__":
    sys.exit(main())
