#!/usr/bin/env python3
"""G1 on the Mac: OFF byte identity between two trees (git refs or directories).

    python3 scripts/plugin-gates/g1.py --base origin/exp/plugin-trunk --cand HEAD --out <dir>
    python3 scripts/plugin-gates/g1.py --base /path/to/tree --cand plugin/l1-bench-common --repo <git checkout>

A side is either an existing directory (a checkout, used in place) or a git ref of --repo (default: the current
checkout), which is unpacked with `git archive <ref> python providers` into <out>/trees/<label>/. Per side g1_tree.py runs under
that tree's own PYTHONPATH (every python/oeh-* package), then g1_cross.py validates the base's frozen configs on the
candidate, then g1_diff.py writes <out>/g1-report.md and prints three summary lines and a verdict:

    G1 make_spec: every level byte-identical N/N
    G1 base-frozen configs on candidate: validate_config + configuration_sha256 identical N/N
    G1 fresh compile: ... frozen / validated equal (minus identity_files) ...

Exit 0 = PASS: make_spec identical for every level, every base-frozen config identical on the candidate, and fresh
freezes equal except identity_files. identity_files counts are reported, not judged (a candidate that adds sources
adds entries; the reviewer reads them). Trunk vs trunk must be all identical, with identity_files 0 / 0 / 0.

Interpreter: --python, else $GATE_PYTHON, else the workspace's code/environments/icl/bin/python when found, else this one.
It needs PyYAML and the packages' test fixtures' imports (the same environment as scripts/test-eval.sh).
The fixture code (python/oeh-eval/tests) comes from the base tree for both sides, as in W1, unless --fixture is given.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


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


def materialise(spec: str, repo: Path, out: Path, label: str) -> Path:
    path = Path(spec)
    if path.is_dir():
        return path.resolve()
    dest = out / "trees" / label
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", f"{spec}^{{commit}}"],
                            capture_output=True, text=True)
    if commit.returncode:
        sys.exit(f"{spec!r} is neither a directory nor a commit in {repo}")
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", commit.stdout.strip(), "python", "providers"],
                               stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=archive.stdout, check=True)
    if archive.wait():
        sys.exit(f"git archive {spec} failed")
    (dest / "HEAD.txt").write_text(commit.stdout, encoding="utf-8")
    return dest


def pythonpath(tree: Path) -> str:
    return ":".join(str(p) for p in sorted((tree / "python").glob("oeh-*")) if p.is_dir())


def run(python, script, args, tree, env_extra=None):
    env = {**os.environ, "PYTHONPATH": pythonpath(tree), "PYTHONDONTWRITEBYTECODE": "1", **(env_extra or {})}
    return subprocess.run([python, "-B", str(HERE / script), *map(str, args)], cwd=tree, env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="reference tree: directory or git ref")
    ap.add_argument("--cand", required=True, help="tree under test: directory or git ref")
    ap.add_argument("--repo", default=".", help="git checkout that resolves refs (default: cwd)")
    ap.add_argument("--out", default=None, help="work directory (default: ./g1-out)")
    ap.add_argument("--python", default=None)
    ap.add_argument("--fixture", default=None, help="fixture tests dir (default: <base>/python/oeh-eval/tests)")
    args = ap.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out or "g1-out").resolve()
    out.mkdir(parents=True, exist_ok=True)
    python = args.python or default_python()
    base_label, cand_label = label_of(args.base), label_of(args.cand)
    if base_label == cand_label:
        cand_label += "-cand"
        base_label += "-base"
    base = materialise(args.base, repo, out, base_label)
    cand = materialise(args.cand, repo, out, cand_label)
    fixture = Path(args.fixture).resolve() if args.fixture else base / "python/oeh-eval/tests"
    print(f"G1 base {args.base} -> {base}\nG1 cand {args.cand} -> {cand}\nG1 python {python}", flush=True)
    for label, tree in ((base_label, base), (cand_label, cand)):
        if run(python, "g1_tree.py", [label, out, fixture, "--tree", tree], tree).returncode:
            print(f"G1 verdict: ERROR (g1_tree.py failed on {label})")
            return 2
    cross = out / "g1-cross.json"
    if run(python, "g1_cross.py", [cand_label, out / base_label / "summary.json", cross], cand).returncode:
        print("G1 verdict: ERROR (g1_cross.py failed)")
        return 2
    return subprocess.run([sys.executable, str(HERE / "g1_diff.py"), out / base_label / "summary.json",
                           out / cand_label / "summary.json", cross, out / "g1-report.md"]).returncode


if __name__ == "__main__":
    sys.exit(main())
