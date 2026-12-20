#!/usr/bin/env python3
"""Classify the differences g1_bench.py reports after a PR that touches source files the frozen configs digest.

    python3 scripts/plugin-gates/bench_norm.py <out>/<base label> <out>/<cand label> --diff <base ref> <cand ref> [--repo .]
    python3 scripts/plugin-gates/bench_norm.py <base capture> <cand capture> --changed <path> [<path> ...]

g1_bench.py compares byte for byte, so a PR that edits a top-level `oeh_policy/*.py` or anything an OEH policy config lists
in `identity_files` fails it by construction: `oeh_policy/libero_config.freeze` folds every top-level `oeh_policy/*.py`
digest into the LIBERO family's `configuration_sha256`, and every frozen OEH config records `identity_files` digests. That
is a declared identity migration (R7.6), but each difference must be accounted for. This script does the accounting, on
the two captures g1_bench.py already wrote (the labels under its --out), with the standard library only:

 (a) policy configs that differ only in `identity_files` digests: same key set, and each changed key is a file the PR
     changed;
 (b) LIBERO-family policy configs that differ in `policy_code_hashes["<file>"]` (the file is one the PR changed); their
     two `configuration_sha256` must each equal the digest of the record's other fields (oeh_policy.contracts.digest);
 (c) everything derived from (a) and (b): case configs and matrix locks that carry a changed config digest or file hash.
     Replace each old hash by its new one and the file must then be byte-identical to the candidate's (a lock may still
     differ in `compiled_utc`, `compute_host.pod.recorded` and `body_sha256`, the same exemption g1_bench.py makes).

Anything else is "unexplained": a difference in a config beyond those fields, a changed digest for a file the PR did not
touch, a file on one side only, a derived file that still differs after substitution. Exit 0 = every difference explained
(no difference at all counts), 1 = unexplained differences, 2 = bad input. Tests present on one side only are skipped
(g1_bench.py judges those).

It is a separate script, not a mode of g1_bench.py: g1_bench.py stays the strict byte-for-byte gate whose verdict never
depends on a change list, and this reads its output afterwards, in seconds, without a second capture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

LOCK = "matrix.lock.json"
LOCK_FREE = ("compiled_utc", "body_sha256")


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("expected finite JSON data")


def digest(value) -> str:
    """Same as oeh_policy.contracts.digest (tests/test_gate_bench_norm.py pins that)."""
    text = json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strip_lock(lock: dict) -> dict:
    lock = {k: v for k, v in lock.items() if k not in LOCK_FREE}
    host = lock.get("compute_host")
    if isinstance(host, dict) and isinstance(host.get("pod"), dict):
        lock["compute_host"] = {**host, "pod": {k: v for k, v in host["pod"].items() if k != "recorded"}}
    return lock


def captured(root: Path) -> dict[Path, Path]:
    return {p.relative_to(root): p for p in sorted(root.rglob("*")) if p.is_file() and p.name != "results.json"}


def matches(key: str, changed: list[str]) -> str | None:
    """The changed path a digest key names: the key is that path, or ends with it (keys carry the tree's absolute path)."""
    for path in changed:
        if key == path or key.endswith("/" + path):
            return path
    return None


def kind_of(relative: Path) -> str:
    if relative.name == LOCK:
        return "lock"
    if "configs" in relative.parts:
        return "case"
    if "policy" in relative.parts:
        return "policy"
    return "other"


def classify(base: Path, cand: Path, changed: list[str]) -> dict:
    """The accounting; returns counts and the unexplained list (no printing)."""
    changed = [c.strip("/") for c in changed]
    on_base, on_cand = captured(base), captured(cand)
    tests = {side: {p.parts[0] for p in files} for side, files in (("base", on_base), ("cand", on_cand))}
    common = tests["base"] & tests["cand"]
    on_base = {p: f for p, f in on_base.items() if p.parts[0] in common}
    on_cand = {p: f for p, f in on_cand.items() if p.parts[0] in common}
    unexplained: list[tuple[Path, str]] = []
    for path in sorted(set(on_base) ^ set(on_cand)):
        unexplained.append((path, "file on one side only"))
    shared = sorted(set(on_base) & set(on_cand))
    differing = [p for p in shared if on_base[p].read_bytes() != on_cand[p].read_bytes()]
    counts = {"differing": len(differing), "a": 0, "b": 0, "c_case": 0, "c_lock": 0, "c_other": 0,
              "common_tests": len(common), "files": len(shared)}
    changed_keys: dict[tuple[str, str], int] = {}
    replace: dict[str, str] = {}
    pending: list[Path] = []

    def note(field: str, key: str, path: Path) -> bool:
        hit = matches(key, changed) if field == "identity_files" else next(
            (c for c in changed if c.endswith("oeh_policy/" + key)), None)
        if hit is None:
            unexplained.append((path, f"{field} digest changed for {key}, which the change list does not contain"))
            return False
        changed_keys[(field, hit)] = changed_keys.get((field, hit), 0) + 1
        return True

    for path in differing:
        a, b = on_base[path].read_bytes(), on_cand[path].read_bytes()
        try:
            ja, jb = json.loads(a), json.loads(b)
        except ValueError:
            pending.append(path)
            continue
        fields = ("identity_files", "policy_code_hashes")
        is_policy = (isinstance(ja, dict) and isinstance(jb, dict)
                     and any(isinstance(ja.get(f), dict) for f in fields))
        if not is_policy:
            pending.append(path)
            continue
        full_a, full_b = dict(ja), dict(jb)
        ok, hashes_changed = True, False
        for field in fields:
            ia, ib = ja.pop(field, None), jb.pop(field, None)
            if (ia is None) != (ib is None) or (ia is not None and set(ia) != set(ib)):
                unexplained.append((path, f"{field} keys differ"))
                ok = False
                break
            for key in ia or {}:
                if ia[key] != ib[key]:
                    ok = note(field, key, path) and ok
                    hashes_changed = hashes_changed or field == "policy_code_hashes"
        if not ok:
            continue
        if "policy_code_hashes" in full_a:
            for name, rec in (("base", full_a), ("cand", full_b)):
                rest = {k: v for k, v in rec.items() if k != "configuration_sha256"}
                if rec.get("configuration_sha256") != digest(rest):
                    unexplained.append((path, f"{name} configuration_sha256 is not the digest of the record"))
                    ok = False
            if not ok:
                continue
            replace[full_a["configuration_sha256"]] = full_b["configuration_sha256"]
            ja.pop("configuration_sha256", None)
            jb.pop("configuration_sha256", None)
        if ja != jb:
            unexplained.append((path, "policy config differs beyond its source digests"))
            continue
        replace[sha(a)] = sha(b)
        counts["b" if hashes_changed else "a"] += 1
    # Derived files: substitute until nothing more resolves (a lock can carry a case's hash, which carries a config's).
    progress = True
    while pending and progress:
        progress, rest = False, []
        for path in pending:
            a, b = on_base[path].read_bytes(), on_cand[path].read_bytes()
            text = a.decode("utf-8", "replace")
            for old, new in replace.items():
                text = text.replace(old, new)
            try:
                same = (strip_lock(json.loads(text)) == strip_lock(json.loads(b)) if path.name == LOCK
                        else text.encode() == b)
            except ValueError:
                same = False
            if same:
                replace[sha(a)] = sha(b)
                counts["c_" + kind_of(path)] += 1
                progress = True
            else:
                rest.append(path)
        pending = rest
    for path in pending:
        unexplained.append((path, "differs after substituting the derived hashes"))
    return {"counts": counts, "keys": changed_keys, "unexplained": unexplained,
            "skipped_tests": sorted(tests["base"] ^ tests["cand"])}


def report(result: dict) -> list[str]:
    c = result["counts"]
    c_total = c["c_case"] + c["c_lock"] + c["c_other"]
    lines = [f"G1-bench-norm: {c['files']} files in {c['common_tests']} tests on both sides; {c['differing']} differ"]
    if result["skipped_tests"]:
        lines.append(f"G1-bench-norm: skipped {len(result['skipped_tests'])} test(s) on one side only (g1_bench judges them)")
    lines.append(f"G1-bench-norm (a) policy configs differing only in identity_files digests: {c['a']}")
    lines.append(f"G1-bench-norm (b) LIBERO-family configs differing in policy_code_hashes: {c['b']}")
    lines.append(f"G1-bench-norm (c) derived from (a)/(b): case configs {c['c_case']}, locks {c['c_lock']}"
                 + (f", other {c['c_other']}" if c["c_other"] else "") + f" (total {c_total})")
    for (field, path), n in sorted(result["keys"].items()):
        lines.append(f"G1-bench-norm   {field} {path}: {n} configs")
    unexplained = result["unexplained"]
    lines.append(f"G1-bench-norm unexplained: {len(unexplained)}")
    lines += [f"G1-bench-norm   {path}: {why}" for path, why in unexplained[:20]]
    if len(unexplained) > 20:
        lines.append(f"G1-bench-norm   ... {len(unexplained) - 20} more")
    lines.append("G1-bench-norm verdict: " + ("EXPLAINED" if not unexplained else "UNEXPLAINED"))
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", type=Path, help="g1_bench capture of the base: <out>/<base label>")
    ap.add_argument("cand", type=Path, help="g1_bench capture of the candidate: <out>/<cand label>")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--changed", nargs="+", help="files the PR changed, repo-relative (a path suffix is enough)")
    what.add_argument("--diff", nargs=2, metavar=("BASE_REF", "CAND_REF"),
                      help="take the change list from git diff --name-only BASE_REF...CAND_REF in --repo")
    ap.add_argument("--repo", default=".", help="git checkout that resolves --diff (default: cwd)")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    for root in (args.base, args.cand):
        if not (root / "results.json").is_file():
            print(f"G1-bench-norm: {root} is not a g1_bench capture (no results.json)", file=sys.stderr)
            return 2
    if args.diff:
        done = subprocess.run(["git", "-C", args.repo, "diff", "--name-only", f"{args.diff[0]}...{args.diff[1]}"],
                              capture_output=True, text=True)
        if done.returncode:
            print(done.stderr, file=sys.stderr)
            return 2
        changed = done.stdout.split("\n")
    else:
        changed = args.changed
    changed = [c for c in changed if c]
    result = classify(args.base, args.cand, changed)
    lines = report(result)
    print("\n".join(lines))
    if args.report:
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if result["unexplained"] else 0


if __name__ == "__main__":
    sys.exit(main())
