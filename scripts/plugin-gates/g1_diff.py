#!/usr/bin/env python3
"""G1: compare two g1_tree.py summaries (base vs candidate) and the g1_cross.py result; write a report.

    python3 g1_diff.py <base summary.json> <candidate summary.json> <cross base-on-candidate.json> <report.md>

"base" is the reference tree (develop or the plugin trunk), "candidate" the tree under test. (In W1 these were called
develop and branch; the report text now says base and candidate.)

Normalisation for the freshly compiled side (each tree freezes with its own sources, in its own fixture pod): the tree
root -> <TREE>, the fixture pod directory -> <POD>, the fixture repositories' git heads -> <HEAD:name>. identity_files are
compared as a set of normalised paths plus, per path, whether the digest is equal; every other key must be equal after
normalisation. A difference is listed with its key path.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

DEV, BR, CROSS, REPORT = (Path(arg) for arg in sys.argv[1:5])


def normaliser(summary):
    pairs = [(summary["tree"], "<TREE>"), (str(Path(summary["tree"]).resolve()), "<TREE>")]
    pairs.append((summary["pod"], "<POD>"))
    pairs += [(head, f"<HEAD:{name}>") for name, head in summary["pod_heads"].items()]
    pairs += [(head[:7], f"<HEAD7:{name}>") for name, head in summary["pod_heads"].items()]  # short heads in *_source text
    pairs.sort(key=lambda pair: -len(pair[0]))

    def norm(value):
        if isinstance(value, str):
            for old, new in pairs:
                value = value.replace(old, new)
            return value
        if isinstance(value, dict):
            return {norm(k): norm(v) for k, v in value.items()}
        if isinstance(value, list):
            return [norm(v) for v in value]
        return value
    return norm


def deep_diff(a, b, path=""):
    if type(a) is not type(b):
        return [f"{path}: {json.dumps(a)[:160]} != {json.dumps(b)[:160]}"]
    if isinstance(a, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append(f"{path}.{key}: only on candidate = {json.dumps(b[key])[:160]}")
            elif key not in b:
                out.append(f"{path}.{key}: only on base = {json.dumps(a[key])[:160]}")
            else:
                out += deep_diff(a[key], b[key], f"{path}.{key}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: list {json.dumps(a)[:200]} != {json.dumps(b)[:200]}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in deep_diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {json.dumps(a)[:160]} != {json.dumps(b)[:160]}"]


def split_identity(cfg):
    cfg = dict(cfg)
    files = cfg.pop("identity_files", {}) or {}
    return cfg, files


def identity_delta(dev_files, br_files):
    only_dev = sorted(set(dev_files) - set(br_files))
    only_br = sorted(set(br_files) - set(dev_files))
    changed = sorted(p for p in set(dev_files) & set(br_files) if dev_files[p] != br_files[p])
    return only_dev, only_br, changed


dev = json.loads(DEV.read_text())
br = json.loads(BR.read_text())
cross = json.loads(CROSS.read_text())
nd, nb = normaliser(dev), normaliser(br)
lines = [f"# G1 OFF byte identity: {dev['label']} (base) vs {br['label']} (candidate)", "",
         f"- base tree: `{dev['tree']}`", f"- candidate tree: `{br['tree']}`", ""]

# make_spec
ms_levels = sorted(set(dev["make_spec"]) | set(br["make_spec"]))
ms_equal = [lvl for lvl in ms_levels if dev["make_spec"].get(lvl) == br["make_spec"].get(lvl)]
ms_diff = [lvl for lvl in ms_levels if lvl not in ms_equal]
ms_err = [lvl for lvl in ms_levels if str(dev["make_spec"].get(lvl, "")).startswith("error")]
lines += ["## make_spec (every level make_spec.py offers)", "",
          f"- levels: {len(ms_levels)}; byte-identical spec output: **{len(ms_equal)}/{len(ms_levels)}**; "
          f"different: {ms_diff or 'none'}; erroring on base: {ms_err or 'none'}", ""]

# retained configurations: base-frozen, validated on the candidate
rows = cross["rows"]
bad = [r for r in rows if not (r["sha_equal"] and r["validated_equal"])]
lines += ["## Base-frozen policy configs, validate_config on the candidate", "",
          f"- frozen configs: {cross['total']}; validate_config output and configuration_sha256 byte-identical: "
          f"**{cross['equal']}/{cross['total']}**", ""]
for r in bad:
    lines.append(f"  - {r['level']} {r['config']}: {r.get('error') or 'differs'}")

# fresh compile on each tree
lines += ["", "## Fresh compile + freeze on each tree (normalised)", "",
          "| level | tasks | compile | policy config | frozen (minus identity_files) | validated (minus identity_files) | "
          "identity_files: only base / only candidate / digest changed | launch environment |", "|---|---|---|---|---|---|---|---|"]
tasks_of = {}
for task, lvls in {**br["achieved"], **dev["achieved"]}.items():
    for lvl in lvls:
        tasks_of.setdefault(lvl, []).append(task)
expected_new, changed_union, only_dev_union = set(), set(), set()
all_env = set()
counts = {"levels": 0, "compiled_both": 0, "configs": 0, "frozen_equal": 0, "validated_equal": 0, "same_error": 0}
for level in sorted(set(dev["compile_levels"]) | set(br["compile_levels"])):
    counts["levels"] += 1
    a, b = dev["compile"].get(level, {}), br["compile"].get(level, {})
    if not a or not b:
        counts["one_side"] = counts.get("one_side", 0) + 1
        lines.append(f"| {level} | | only on {'candidate' if not a else 'base'} | | | | | |")
        continue
    tasks = ", ".join(tasks_of.get(level, [])) or ("WallX" if "WX" in level else "")
    if "error" in a or "error" in b:
        same = nd(a.get("error")) == nb(b.get("error"))
        counts["same_error"] += same
        lines.append(f"| {level} | {tasks} | base: {str(a.get('error'))[:90]} / candidate: {str(b.get('error'))[:90]} | "
                     f"{'same error' if same else 'DIFFERENT'} | | | | |")
        continue
    counts["compiled_both"] += 1
    env_diff = deep_diff(nd(a["launch_environment"]), nb(b["launch_environment"]))
    for d in env_diff:
        all_env.add(d)
    for name in sorted(set(a["policy_configs"]) | set(b["policy_configs"])):
        counts["configs"] += 1
        pa, pb = a["policy_configs"].get(name), b["policy_configs"].get(name)
        if pa is None or pb is None:
            lines.append(f"| {level} | {tasks} | ok | {name} | missing on one side | | | |")
            continue
        fa, ia = split_identity(nd(pa["frozen"]))
        fb, ib = split_identity(nb(pb["frozen"]))
        va, _ = split_identity(nd(pa["validated"]))
        vb, _ = split_identity(nb(pb["validated"]))
        fd, vd = deep_diff(fa, fb), deep_diff(va, vb)
        counts["frozen_equal"] += not fd
        counts["validated_equal"] += not vd
        only_dev, only_br, changed = identity_delta(ia, ib)
        expected_new.update(only_br)
        changed_union.update(changed)
        only_dev_union.update(only_dev)
        lines.append(f"| {level} | {tasks} | ok | {name} | {'equal' if not fd else '<br>'.join(fd)[:600]} | "
                     f"{'equal' if not vd else '<br>'.join(vd)[:600]} | {len(only_dev)} / {len(only_br)} / {len(changed)} | "
                     f"{'equal' if not env_diff else '<br>'.join(env_diff)[:400]} |")
lines += ["", f"- levels: {counts['levels']}; compiled on both trees: {counts['compiled_both']}; failing identically on "
          f"both: {counts['same_error']}; policy configs compared: {counts['configs']}; frozen equal (minus identity_files): "
          f"{counts['frozen_equal']}; validated equal (minus identity_files): {counts['validated_equal']}", "",
          "### identity_files entries only in candidate freezes (union)", ""]
lines += [f"- `{p}`" for p in sorted(expected_new)] or ["- none"]
lines += ["", "### identity_files entries whose digest differs (the candidate's changed sources; union)", ""]
lines += [f"- `{p}`" for p in sorted(changed_union)] or ["- none"]
lines += ["", "### identity_files entries only in base freezes (union)", ""]
lines += [f"- `{p}`" for p in sorted(only_dev_union)] or ["- none"]
lines += ["", "### launch environment differences (union)", ""]
lines += [f"- {d}" for d in sorted(all_env)] or ["- none"]
REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
ident = counts["frozen_equal"] == counts["validated_equal"] == counts["configs"] and not counts.get("one_side")
passed = not ms_diff and not ms_err and cross["equal"] == cross["total"] and ident
print(f"G1 make_spec: every level byte-identical {len(ms_equal)}/{len(ms_levels)}")
print(f"G1 base-frozen configs on candidate: validate_config + configuration_sha256 identical {cross['equal']}/{cross['total']}")
print(f"G1 fresh compile: {counts['compiled_both']}/{counts['levels']} levels compile on both (same error on both: {counts['same_error']}, "
      f"one side only: {counts.get('one_side', 0)}); {counts['configs']} policy configs, frozen equal {counts['frozen_equal']}/{counts['configs']}, "
      f"validated equal {counts['validated_equal']}/{counts['configs']} (both minus identity_files)")
print(f"G1 identity_files (union over configs): only base {len(only_dev_union)}, only candidate {len(expected_new)}, digest changed {len(changed_union)}; "
      f"launch-environment differences {len(all_env)}")
print("G1 verdict: " + ("PASS" if passed else "FAIL") + f" (report {REPORT})")
sys.exit(0 if passed else 1)
