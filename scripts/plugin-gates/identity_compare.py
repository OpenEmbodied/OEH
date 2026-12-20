#!/usr/bin/env python3
"""Gate 8, local half: compare two identity_dump.py outputs record by record.

    python3 identity_compare.py <base.tsv> <cand.tsv> [--base-root DIR --cand-root DIR] [--list N]

Per record (matched by path): the status and the reason text must be identical. Reason text is compared after the two
tree roots are replaced by <TREE> (give --base-root / --cand-root when a reason names the tree under test). Prints

    records: base N, cand M, common K
    status counts: base {...} | cand {...}
    different status or reason: D
    only on base: X   only on cand: Y            (the paths are listed, up to --list, default 20)
    G8 verdict: PASS | FAIL | RERUN

PASS (exit 0): no common record differs and no record is on one side only. FAIL (exit 1): at least one common record
differs. RERUN (exit 3): records differ only in presence; campaigns on the node are live and write new identity.json
files between the two dumps, so dump both trees again back to back, or explain each listed path. A record that the
base reproduces (ok) and the candidate refuses or mismatches is called out first. stdlib only; also runs on the node.
"""
import argparse
from collections import Counter
import sys


def load(path, root):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            status, record, detail = (line.split("\t", 2) + ["", ""])[:3]
            if root:
                detail = detail.replace(root, "<TREE>")
                record = record.replace(root, "<TREE>")
            rows[record] = (status, detail)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--base-root", default="")
    ap.add_argument("--cand-root", default="")
    ap.add_argument("--list", type=int, default=20)
    args = ap.parse_args()
    base, cand = load(args.base, args.base_root.rstrip("/")), load(args.cand, args.cand_root.rstrip("/"))
    common = sorted(set(base) & set(cand))
    only_base, only_cand = sorted(set(base) - set(cand)), sorted(set(cand) - set(base))
    diff = [r for r in common if base[r] != cand[r]]
    print(f"records: base {len(base)}, cand {len(cand)}, common {len(common)}")
    print(f"status counts: base {dict(sorted(Counter(s for s, _ in base.values()).items()))} | "
          f"cand {dict(sorted(Counter(s for s, _ in cand.values()).items()))}")
    regress = [r for r in diff if base[r][0] == "ok"]
    print(f"different status or reason: {len(diff)} (base ok, cand not: {len(regress)})")
    for r in (regress + [d for d in diff if d not in regress])[: args.list]:
        print(f"  DIFF {r}\n    base: {base[r][0]} {base[r][1][:200]}\n    cand: {cand[r][0]} {cand[r][1][:200]}")
    print(f"only on base: {len(only_base)}   only on cand: {len(only_cand)}")
    for r in only_base[: args.list]:
        print(f"  ONLY-BASE {r} ({base[r][0]})")
    for r in only_cand[: args.list]:
        print(f"  ONLY-CAND {r} ({cand[r][0]})")
    if diff:
        verdict, code = "FAIL", 1
    elif only_base or only_cand:
        verdict, code = "RERUN", 3
    else:
        verdict, code = "PASS", 0
    print(f"G8 verdict: {verdict}")
    return code


if __name__ == "__main__":
    sys.exit(main())
