#!/usr/bin/env python3
"""Gate 8, node side: one status line per recorded identity.json, for identity_compare.py to compare.

    PYTHONPATH=<every python/oeh-* of the tree under test> python -B identity_dump.py <identity_recheck.py> <out.tsv> <root>...

Loads scripts/decoupling/identity_recheck.py by path and calls its own records() and check() on every record under the
roots, so the statuses are exactly the stock script's (ok | no-config | bytes | revalid | refused). Output, one line per
record, sorted by path: status TAB path TAB detail (empty for ok). The stock script prints only its first 200 failures;
this dump keeps all of them. Pure CPU; run it once per tree (candidate and base) on the same roots, same node, back to back.
Needs Python 3.8+ and the packages on PYTHONPATH; no third-party imports of its own.
"""
import importlib.util
import sys

if len(sys.argv) < 4:
    sys.exit(__doc__)
spec = importlib.util.spec_from_file_location("identity_recheck", sys.argv[1])
ir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ir)
rows = []
for path, identity in ir.records(sys.argv[3:]):
    try:
        status, detail = ir.check(path, identity)
    except Exception as exc:  # noqa: BLE001 - recorded, so a crash on one record does not hide the rest
        status, detail = "crash", f"{type(exc).__name__}: {exc}"
    rows.append((str(path), status, "" if status == "ok" else " ".join(str(detail).split())))
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for path, status, detail in sorted(rows):
        out.write(f"{status}\t{path}\t{detail}\n")
print(f"identity_dump: {len(rows)} records -> {sys.argv[2]}")
