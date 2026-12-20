#!/usr/bin/env python3
"""G1, the retained-configuration half: this tree's validate_config on another tree's frozen policy configs.
(g1.py runs this with the candidate as "this tree" and the base's summary: configs the base froze must come out the same.)

    PYTHONPATH=<tree>/python/oeh-*:... python g1_cross.py <label-of-this-tree> <summary.json of the freezing tree> <out.json>

For every frozen config the freezing tree recorded (g1_tree.py): validate_config here, its digest, and whether both equal
what the freezing tree's own validate_config produced. A base-frozen configuration must come out byte for byte the same
on the candidate: same validated JSON, same configuration_sha256 (the frozen files keep the base's identity_files, which point
at the base checkout's sources, so this is exactly the policy server loading a retained lock on the new tree).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

LABEL, SUMMARY, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])


def main():
    from oeh_policy.contracts import digest, encoded, validate_config
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows, equal = [], 0
    for level, record in sorted(summary["compile"].items()):
        for name, entry in sorted((record.get("policy_configs") or {}).items()):
            raw = Path(entry["kept"]).read_bytes()
            row = {"level": level, "config": name, "frozen_by": summary["label"], "validated_by": LABEL}
            try:
                validated = validate_config(json.loads(raw))
                row["configuration_sha256"] = digest(validated)
                row["sha_equal"] = row["configuration_sha256"] == entry["configuration_sha256"]
                row["validated_equal"] = encoded(validated) == encoded(entry["validated"])
            except BaseException as exc:  # noqa: BLE001 - the refusal is the finding
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc()[-1500:]
                row["sha_equal"] = row["validated_equal"] = False
            equal += row["sha_equal"] and row["validated_equal"]
            rows.append(row)
    OUT.write_text(json.dumps({"rows": rows, "equal": equal, "total": len(rows)}, indent=1), encoding="utf-8")
    print(f"{summary['label']}-frozen configs validated on {LABEL}: {equal}/{len(rows)} byte-identical "
          f"(validated JSON and configuration_sha256)")


if __name__ == "__main__":
    main()
