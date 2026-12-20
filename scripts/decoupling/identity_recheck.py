#!/usr/bin/env python3
"""Gate 8 of the decoupling charter: every recorded identity.json's configuration_sha256 is reproduced by this tree.

Starts from each identity.json (schema oeh.policy.identity.v1) and takes the configuration.json beside it: the runtime
writes both from the same validated configuration (runtime.py: identity.json = encoded(identity), configuration.json =
encoded(cfg), configuration_sha256 = sha256(encoded(cfg))). Two checks per record:

  bytes    sha256 of configuration.json's bytes == configuration_sha256 (the file is the configuration that was hashed)
  revalid  digest(validate_config(configuration.json)) == configuration_sha256: this tree's validate_config, run on the
           frozen configuration as the policy process runs it when it loads the file, changes nothing (gate 3 and gate 8)

Pure CPU: no card, no OpenWAM, no SAM3. validate_config checks identity_files, so run it where the configurations were
frozen (the node). Test temporary directories (basetemp, pytest-of-*) are skipped.

    PYTHONPATH=<tree>/python/oeh-policy:<tree>/python/oeh-plugins:<tree>/python/oeh-backend-wallx:<tree>/python/oeh-eval:<tree>/python/oeh-sdk \\
        python3 scripts/decoupling/identity_recheck.py /root/wrs/oeh-campaign /root/wrs/ladder

Every backend package a frozen configuration may select (python/oeh-backend-<name>) goes on PYTHONPATH too: the node
installs no entry points, so a backend row is discovered from the path, and a configuration naming one that is not
there is refused (gate 5), not reproduced.

Exit 0 and the last line "reproduced N/N records (M distinct hashes), 0 mismatched, 0 refused" is the pass.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

SKIP = ("/basetemp/", "/pytest-of-", "/.pytest_cache/")


def records(roots):
    for root in roots:
        for path in Path(root).rglob("identity.json"):
            text = str(path)
            if any(part in text for part in SKIP):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("schema") == "oeh.policy.identity.v1" and "configuration_sha256" in data:
                yield path, data


def check(path, identity):
    """(status, detail) for one record: ok | no-config | bytes | revalid | refused."""
    from oeh_policy.contracts import digest, validate_config
    recorded = identity["configuration_sha256"]
    configuration = path.with_name("configuration.json")
    if not configuration.is_file():
        return "no-config", str(configuration)
    raw = configuration.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recorded:
        return "bytes", f"{configuration}: file sha256 != recorded"
    try:
        again = digest(validate_config(json.loads(raw.decode("utf-8"))))
    except Exception as exc:  # noqa: BLE001 - the refusal is the finding
        return "refused", f"{configuration}: {type(exc).__name__}: {exc}"[:300]
    if again != recorded:
        return "revalid", f"{configuration}: validate_config changed the configuration ({again[:12]} != {recorded[:12]})"
    return "ok", recorded


def main(argv):
    roots = argv[1:] or ["."]
    counts = {"ok": 0, "no-config": 0, "bytes": 0, "revalid": 0, "refused": 0}
    hashes, failures = set(), []
    for path, identity in records(roots):
        status, detail = check(path, identity)
        counts[status] += 1
        if status == "ok":
            hashes.add(detail)
        else:
            failures.append((status, path, detail))
    total = sum(counts.values())
    for status, path, detail in failures[:200]:
        print(f"{status.upper()} {path}: {detail}")
    if len(failures) > 200:
        print(f"... {len(failures) - 200} more")
    print(f"records {total}: ok {counts['ok']}, no-config {counts['no-config']}, bytes {counts['bytes']}, "
          f"revalid {counts['revalid']}, refused {counts['refused']}")
    bad = counts["bytes"] + counts["revalid"] + counts["refused"]
    print(f"reproduced {counts['ok']}/{total - counts['no-config']} records ({len(hashes)} distinct hashes), "
          f"{counts['bytes'] + counts['revalid']} mismatched, {counts['refused']} refused"
          + (f"; {counts['no-config']} records without configuration.json skipped" if counts["no-config"] else ""))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
