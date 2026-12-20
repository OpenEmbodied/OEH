"""Copy-isolated, append-only episode records with bounded explicit reads.

These are evidence stores, not a dispatcher or an execution authority. Timestamps
are optional episode simulation seconds; unknown time is never filled from a wall clock.
"""
import copy
import json
import math
from pathlib import Path


class RecordStore:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self._records = []
        if self.path is not None and self.path.exists():
            self._records = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]

        # Only the latest record is retained here, not another growing archive.
        self._snapshot = copy.deepcopy(self._records[-1]) if self._records else None
        self._availability = {"status": "available"}

    def read_snapshot(self):
        """Last committed record and the latest append's independent availability.

        A failed append never publishes its candidate record. An unknown commit
        status means a durable write may be partial; it does not promise rollback.
        Availability describes the latest attempt, not archive repair or durability
        beyond the underlying file close.
        """
        return {"status": "ok" if self._snapshot is not None else "not_observed",
                "snapshot": copy.deepcopy(self._snapshot),
                "availability": copy.deepcopy(self._availability)}

    def append(self, value, *, time_s=None):
        write_started = False
        try:
            if time_s is not None and (isinstance(time_s, bool) or not isinstance(time_s, (int, float))
                                       or not math.isfinite(time_s) or time_s < 0):
                raise ValueError("time_s must be nonnegative finite simulation seconds or None")
            if "sequence" in value or "time_s" in value:
                raise ValueError("sequence and time_s are reserved record fields")
            record = {"sequence": len(self._records), "time_s": time_s, **copy.deepcopy(value)}
            # Complete serialization/copying before any durable write or publication.
            encoded = json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            snapshot = copy.deepcopy(record)
            result = copy.deepcopy(record)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    write_started = True
                    if stream.write(encoded) != len(encoded):
                        raise OSError("incomplete memory record write")
            self._records.append(record)
            self._snapshot = snapshot
        except Exception as exc:
            self._availability = {"status": "write_failed", "error_type": type(exc).__name__,
                                  "commit_status": "unknown" if write_started else "not_committed"}
            raise
        self._availability = {"status": "available"}
        return result

    def query(self, *, offset=0, limit=32, **matches):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("offset must be nonnegative and limit must be in [1, 128]")
        records = [r for r in self._records if all(r.get(k) == v for k, v in matches.items())]
        end = offset + limit
        return {"records": copy.deepcopy(records[offset:end]), "total": len(records),
                "next_offset": end if end < len(records) else None}

    def latest(self):
        return copy.deepcopy(self._records[-1]) if self._records else None
