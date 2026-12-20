"""One semantic clock: finite episode-relative simulation seconds.

Ticks are transport provenance only, never a memory query coordinate. Decimal
multiplication avoids cumulative floating point drift; no epsilon merges instants.
"""
from decimal import Decimal
import json
import math
from pathlib import Path

from .clock_service import CLOCK_SCHEMA, TIME_DOMAIN  # the Service Definition `memory.clock` owns both strings


def seconds(value):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError("time must be finite nonnegative episode simulation seconds")
    return value


def validate_clock(value):
    required = {"schema", "source", "epoch", "origin_tick", "physics_tick", "physics_dt_s", "sim_time_s"}
    if not isinstance(value, dict) or set(value) != required or value["schema"] != CLOCK_SCHEMA:
        raise ValueError("authoritative simulation clock required")
    if value["source"] != "robodojo.physics_counter" or not isinstance(value["epoch"], str) or not value["epoch"]:
        raise ValueError("unsupported simulation clock provenance")
    for key in ("origin_tick", "physics_tick"):
        if type(value[key]) is not int or value[key] < 0:
            raise ValueError("invalid physical tick provenance")
    dt = seconds(value["physics_dt_s"])
    if dt is None or dt == 0 or value["physics_tick"] < value["origin_tick"]:
        raise ValueError("invalid physical clock origin/period")
    actual = float(Decimal(value["physics_tick"] - value["origin_tick"]) * Decimal(str(dt)))
    if seconds(value["sim_time_s"]) != actual:
        raise ValueError("simulation seconds disagree with physical provenance")
    return dict(value)


class EpisodeClock:
    """Validate receipt/observation clocks and reject cross-episode or reset reuse."""
    def __init__(self, directory, episode_id):
        self.path = Path(directory) / "memory-clock.json"
        self.episode_id = episode_id
        self.last = None
        self.uncertain = False
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["episode_id"] != episode_id:
                raise ValueError("memory clock episode mismatch")
            self.uncertain = saved.get("uncertain", False)
            self.last = validate_clock(saved["clock"])

    def accept(self, value):
        if self.uncertain:
            raise ValueError("physics outcome uncertain; start a fresh episode")
        clock = validate_clock(value)
        if self.last is not None:
            for key in ("source", "epoch", "origin_tick", "physics_dt_s"):
                if clock[key] != self.last[key]:
                    raise ValueError("simulation clock reset/provenance mismatch: " + key)
            if clock["physics_tick"] > self.last["physics_tick"] and clock["sim_time_s"] <= self.last["sim_time_s"]:
                raise ValueError("physical instant cannot be represented distinctly as seconds")
            if clock["physics_tick"] < self.last["physics_tick"]:
                raise ValueError("simulation clock cannot move backwards")
        elif clock["physics_tick"] != clock["origin_tick"]:
            raise ValueError("first memory observation must establish episode zero")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps({"episode_id": self.episode_id, "clock": clock}, allow_nan=False), encoding="utf-8")
        pending.replace(self.path)
        self.last = clock
        return self.now

    def invalidate(self):
        """A throwing sim.step may have incremented its counter before failing."""
        self.uncertain = True
        if self.last is not None:
            pending = self.path.with_suffix(".tmp")
            pending.write_text(json.dumps({"episode_id": self.episode_id, "clock": self.last, "uncertain": True}, allow_nan=False), encoding="utf-8")
            pending.replace(self.path)

    @property
    def now(self):
        if self.uncertain:
            raise ValueError("physics outcome uncertain; simulation time is unknown")
        if self.last is None:
            raise ValueError("memory has no authoritative episode clock")
        return self.last["sim_time_s"]
