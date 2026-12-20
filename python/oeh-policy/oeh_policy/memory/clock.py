"""Provider of the Service Definition `memory.clock` (oeh_policy.memory.clock_service), row `memory.clock`.

Function form (docs/plugin-protocol.md R1.8): it re-exports the clock (`memory_time`) and the interval API
(`event_tree_time`) unchanged, so a Consumer that asks the host for the service gets the very objects the direct imports give.
The row turns nothing on or off: the runtime reads the clock whether or not the row is written. `enabled` only records that a
composition names the row.
"""
from .clock_service import CLOCK_SCHEMA, SERVICE, TIME_DOMAIN
from .event_tree_time import begin, finish, interval, leaf_history, source_time
from .memory_time import EpisodeClock, seconds, validate_clock

__all__ = ["CLOCK_SCHEMA", "TIME_DOMAIN", "EpisodeClock", "seconds", "validate_clock", "begin", "finish", "interval",
           "leaf_history", "source_time", "enabled", "validate_config"]


def _row(cfg):
    spec = cfg.get("plugins")
    rows = [row for row in (spec.get("rows", []) if isinstance(spec, dict) else []) if isinstance(row, dict) and row.get("id") == SERVICE]
    return rows[-1] if rows else None


def enabled(cfg) -> bool:
    """The row memory.clock (oeh_policy.plugins.registry) is composed: `plugins.composed` names it."""
    spec = cfg.get("plugins")
    return isinstance(spec, dict) and SERVICE in spec.get("composed", ())


def validate_config(cfg):
    """The clock has nothing to configure: a row that carries a config is refused rather than ignored."""
    row = _row(cfg)
    if row is not None and row.get("config") not in (None, {}):
        raise ValueError(f"plugin {SERVICE} takes no config: its clock is the episode's simulation seconds")
