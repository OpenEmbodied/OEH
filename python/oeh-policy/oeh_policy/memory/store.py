"""Provider of the Service Definition `memory.store` (oeh_policy.memory.store_service), row `memory.store`.

Function form (docs/plugin-protocol.md R1.8): it re-exports the record store (`records`), the action history, the state registry
and the episode memory aggregate unchanged, so a Consumer that asks the host for the service gets the very classes the direct
imports give. The row turns nothing on or off: the runtime builds an EpisodeMemory in the modes that use one whether or not
the row is written. `enabled` only records that a composition names the row.
"""
from .action_history import ActionHistory
from .episode_memory import EpisodeMemory
from .records import RecordStore
from .state_registry import StateRegistry
from .store_service import ACTION_STAGES, DECISION_SCHEMA, MEMORY_FIELDS, SERVICE

__all__ = ["ACTION_STAGES", "DECISION_SCHEMA", "MEMORY_FIELDS", "RecordStore", "ActionHistory", "StateRegistry", "EpisodeMemory",
           "enabled", "validate_config"]


def _row(cfg):
    spec = cfg.get("plugins")
    rows = [row for row in (spec.get("rows", []) if isinstance(spec, dict) else []) if isinstance(row, dict) and row.get("id") == SERVICE]
    return rows[-1] if rows else None


def enabled(cfg) -> bool:
    """The row memory.store (oeh_policy.plugins.registry) is composed: `plugins.composed` names it."""
    spec = cfg.get("plugins")
    return isinstance(spec, dict) and SERVICE in spec.get("composed", ())


def validate_config(cfg):
    """The store has nothing to configure: a row that carries a config is refused rather than ignored."""
    row = _row(cfg)
    if row is not None and row.get("config") not in (None, {}):
        raise ValueError(f"plugin {SERVICE} takes no config: its files live under the episode's own memory directory")
