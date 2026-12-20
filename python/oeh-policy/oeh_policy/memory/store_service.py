"""Service Definition `memory.store`: append-only, copy-isolated episode records and the non-spatial memory built on them.

Owns the service key, the vocabulary every Consumer and Provider shares (the action-history stages, the decision-snapshot schema
string, the packet fields the state registry leaves out) and the locked set of names a Provider module exports. It holds no
implementation: `memory.records` (RecordStore), `memory.action_history`, `memory.state_registry` and `memory.episode_memory`
implement it, behind the Provider module `memory.store`.

A Provider is the function form of docs/plugin-protocol.md R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and
every name of PROVIDER_API.
"""
SERVICE = "memory.store"

# Expert candidates, admitted actions and actual receipts are distinct evidence.
ACTION_STAGES = frozenset({"candidate", "admitted", "receipt", "interrupted", "operation"})
DECISION_SCHEMA = "oeh.memory.decision.v1"
# Packet fields a decision snapshot does not copy: Context owns their model-visible projection.
MEMORY_FIELDS = frozenset({"spatial_context", "semantic_context", "state_context", "images", "scene_frame"})

# Locked key set: what a Provider of this service exports.
STORE_API = ("RecordStore", "ActionHistory", "StateRegistry", "EpisodeMemory")
VOCABULARY = ("ACTION_STAGES", "DECISION_SCHEMA", "MEMORY_FIELDS")
PROVIDER_API = VOCABULARY + STORE_API
LIFECYCLE = ("enabled", "validate_config")


def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API (before start, not at the first call)."""
    missing = [name for name in LIFECYCLE + PROVIDER_API if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{getattr(module, '__name__', module)} does not provide {SERVICE}: missing {missing}")
    if (module.ACTION_STAGES, module.DECISION_SCHEMA, module.MEMORY_FIELDS) != (ACTION_STAGES, DECISION_SCHEMA, MEMORY_FIELDS):
        raise ValueError(f"{getattr(module, '__name__', module)} disagrees with {SERVICE} on its vocabulary")
    return module
