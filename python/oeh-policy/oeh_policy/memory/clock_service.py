"""Service Definition `memory.clock`: the one semantic clock of episode memory (finite episode-relative simulation seconds).

Owns the service key, the vocabulary every Consumer and Provider shares (the time domain and clock schema strings) and the
locked set of names a Provider module exports. It holds no implementation: `memory.memory_time` (clocks, `seconds`) and
`memory.event_tree_time` (intervals, bounded history reads) implement it, behind the Provider module `memory.clock`.

A Provider is the function form of docs/plugin-protocol.md R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and
every name of CLOCK_API.
"""
SERVICE = "memory.clock"

TIME_DOMAIN = "episode_simulation_seconds"
CLOCK_SCHEMA = "oeh.simulation-clock.v1"

# Locked key set: what a Provider of this service exports, split by the module that implements it today.
CLOCK_API = ("TIME_DOMAIN", "CLOCK_SCHEMA", "seconds", "validate_clock", "EpisodeClock")
INTERVAL_API = ("source_time", "interval", "begin", "finish", "leaf_history")
PROVIDER_API = CLOCK_API + INTERVAL_API
LIFECYCLE = ("enabled", "validate_config")


def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API (before start, not at the first call)."""
    missing = [name for name in LIFECYCLE + PROVIDER_API if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{getattr(module, '__name__', module)} does not provide {SERVICE}: missing {missing}")
    if module.TIME_DOMAIN != TIME_DOMAIN or module.CLOCK_SCHEMA != CLOCK_SCHEMA:
        raise ValueError(f"{getattr(module, '__name__', module)} disagrees with {SERVICE} on the time domain or clock schema")
    return module
