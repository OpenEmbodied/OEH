"""Service Definition `scene.geometry_query` (L3): the cached public geometry query a decision may make of perception.

`query_geometry` is planner mode's read-only CPU tool. For one to four ORIGINAL RGB pixels on named public cameras it returns
the predicted surface point under each pixel from the cached depth of the current observation, with its local spread and its
projection into the other cameras: no model call, no motion, no memory write. The flat key `review.query_geometry` (true)
offers it. Before D11, context (L6) imported the Provider module in three places, each inside a function: the R1.4 findings
"L6 imports an L3 module that is not a Service Definition" of the module graph (A6, #158). The Consumers now import this
definition and reach the Provider through the host.

This module owns the service key, the row of its Provider, the API a Provider exports and the registry functions. It holds
no geometry and imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST).

The Consumers (L6):
  oeh_policy.context.action_contract._runtime_tool
      the tool: when the Provider's switch is on, the action variant its query_schema() returns, appended to the action
      choices of review-stmem and planner (validate_config admits the switch in planner only)
  oeh_policy.context.context_controller._initial_prompt
      the prompt: when the switch is on, the geometry section of oeh_policy.llm_contract in planner's prompt. The wording is
      that Consumer's (docs/plugin-protocol.md R1.7)
  oeh_policy.context.action_executor.dispatch
      the call: an action of kind query_geometry goes to the Provider's query_geometry(runtime, value, packet, binding), which
      refuses by itself when the switch is off
Each takes the Provider where it imported the module before, inside the same function, so the Provider module is imported
at the same moments. Package-root modules still import it directly (no layer, so no R1.4 finding; they move with lane G):
contracts.validate_config (validate_config, at its place among the review validators) and
stmem_runtime.SpatialWorkerClient (enabled, GeometryStore: the cache the worker's frames publish into).

A Provider is the function form (R1.8): a module exporting LIFECYCLE and PROVIDER_API,
  enabled(cfg) -> bool        the switch: the configuration offers the query. The row's switch too, so it answers every
                              configuration (an absent or malformed review block is off)
  validate_config(cfg)        the flat key's check, where contracts.validate_config runs it (its error texts are the
                              configuration's contract); with the switch on it also refuses a registry whose row breaks this
                              definition
  validate_row(cfg)           the row's validator (oeh_policy.plugins.registry): a composition that names the row while the
                              switch is off, or disables it while the switch is on, is refused before start. No row, nothing
                              checked
  query_schema() -> dict      the JSON schema of the query action (model-visible bytes)
  query_geometry(runtime, value, packet, binding) -> reply
                              coroutine: the query of one decision request; refuses (ValueError) a malformed action, a switch
                              that is off and a request or observation that is not current, and answers `unavailable` or
                              `stale` when the cache cannot serve it
A module that also exports CLASS_ENTRY mixes the two forms and is refused (R1.8, G5).

The registry: the rows that provide SERVICE in oeh_policy.plugins.registry, read from manifest data. One exists, ROW (module
perception.public_geometry_query); default(host) is its checked module and offered(host, cfg) that module when its switch is on.
"""
from __future__ import annotations

SERVICE = "scene.geometry_query"
ROW = "perception.public_geometry_query"  # the default (and only) Provider: cached public predictions, not truth

PROVIDER_API = ("query_schema", "query_geometry")
LIFECYCLE = ("enabled", "validate_config", "validate_row")
CLASS_ENTRY = "GEOMETRY_QUERY"  # reserved: this definition takes the function form only


def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API or also exports the class form (before start, not at the
    first query)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a geometry query class ({CLASS_ENTRY}) and the function form; a geometry "
                         f"query module exports one form")
    return module


def registered(host) -> list:
    """The manifests of every row that provides SERVICE, in registry order. Manifest data only: nothing is imported."""
    return list(host.providers(SERVICE))


def default(host):
    """The checked Provider module of the row ROW, active or not (a Consumer asks it whether the query is offered, and its
    query_geometry refuses by itself when it is not). LookupError when the registry has no such row."""
    for row in registered(host):
        if row.id == ROW:
            return check_provider(host.module(row))
    raise LookupError(f"no {SERVICE} provider {ROW}: the registry has no row for the geometry query")


def offered(host, cfg):
    """The checked Provider module when the configuration `cfg` offers the query (its enabled(cfg)), else None."""
    module = default(host)
    return module if module.enabled(cfg) else None
