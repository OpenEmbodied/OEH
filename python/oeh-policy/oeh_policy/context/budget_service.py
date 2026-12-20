"""Service Definition `context.budget`: the episode's model-call budget.

One budget per episode charges the model calls of the review teacher before each call is sent and settles the call once the
provider reports its usage. When the budget is spent the call is refused and the episode stops (TeacherFatal); no fallback
policy runs. Two implementations exist today, and an episode runs at most one of them:

  context.budget.input  oeh_policy.input_budget (F3): the cross-process input reservation ledger, configured by
                        review.teacher.input_context. The Consumer reserves an estimate before each call and settles the
                        reported usage after it.
  context.budget.llm    oeh_policy.llm_budget (F4, not a row yet): the episode's input+output cutoff, configured by
                        review.llm_token_budget. It wraps the transport client.

When a configuration gives both blocks, the LLM cutoff is the budget, as oeh_policy.teacher, context.context_controller and
the stmem semantic channel (memory.stmem_semantic_client, perception.stmem_perception before F7b) have always decided: the
input ledger's `enabled` is off whenever review.llm_token_budget is set.
So a composition has one active Provider of this service (docs/plugin-protocol.md R3.2), and active() refuses two.

This module owns the service key, the exception a Consumer catches (BudgetExhausted; every Provider's exhaustion derives from
it), the locked capability key set a Consumer branches on instead of a Provider's name (R1.7, R2.2), and the registry
functions. It holds no budget and imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST).

The registry: the rows that provide SERVICE in oeh_policy.plugins.registry, named by the last segment of the row id
(`context.budget.<NAME>`), in registry order, read from manifest data. A Provider module is imported when the registry is
asked which budget a configuration runs (active: TeacherBrain asks once per brain) or which Provider owns a configuration
block (owner: contracts.validate_review asks only when the block is given), as Host.check imports every row's module to
call its `enabled`. A Provider module imports nothing heavy at its top level; what it needs for one block it imports
inside the function that needs it (R5.11).

A Provider is the function form of R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and PROVIDER_API:
  NAME            the budget's name; the row is `context.budget.<NAME>`
  CAPABILITIES    the complete locked key set CAPABILITY_KEYS, fixed values
  ledger(path, cfg) -> the episode's ledger, kept in the file `path`, configured from the validated policy configuration
                  `cfg` (the Provider reads its own block). With `wraps_client` false the ledger is what the Consumer calls:
                  reserve(channel, estimated_input) -> request id, before the call (raising a BudgetExhausted when the
                  call does not fit), and settle(request_id, usage) after it.
  validate_block(review, teacher, capable) -> None: validates and normalizes, in place, the block CAPABILITIES["config_key"]
                  names, where oeh_policy.contracts.validate_review reaches that block. `review` is the review block being
                  validated, `teacher` its teacher block merged with the defaults, `capable` the teacher transport's
                  capabilities (decision.transport). The error texts are the ones contracts.py raised before the move.
A Provider whose `wraps_client` is true exports WRAP as well:
  wrap(client, ledger, channel, prompt, tool=None) -> the client the Consumer calls instead of the transport client; it
                  charges every attempt itself and raises a BudgetExhausted when the cutoff is reached.
A module that also exports CLASS_ENTRY (a budget class) mixes the two forms and is refused (R1.8, G5).
"""
from __future__ import annotations

from collections.abc import Mapping

SERVICE = "context.budget"
ROW_PREFIX = SERVICE + "."


class BudgetExhausted(Exception):
    """The episode's budget refuses a model call, or stops the calls in flight: the episode stops and no fallback runs.
    Every Provider's exhaustion derives from it, so a Consumer catches this class, never a Provider's."""


# Locked key set. Where each came from: the literal or the branch in oeh_policy.teacher / contracts that it replaces.
CAPABILITY_KEYS = (
    "config_key",    # str: the dotted flat key of the block that configures this budget, the block validate_block checks
                     # (contracts.validate_review: `if "input_context" in teacher`)
    "ledger_file",   # str: the ledger's file name in the attempt's output directory (teacher.py: "input-budget.json")
    "wraps_client",  # bool: false, the Consumer reserves and settles around each call through the ledger; true, wrap()
                     # charges the calls inside the client (teacher.py: BudgetedClient, the llm_token_budget branch)
)
STRING_CAPABILITIES = ("config_key", "ledger_file")
BOOLEAN_CAPABILITIES = ("wraps_client",)

PROVIDER_API = ("NAME", "CAPABILITIES", "ledger", "validate_block")
WRAP = "wrap"  # required exactly when `wraps_client` is true
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "BUDGET"  # reserved: this definition takes the function form only


def check_capabilities(name, caps):
    """Refuse a budget's capabilities that are not the complete locked key set with values of the right kind."""
    if not isinstance(caps, Mapping) or set(caps) != set(CAPABILITY_KEYS):
        got = set(caps) if isinstance(caps, Mapping) else set()
        raise ValueError(f"budget {name}: CAPABILITIES must be exactly {list(CAPABILITY_KEYS)} "
                         f"(missing {sorted(set(CAPABILITY_KEYS) - got)}, unknown {sorted(got - set(CAPABILITY_KEYS))})")
    for key in STRING_CAPABILITIES:
        if not isinstance(caps[key], str) or not caps[key]:
            raise ValueError(f"budget {name}: capability {key} must name something")
    wrong = [key for key in BOOLEAN_CAPABILITIES if type(caps[key]) is not bool]
    if wrong:
        raise ValueError(f"budget {name}: capabilities {wrong} must be booleans")
    return caps


def check_provider(module, name=None):
    """Refuse a Provider module that lacks part of the locked API, names another budget than its row, declares
    capabilities outside the locked set, wraps the client without WRAP (or exports WRAP without wrapping), or also exports
    the class form (before start, not at the first call)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a budget class ({CLASS_ENTRY}) and the function form; a budget module "
                         f"exports one form")
    if name is not None and module.NAME != name:
        raise ValueError(f"{label} is the budget {module.NAME!r}, but its row is {ROW_PREFIX}{name}")
    caps = check_capabilities(module.NAME, module.CAPABILITIES)
    if caps["wraps_client"] != hasattr(module, WRAP):
        raise ValueError(f"{label}: a budget exports {WRAP} exactly when its capability wraps_client is true")
    return module


def registered(host) -> dict:
    """Budget name -> manifest of every row that provides SERVICE, in registry order. Manifest data only: nothing is
    imported."""
    found = {}
    for row in host.providers(SERVICE):
        name = row.id[len(ROW_PREFIX):] if row.id.startswith(ROW_PREFIX) else ""
        if not name or "." in name:
            raise ValueError(f"{row.id} provides {SERVICE}: its row id must be {ROW_PREFIX}<budget>")
        found[name] = row
    return found


def provider(host, name):
    """The checked Provider module of the budget `name`, or None when no row registers it."""
    row = registered(host).get(name)
    return None if row is None else check_provider(host.module(row), name)


def active(host, cfg):
    """The checked Provider module of the budget the configuration runs (its `enabled(cfg)` is true), or None. Imports this
    service's Provider modules only. Two at once break R3.2 and are refused, as Host.check refuses them at validation."""
    found = [module for module in (provider(host, name) for name in registered(host)) if module.enabled(cfg)]
    if len(found) > 1:
        raise ValueError(f"service {SERVICE} has {len(found)} active providers "
                         f"{[ROW_PREFIX + module.NAME for module in found]}; a service takes one active provider (R3.2)")
    return found[0] if found else None


def owner(host, key):
    """The checked Provider module whose block is the flat key `key` (its capability config_key): the one that validates
    that block. LookupError when no row owns it, which only a registry without that row reaches."""
    found = [module for module in (provider(host, name) for name in registered(host))
             if module.CAPABILITIES["config_key"] == key]
    if not found:
        raise LookupError(f"no {SERVICE} provider owns {key}: the registry has no row for it")
    if len(found) > 1:
        raise ValueError(f"{key} is owned by {len(found)} {SERVICE} providers "
                         f"{[ROW_PREFIX + module.NAME for module in found]}; a block has one owner")
    return found[0]
