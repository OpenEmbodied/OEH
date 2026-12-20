"""Service Definition `context.estimate`: the estimate of one model call's input tokens, made before the call is sent.

The estimate is a local proxy, never billing: what a call cost is what the provider reports afterwards. Two Consumers estimate
the review teacher's calls today, and both do it while an episode budget (context.budget) is active, which is why the estimate
is a service of its own and not a Provider of context.budget: a service takes one active Provider (docs/plugin-protocol.md
R3.2; coordinator ruling 2026-11-12):

  oeh_policy.teacher.TeacherBrain        when review.teacher.input_context is given, it estimates every call, emits the
                                         estimate (event teacher_input_attribution) and, when the input ledger
                                         (context.budget.input) runs, reserves it before the call
  oeh_policy.llm_budget.BudgetedClient   the LLM cutoff (context.budget.llm) reserves every attempt by the estimate, made with
                                         the default settings (validate({})) whatever the configuration gives

One estimate exists today, `context.estimate.o200k` (F5), module oeh_policy.context.input_context (oeh_policy.input_context is
the same module object, a compatibility alias): the o200k_base token counts of the prompt, the tool schema and the request's
input (base64 images left out and estimated by 32-pixel patches), times tokenizer_multiplier, plus provider_reserve. It is the
default estimate (DEFAULT), and every Consumer estimates with the default (default(host)): neither Consumer has a configuration
of its own to choose an estimate by (BudgetedClient is handed none; TeacherBrain reads only its teacher block), and none chose
one before. Choosing an estimate by configuration needs a second Provider and a way to hand the choice to both Consumers (a
definition change). Which rows are active is the host's to check (R3.2, Host.check) and to report (snapshot).

A transport that keeps the conversation itself is sent only the new input of each call, so both Consumers add a proxy of the
history the provider retains to the estimate, and count each reply into that proxy as the provider keeps it. keeps_thread(host,
body) tells them, from the decision.transport capability `thread_history` of the request body's own `transport` field, where
each of them tested `body.get("transport") == "codex_app_server"` before (the same truth values). Each Consumer keeps its own
count of that history, as before (TeacherBrain._input_history_tokens, BudgetedClient.history_proxy).

This module owns the service key, the default estimate (DEFAULT), the API a Provider exports and the registry functions. It holds
no estimator. It imports nothing of the package but decision.transport's definition (L5, for keeps_thread); a Consumer passes
the host (oeh_policy.plugins.HOST).

The registry: the rows that provide SERVICE in oeh_policy.plugins.registry, named by the last segment of the row id
(`context.estimate.<NAME>`), in registry order, read from manifest data. A Provider module is imported when the registry is
asked for an estimate (default: TeacherBrain and BudgetedClient before each estimated call; the input ledger's validate_block
for the block's validator), as Host.check imports every row's module to call its `enabled`.

A Provider is the function form of R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and PROVIDER_API:
  NAME            the estimate's name; the row is `context.estimate.<NAME>`
  validate(block) -> settings: the block review.teacher.input_context checked and completed with the defaults, as a new dict;
                  validate({}) gives the default settings. ValueError for a block it refuses (the texts contracts.py and
                  input_budget.validate_block have always raised).
  input_estimate(body, prompt, tool, settings) -> {"estimated_input": int, "parts": {"prompt", "tool_schema", "current_input",
                  "images_estimate"}, "method": str}: the estimate of the call whose request body is `body`, sent with the
                  instructions `prompt` and the tool (schema) `tool`. It reads settings["tokenizer_multiplier"] and
                  settings["provider_reserve"] only, so a Consumer may pass settings of its own block. It raises when the
                  estimate cannot be made (no tokenizer); TeacherBrain turns that into TeacherFatal input_estimator_unavailable.
  text_tokens(value) -> int: the proxy tokenizer's count of a string, or of the compact JSON of any other value
A module that also exports CLASS_ENTRY (an estimator class) mixes the two forms and is refused (R1.8, G5).
"""
from __future__ import annotations

from ..decision import transport_service as transport

SERVICE = "context.estimate"
ROW_PREFIX = SERVICE + "."
# The estimate every Consumer makes (default()). It is a row (context.estimate.o200k), so its Provider makes those estimates;
# only a registry without that row gets LookupError.
DEFAULT = "o200k"

PROVIDER_API = ("NAME", "validate", "input_estimate", "text_tokens")
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "ESTIMATOR"  # reserved: this definition takes the function form only


def check_provider(module, name=None):
    """Refuse a Provider module that lacks part of the locked API, names another estimate than its row, or also exports the
    class form (before start, not at the first call)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both an estimator class ({CLASS_ENTRY}) and the function form; an estimate "
                         f"module exports one form")
    if name is not None and module.NAME != name:
        raise ValueError(f"{label} is the estimate {module.NAME!r}, but its row is {ROW_PREFIX}{name}")
    return module


def registered(host) -> dict:
    """Estimate name -> manifest of every row that provides SERVICE, in registry order. Manifest data only: nothing is
    imported."""
    found = {}
    for row in host.providers(SERVICE):
        name = row.id[len(ROW_PREFIX):] if row.id.startswith(ROW_PREFIX) else ""
        if not name or "." in name:
            raise ValueError(f"{row.id} provides {SERVICE}: its row id must be {ROW_PREFIX}<estimate>")
        found[name] = row
    return found


def provider(host, name):
    """The checked Provider module of the estimate `name`, or None when no row registers it."""
    row = registered(host).get(name)
    return None if row is None else check_provider(host.module(row), name)


def default(host):
    """The checked Provider module of the default estimate (DEFAULT), the one every Consumer estimates with. LookupError when
    the registry has no row for it."""
    module = provider(host, DEFAULT)
    if module is None:
        raise LookupError(f"no {SERVICE} provider {ROW_PREFIX}{DEFAULT}: the registry has no row for the default estimate")
    return module


def keeps_thread(host, body) -> bool:
    """Whether the transport that built the request body `body` keeps the conversation (decision.transport capability
    thread_history): the body then carries only the call's new input, the provider retains the earlier ones (the Codex
    app-server: the raw agent JSON of each reply), and an estimate of the call adds a proxy of that history. Read from the
    body's own `transport` field, where the name test it replaces (`== "codex_app_server"`) read it: a Responses body carries
    none (the default transport keeps no thread), and a name the registry does not have keeps none."""
    name = body.get("transport")
    return isinstance(name, str) and transport.capabilities(host, name)["thread_history"]
