"""Service Definition `decision.transport`: how the review teacher's conversation reaches a model.

Owns the service key, the transport vocabulary (the reasoning-effort scales, the credential field each transport reads) and
the locked capability key set a Consumer branches on instead of a transport's name (docs/plugin-protocol.md R1.7, R2.2,
R13.3). It holds no transport.

The registry: the transports are the rows that provide SERVICE in oeh_policy.plugins.registry, named by the last segment of
the row id (`decision.transport.<name>`), read from manifest data alone, in registry order. A row's Provider module is
imported only when that transport is looked up (R5.11). Every transport is a row (E1-E5 moved each into a Provider module);
there is no fallback table and no fallback branch: a name the registry does not have reads as UNKNOWN for validation, which
then refuses it, and is built as DEFAULT by oeh_policy.teacher (dispatched()), as it always was.

The transport tables oeh_policy.contracts and oeh_policy.teacher used to spell out (TEACHER_APIS, PAID_TEACHER_APIS,
TEACHER_CREDENTIALS, CLAUDE_APIS, BRAIN_CHANNEL_APIS, TEACHER_BASE_URLS, TEACHER_METHODS) keep their names there and are
computed from the registry on access (TABLES); their values are the ones the modules held before.

A Provider is the function form of R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and PROVIDER_API:
  NAME            the transport's name, `review.teacher.api` (the row is `decision.transport.<NAME>`)
  CAPABILITIES    the complete locked key set CAPABILITY_KEYS, fixed values
  client(cfg, runtime, prompt, tool) -> the transport client TeacherBrain calls (`create`, `close` ...); `prompt` and `tool`
                  are zero-argument callables returning the runtime's prompt and tool, called only by a transport that needs them
  conversation(cfg, episode_id, prompt, tool, views) -> the transport's conversation (the request body the model sees)
The stateful objects are what those two return. A module that also exports CLASS_ENTRY (a transport class) mixes the two
forms and is refused (R1.8, G5).

This module imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST) to the registry functions.
"""
from __future__ import annotations

from collections.abc import Mapping

SERVICE = "decision.transport"
ROW_PREFIX = SERVICE + "."
# The transport of a teacher block that names none (contracts.TEACHER_DEFAULTS["api"]), and the one make_client and
# make_conversation build for a name the registry does not have, as they always did (dispatched()). It is a row
# (decision.transport.openai_responses, E2), so its Provider builds those.
DEFAULT = "openai_responses"

# The reasoning_effort values a transport accepts, by its effort scale (contracts.EFFORTS, contracts.ANTHROPIC_EFFORTS).
EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}
ANTHROPIC_EFFORTS = {"low", "medium", "high", "xhigh", "max"}  # output_config.effort with adaptive thinking
EFFORT_SCALES = {"openai": EFFORTS, "anthropic": ANTHROPIC_EFFORTS}

# Locked key set. Where each came from: the table or the inline name test in contracts.validate_review / teacher.py.
CAPABILITY_KEYS = (
    "method",                 # str: `method` of the transport's model_call rows (teacher.TEACHER_METHODS)
    "credential",             # str: the review.teacher key naming where its credentials live, a path never the credentials
                              # (contracts.TEACHER_CREDENTIALS)
    "default_base_url",       # str | None: review.teacher.base_url when none is given; None keeps TEACHER_DEFAULTS'
                              # (contracts.TEACHER_BASE_URLS)
    "requires_base_url",      # bool: review.teacher.base_url must be given (`api == "openai_chat"`)
    "effort_scale",           # "openai" | "anthropic": the key of EFFORT_SCALES (contracts.CLAUDE_APIS)
    "billed_per_token",       # bool: usage rows carry a list-price estimate, so prices_usd_per_million is required
                              # (contracts.PAID_TEACHER_APIS)
    "brain_channel",          # bool: review.teacher.channel brain implements it (contracts.BRAIN_CHANNEL_APIS)
    "token_budget",           # bool: an episode llm_token_budget can monitor it (`api in {codex_app_server, openai_responses}`)
    "bounded_input",          # bool: review.teacher.input_context can bound its input (the same set)
    "exact_replay_retry",     # bool: under input_context it may retry, max_attempts > 1 (`api == "codex_app_server"`)
    "pending_image_packets",  # bool: review.teacher.pending_image_packets applies (`api == "codex_app_server"`)
    "unbounded_timeout",      # bool: review.teacher.request_timeout_s may be null (`api == "codex_app_server"`)
    "prestart",               # bool: the runtime may hand the brain a client started before the prompt existed; the brain
                              # gives it the prompt (teacher.py, TeacherBrain.__init__)
    "thread_history",         # bool: the provider keeps the conversation: a bounded-context reset needs the client's
                              # reset_context (teacher.py, TeacherBrain._decide)
)
BOOLEAN_CAPABILITIES = tuple(key for key in CAPABILITY_KEYS
                             if key not in {"method", "credential", "default_base_url", "effort_scale"})

PROVIDER_API = ("NAME", "CAPABILITIES", "client", "conversation")
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "TRANSPORT"  # reserved: this definition takes the function form only


# What validation reads for a name no transport has, before it refuses the name: nothing is allowed, nothing is defaulted.
UNKNOWN = {**{key: False for key in BOOLEAN_CAPABILITIES}, "method": None, "credential": None, "default_base_url": None,
           "effort_scale": None}


def check_capabilities(name, caps):
    """Refuse a transport's capabilities that are not the complete locked key set with values of the right kind."""
    if not isinstance(caps, Mapping) or set(caps) != set(CAPABILITY_KEYS):
        got = set(caps) if isinstance(caps, Mapping) else set()
        raise ValueError(f"transport {name}: CAPABILITIES must be exactly {list(CAPABILITY_KEYS)} "
                         f"(missing {sorted(set(CAPABILITY_KEYS) - got)}, unknown {sorted(got - set(CAPABILITY_KEYS))})")
    for key in ("method", "credential"):
        if not isinstance(caps[key], str) or not caps[key]:
            raise ValueError(f"transport {name}: capability {key} must name something")
    if caps["default_base_url"] is not None and (not isinstance(caps["default_base_url"], str) or not caps["default_base_url"]):
        raise ValueError(f"transport {name}: capability default_base_url is a URL or None")
    if caps["effort_scale"] not in EFFORT_SCALES:
        raise ValueError(f"transport {name}: capability effort_scale must be one of {sorted(EFFORT_SCALES)}")
    wrong = [key for key in BOOLEAN_CAPABILITIES if type(caps[key]) is not bool]
    if wrong:
        raise ValueError(f"transport {name}: capabilities {wrong} must be booleans")
    return caps


def check_provider(module, name=None):
    """Refuse a Provider module that lacks part of the locked API, names another transport than its row, declares
    capabilities outside the locked set, or also exports the class form (before start, not at the first call)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a transport class ({CLASS_ENTRY}) and the function form; a transport module "
                         f"exports one form")
    if name is not None and module.NAME != name:
        raise ValueError(f"{label} is the transport {module.NAME!r}, but its row is {ROW_PREFIX}{name}")
    check_capabilities(module.NAME, module.CAPABILITIES)
    return module


def registered(host) -> dict:
    """Transport name -> manifest of every row that provides SERVICE, in registry order. Manifest data only: nothing is
    imported."""
    found = {}
    for row in host.providers(SERVICE):
        name = row.id[len(ROW_PREFIX):] if row.id.startswith(ROW_PREFIX) else ""
        if not name or "." in name:
            raise ValueError(f"{row.id} provides {SERVICE}: its row id must be {ROW_PREFIX}<transport>")
        found[name] = row
    return found


def names(host) -> tuple:
    """Every transport: the rows', in registry order."""
    return tuple(registered(host))


def provider(host, api):
    """The checked Provider module of the transport `api` when a row registers it; None for a name the registry does not
    have."""
    if not isinstance(api, str):
        return None
    row = registered(host).get(api)
    return None if row is None else check_provider(host.module(row), api)


def capabilities(host, api) -> dict:
    """The capabilities of the transport `api` (a copy): its Provider's, or UNKNOWN for a name the registry does not have.
    A name that is no string is looked up as the old tables looked it up (an unhashable one raises TypeError)."""
    module = provider(host, api)
    if module is not None:
        return dict(module.CAPABILITIES)
    registered(host).get(api)  # a dict lookup, as the old tables' was: an unhashable name raises the same TypeError
    return dict(UNKNOWN)


def having(host, key) -> list:
    """The transports whose capability `key` is true, in registry order."""
    if key not in BOOLEAN_CAPABILITIES:
        raise KeyError(key)
    return [name for name in names(host) if capabilities(host, name)[key]]


def dispatched(host, api) -> str:
    """The transport make_client and make_conversation build for `api`: itself when the registry has it, else DEFAULT."""
    return api if isinstance(api, str) and api in names(host) else DEFAULT


def method(host, api) -> str:
    """`method` of a model_call row for the teacher block's `api` (DEFAULT's for a name the registry does not have)."""
    return capabilities(host, dispatched(host, api))["method"]


def _by(key, keep=lambda value: value):
    def table(host):
        return {name: capabilities(host, name)[key] for name in names(host) if keep(capabilities(host, name)[key])}
    return table


# The old tables, by their names in the module that held them; each value equals what that module held.
TABLES = {
    "TEACHER_APIS": lambda host: set(names(host)),                                         # contracts
    "PAID_TEACHER_APIS": lambda host: set(having(host, "billed_per_token")),               # contracts
    "TEACHER_CREDENTIALS": _by("credential"),                                              # contracts
    "CLAUDE_APIS": lambda host: set(_by("effort_scale", lambda scale: scale == "anthropic")(host)),  # contracts
    "BRAIN_CHANNEL_APIS": lambda host: set(having(host, "brain_channel")),                 # contracts
    "TEACHER_BASE_URLS": _by("default_base_url", lambda url: url is not None),             # contracts
    "TEACHER_METHODS": lambda host: {name: capabilities(host, name)["method"]              # teacher: every transport but
                                     for name in names(host) if name != DEFAULT},          # the default
}
CONTRACTS_TABLES = ("TEACHER_APIS", "PAID_TEACHER_APIS", "TEACHER_CREDENTIALS", "CLAUDE_APIS", "BRAIN_CHANNEL_APIS",
                    "TEACHER_BASE_URLS")
TEACHER_TABLES = ("TEACHER_METHODS",)


def table(host, name):
    """One old table, computed from the registry now."""
    return TABLES[name](host)
