"""Service Definition `decision.prompt`: the sections of the review teacher's developer prompt that follow its base.

Owns the service key, the collect event the sections answer (EVENT, `prompt/sections` of oeh_policy.plugins.EVENTS), the slot
table (each section's name, its place in the prompt, the text around it, whether a composition must fill it) and the
composition check that refuses an ambiguous prompt before start (docs/plugin-protocol.md R1.1, R6.1-R6.4). It holds no
prompt text.

The Consumer is oeh_policy.context.context_controller.initial_prompt: the base prompt (the configuration mode's own prompt
and, under RoboDojo outside mode review, the terminal contract before it; both stay the controller's until mode ownership,
lane G), then render(host, cfg, host.collect(cfg, EVENT, runtime)).

The order is the slot table's: a section's place is its slot's position in SLOTS, declared here, never the registry order of
the row that contributes it nor the order the host's collect returns the answers in (R6.3). Each slot also fixes the text
around its section (`lead` before it, `tail` after it), so the separators are the definition's, not a Provider's. The table
is the chain context_controller.initial_prompt spelled out on the trunk before E6 (ac10d2d83), in its order and with its
separators.

A section Provider (function form, R1.8) is a module that a manifest row lists under `on={EVENT: <function>}`, exporting
PROVIDER_API:
  SLOTS                       the slot names (of SLOTS) it may fill, a tuple without repeats
  <the row's EVENT listener>  (runtime) -> ((slot, text), ...): the sections this runtime's prompt carries, each a slot of
                              its own SLOTS at most once, the text a str without the slot's lead and tail; () for none
plus the row's switch and validator. A module that also exports CLASS_ENTRY mixes the two forms and is refused (R1.8, G5).

Who provides the key: the row holding the frozen contract (decision.prompt.llm_contract) provides SERVICE and is the
default Provider of every slot. A later section row listens on EVENT and declares SLOTS without providing SERVICE (a
service takes one active Provider, R3.2; whether such contributors share a key is the protocol's open question 14).

Before start (check: every section row's validator runs it, and so does render): every listener of EVENT exports
PROVIDER_API, every slot it declares is in the table, no slot is declared by two active rows, and every required slot is
declared by an active row. At render, every answer is a sequence of (slot, text) pairs from its own row's SLOTS, and no
slot is answered twice.

This module imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST).
"""
from __future__ import annotations

from collections import namedtuple
from collections.abc import Sequence

SERVICE = "decision.prompt"
ROW_PREFIX = SERVICE + "."
EVENT = "prompt/sections"  # collect: (runtime) -> ((slot, text), ...)

Slot = namedtuple("Slot", "name lead tail required")
# The declared order, first to last after the base prompt. lead + text + tail is what a filled slot adds; an empty slot adds
# nothing. Required: a composition with no active row declaring the slot is refused (its configuration switch would silently
# lose its text).
SLOTS = (
    Slot("response-timing", "\n\n", "", True),         # llm_contract.response_timing_contract
    Slot("context-reset", "\n\n", "", True),           # llm_contract.reset_contract (reset-policy | stage-reset [+ opt-out])
    Slot("token-controlled-turn", "\n\n", "", True),   # llm_contract.token_controlled_turn_contract
    Slot("q2-experience", "\n", "\n", True),           # llm_contract.reference_section('q2-experience')
    Slot("decision-refs", "\n", "\n", True),           # llm_contract.reference_section('decision-refs')
    Slot("review-judgement", "\n", "\n", True),        # llm_contract.reference_section('review-judgement')
    Slot("review-rescue", "\n", "\n", True),           # llm_contract.reference_section('review-rescue')
    Slot("review-rescue-progress", "\n", "\n", True),  # llm_contract.reference_section('review-rescue-progress')
)
SLOT_NAMES = tuple(slot.name for slot in SLOTS)

PROVIDER_API = ("SLOTS",)  # and the function the row names under `on[EVENT]`
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "PROMPT"  # reserved: this definition takes the function form only


def _check_table():
    if len(set(SLOT_NAMES)) != len(SLOT_NAMES):
        raise ValueError(f"{SERVICE}: a slot name is declared twice in SLOTS")
    for slot in SLOTS:
        if not (isinstance(slot.name, str) and slot.name and isinstance(slot.lead, str) and isinstance(slot.tail, str)
                and type(slot.required) is bool):
            raise ValueError(f"{SERVICE}: malformed slot {slot!r}")


_check_table()


def listeners(host) -> list:
    """Every row that listens on EVENT, in registry order (the host's dispatch order). Manifest data only."""
    return [row for row in host.plugins() if EVENT in row.on]


def check_provider(module, row):
    """Refuse a section row whose module lacks PROVIDER_API or the listener its row names, declares a slot outside the table
    or twice, or also exports the class form (before start, not at the first prompt)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in PROVIDER_API if not hasattr(module, key)]
    listener = row.on[EVENT]
    if not callable(getattr(module, listener, None)):
        missing.append(listener)
    if missing:
        raise ValueError(f"plugin {row.id} listens on {EVENT} but {label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a prompt class ({CLASS_ENTRY}) and the function form; a section Provider "
                         f"exports one form")
    slots = module.SLOTS
    if not isinstance(slots, tuple) or not slots or any(not isinstance(name, str) for name in slots):
        raise ValueError(f"plugin {row.id}: SLOTS is a non-empty tuple of slot names, not {slots!r}")
    unknown = [name for name in slots if name not in SLOT_NAMES]
    if unknown:
        raise ValueError(f"plugin {row.id} declares slots {unknown} that {SERVICE} does not order; its slots are "
                         f"{list(SLOT_NAMES)}")
    if len(set(slots)) != len(slots):
        raise ValueError(f"plugin {row.id} declares a slot twice: {list(slots)}")
    return module


def active(host, cfg) -> list:
    """The section rows active for `cfg` (their switch is on), in the host's dispatch order: the rows whose answers
    host.collect(cfg, EVENT, ...) returns, one answer each, in this order."""
    return [row for row in listeners(host) if host.attr(row, row.enabled)(cfg)]


def owners(host, rows) -> dict:
    """Slot name -> the ids of the rows (active section rows) declaring it, for every slot one of them declares."""
    found = {}
    for row in rows:
        for name in check_provider(host.module(row), row).SLOTS:
            found.setdefault(name, []).append(row.id)
    return found


def check(host, cfg) -> list:
    """Refuse a composition whose prompt would be ambiguous or incomplete: a listener that is no section Provider, a slot
    claimed by two active rows, a required slot no active row fills. Returns the active section rows (active())."""
    rows = active(host, cfg)
    claimed = owners(host, rows)
    for name in SLOT_NAMES:
        ids = claimed.get(name, [])
        if len(ids) > 1:
            raise ValueError(f"{SERVICE}: slot {name} is claimed by {len(ids)} active providers {ids}; a slot takes one "
                             f"active provider")
    missing = [slot.name for slot in SLOTS if slot.required and slot.name not in claimed]
    if missing:
        raise ValueError(f"{SERVICE}: no active provider fills the required slots {missing}")
    return rows


def _pairs(row, answer, declared):
    if not isinstance(answer, Sequence) or isinstance(answer, (str, bytes)):
        raise ValueError(f"plugin {row.id}: {EVENT} answers a sequence of (slot, text) pairs, not {type(answer).__name__}")
    for pair in answer:
        if not (isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) == 2):
            raise ValueError(f"plugin {row.id}: {EVENT} answers (slot, text) pairs, not {pair!r}")
        name, text = pair
        if name not in declared:
            raise ValueError(f"plugin {row.id} answered slot {name!r}, which it does not declare ({list(declared)})")
        if not isinstance(text, str):
            raise ValueError(f"plugin {row.id}: the text of slot {name} is a str, not {type(text).__name__}")
        yield name, text


def render(host, cfg, answers) -> str:
    """The sections after the base prompt: `answers` (host.collect(cfg, EVENT, runtime)) placed by the slot table, each
    filled slot as lead + text + tail, in SLOTS order. Checks the composition first (check)."""
    rows = check(host, cfg)
    answers = list(answers)
    if len(answers) != len(rows):
        raise ValueError(f"{EVENT}: {len(answers)} answers for {len(rows)} active section providers "
                         f"{[row.id for row in rows]}")
    placed = {}
    for row, answer in zip(rows, answers):
        for name, text in _pairs(row, answer, host.module(row).SLOTS):
            if name in placed:
                raise ValueError(f"{SERVICE}: slot {name} answered twice (by {placed[name][0]} and {row.id})")
            placed[name] = (row.id, text)
    return "".join(slot.lead + placed[slot.name][1] + slot.tail for slot in SLOTS if slot.name in placed)
