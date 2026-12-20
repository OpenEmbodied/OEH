"""Service Definition `tool.schema`: the review teacher's tool, the function the primary LLM answers with (its name,
description and parameter JSON Schema), built by a waterfall of steps.

Owns the service key, the waterfall event the steps answer (EVENT, `tool/schema` of oeh_policy.plugins.EVENTS), the step
table (each step's name, its place in the pipe, whether a composition must fill it) and the composition check that refuses an
ambiguous tool before start (docs/plugin-protocol.md R1.1, R6.1-R6.4). It holds no schema.

The Consumer is oeh_policy.context.action_contract.runtime_tool: run(host, cfg, runtime).

The order is the step table's: a step's place is its position in STEPS, declared here, never the registry order of the row
that fills it (R6.3). run() calls each active step row's listener itself, in STEPS order; the host's own waterfall
(host.waterfall, registry order) is not this service's dispatch. The value starts as None: the first step makes the tool,
and each later step receives the tool the step before it returned and returns the tool (changed in place, as the decorators
do, or anew). The table is the chain context.action_contract.runtime_tool spelled out on the trunk before E7 (c03ed44c7):
the configuration mode's tool (action_contract._runtime_tool: review.tool_spec and, under review-stmem and planner, what the
mode adds, the planner's decorate_tool among it; its branches on the configuration mode stay there until lane G, R9.2),
then the flywheel decision references, the review judgement and the rescue cell (whose decorator calls review_progress's
itself: decision.cell, lane G / L4).

A step Provider (function form, R1.8) is a module that a manifest row lists under `on={EVENT: <function>}`, exporting
PROVIDER_API:
  STEP                        the name (of STEPS) of the one step it fills
  <the row's EVENT listener>  (tool, runtime) -> tool: the tool after this step; the first step's tool argument is None
plus the row's switch and validator. A module that also exports CLASS_ENTRY mixes the two forms and is refused (R1.8, G5).

Who provides the key: the row of the first step (tool.schema.review, the configuration mode's tool) provides SERVICE. The
other step rows listen on EVENT and declare STEP without providing SERVICE (a service takes one active Provider, R3.2;
whether such contributors share a key is the protocol's open question 14), as decision.prompt's later section rows do.

Before start (check: every step row's validator runs it, and so does run): EVENT dispatches by waterfall in the host's event
table, every listener of EVENT exports PROVIDER_API and declares a step of the table, no step is declared by two active rows,
and every required step is declared by an active row. At run every step returns a dict.

This module imports nothing of the package; a Consumer passes the host (oeh_policy.plugins.HOST).
"""
from __future__ import annotations

from collections import namedtuple

SERVICE = "tool.schema"
ROW_PREFIX = SERVICE + "."
EVENT = "tool/schema"  # waterfall: (tool, runtime) -> tool
MODE = "waterfall"  # EVENT's dispatch mode in the host's event table (oeh_plugins.WATERFALL)

Step = namedtuple("Step", "name required")
# The declared order, first to last. Required: a composition with no active row declaring the step is refused (its
# configuration switch would silently lose its part of the tool). The first step makes the tool, so it is required.
STEPS = (
    Step("review", True),            # context.action_contract._runtime_tool: the configuration mode's tool
    Step("decision-refs", True),     # flywheel_refs.decorate_tool, under review.decision_refs
    Step("review-judgement", True),  # review_judgement.decorate_tool, under review.judgement
    Step("review-rescue", True),     # review_rescue_cell.decorate_tool(tool, cfg), under review.rescue_cell
    Step("general-neutral", True),   # general.profile.neutral, under review.profile general
)
STEP_NAMES = tuple(step.name for step in STEPS)

PROVIDER_API = ("STEP",)  # and the function the row names under `on[EVENT]`
LIFECYCLE = ("enabled", "validate_config")
CLASS_ENTRY = "TOOL"  # reserved: this definition takes the function form only


def _check_table():
    if len(set(STEP_NAMES)) != len(STEP_NAMES):
        raise ValueError(f"{SERVICE}: a step name is declared twice in STEPS")
    for step in STEPS:
        if not (isinstance(step.name, str) and step.name and type(step.required) is bool):
            raise ValueError(f"{SERVICE}: malformed step {step!r}")
    if not STEPS or not STEPS[0].required:
        raise ValueError(f"{SERVICE}: the first step makes the tool and is required")


_check_table()


def listeners(host) -> list:
    """Every row that listens on EVENT, in registry order. Manifest data only."""
    return [row for row in host.plugins() if EVENT in row.on]


def check_provider(module, row):
    """Refuse a step row whose module lacks PROVIDER_API or the listener its row names, declares a step outside the table,
    or also exports the class form (before start, not at the first tool)."""
    label = getattr(module, "__name__", module)
    missing = [key for key in PROVIDER_API if not hasattr(module, key)]
    listener = row.on[EVENT]
    if not callable(getattr(module, listener, None)):
        missing.append(listener)
    if missing:
        raise ValueError(f"plugin {row.id} listens on {EVENT} but {label} does not provide {SERVICE}: missing {missing}")
    if hasattr(module, CLASS_ENTRY):
        raise ValueError(f"{label} exports both a tool class ({CLASS_ENTRY}) and the function form; a step Provider exports "
                         f"one form")
    step = module.STEP
    if not isinstance(step, str):
        raise ValueError(f"plugin {row.id}: STEP is one step name, not {step!r}")
    if step not in STEP_NAMES:
        raise ValueError(f"plugin {row.id} declares step {step!r}, which {SERVICE} does not order; its steps are "
                         f"{list(STEP_NAMES)}")
    return module


def active(host, cfg) -> list:
    """The step rows active for `cfg` (their switch is on), in registry order."""
    return [row for row in listeners(host) if host.attr(row, row.enabled)(cfg)]


def owners(host, rows) -> dict:
    """Step name -> the ids of the rows (active step rows) declaring it, for every step one of them declares."""
    found = {}
    for row in rows:
        found.setdefault(check_provider(host.module(row), row).STEP, []).append(row.id)
    return found


def check(host, cfg) -> list:
    """Refuse a composition whose tool would be ambiguous or incomplete: an event that is no waterfall, a listener that is no
    step Provider, a step claimed by two active rows, a required step no active row fills. Returns [(step, row)] for the
    active step rows, in STEPS order: the pipe run() goes through."""
    mode = host.events.get(EVENT)
    if mode != MODE:
        raise ValueError(f"{SERVICE}: {EVENT} dispatches by {mode}, not {MODE}")
    rows = active(host, cfg)
    claimed = owners(host, rows)
    for name in STEP_NAMES:
        ids = claimed.get(name, [])
        if len(ids) > 1:
            raise ValueError(f"{SERVICE}: step {name} is claimed by {len(ids)} active providers {ids}; a step takes one "
                             f"active provider")
    missing = [step.name for step in STEPS if step.required and step.name not in claimed]
    if missing:
        raise ValueError(f"{SERVICE}: no active provider fills the required steps {missing}")
    by_id = {row.id: row for row in rows}
    return [(step, by_id[claimed[step.name][0]]) for step in STEPS if step.name in claimed]


def run(host, cfg, runtime) -> dict:
    """The tool: each active step row's listener in STEPS order, the first given None, each later one the tool the one
    before it returned. Checks the composition first (check)."""
    tool = None
    for step, row in check(host, cfg):
        answer = host.attr(row, row.on[EVENT])(tool, runtime)
        if not isinstance(answer, dict):
            raise ValueError(f"plugin {row.id}: step {step.name} returns the tool, a dict, not {type(answer).__name__}")
        tool = answer
    return tool
