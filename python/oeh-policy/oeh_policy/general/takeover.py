"""The general profile's takeover policy (``review.takeover_program`` under ``review.profile: general``).

What oeh_policy.takeover_program is for the frozen ladder levels, with everything that reads the simulator or a recipe
left out: the model may run a program of its own on any packet (never must), a program has at most ``budget_steps``
rows, an episode has at most ``max_programs`` programs, and after a program
the next one waits ``cooldown`` decisions. The same numbers for every task. There is no trigger, no truth, no recipe
or evidence text, no lock and no hold: the view the model gets is its own programs' receipts and one instruction text.
"""
from __future__ import annotations

from collections.abc import Mapping
import json

from ..contracts import encoded, plain
from .profile import BASE

SCHEMA = "oeh.review.general.takeover.v1"
KEYS = {"budget_steps", "max_programs", "cooldown", "advisory", "lock_mode", "observed_only", "triggers"}
FIXED = {"advisory": True, "lock_mode": "advise", "observed_only": True,
         "triggers": {"truth": [], "start": False, "model": True}}
MAX_PROGRAMS = 20              # the most programs an episode may be configured with (control design)
MAX_COOLDOWN = 100             # the longest cooldown, in decisions (control design)

INSTRUCTIONS = (
    "You decide, at every packet, whether " + BASE + " continues (mode student), its chunk is edited (edit / eef), or a "
    "program of yours runs (mode rescue, up to {budget} rows this time): nothing here forces a choice. Decide from the "
    "task description, your plan and what the images and the arms show now: a program is worth its rows when " + BASE +
    " looks unlikely to complete the step from here; " + BASE + " is worth keeping when it is handling the step. Give "
    "your reason in the decision's reason field every time: it is recorded. Write def rescue(api): one program that "
    "returns a short dict of what it did. Use .get() on anything optional; a KeyError ends the program. A program is a "
    "takeover: it needs assessment.execution_status failed or intent_status misaligned, as the gate says. When it "
    "ends, the next packet shows you the images and takeover.last_result, and " + BASE + " runs before another "
    "program may start.")
FIRST = (" This is the first decision of the episode: if you answer it with a program, its assessment has "
         "execution_status not_started (failed is refused on a first decision) and therefore intent_status misaligned.")


def validate(value, review: Mapping) -> dict:
    if not isinstance(value, Mapping) or set(value) != KEYS:
        raise ValueError(f"review.takeover_program under the general profile takes exactly {sorted(KEYS)}")
    for key, fixed in FIXED.items():
        if value[key] != fixed:
            raise ValueError(f"review.takeover_program.{key} under the general profile is {fixed!r}: the model "
                             "decides, from observations, with no trigger")
    rows = review.get("rescue_cell_rows")
    for key, low, high in (("budget_steps", 1, rows if type(rows) is int else 0), ("max_programs", 1, MAX_PROGRAMS),
                           ("cooldown", 0, MAX_COOLDOWN)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"review.takeover_program.{key} must be {low}..{high}")
    return {**{key: value[key] for key in ("budget_steps", "max_programs", "cooldown")},
            **json.loads(json.dumps(FIXED))}


class GeneralTakeover:
    """The runtime's takeover policy under the profile; the surface review_rescue_cell and the runtime use."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.locked = {}               # nothing is ever locked under the profile; the frozen cell code reads the name
        self.cfg = runtime.cfg["review"]["takeover_program"]
        self.pending = None            # (request_id, available) of the view shown on the packet at hand
        self.active = None             # the authorized program until its cell's result is folded in
        self.programs = []
        self.quiet_until = -1          # the decision from which a program may run again
        self.counts = {"programs": 0, "choices": 0}
        self.last_result = None
        self.directory = runtime.output / "teacher" / "takeover"
        self.directory.mkdir(parents=True, exist_ok=True)

    def identity(self):
        return {"schema": SCHEMA, **self.cfg}

    def summary(self):
        return {**self.counts, "programs": [p["summary"] for p in self.programs],
                "active": self.active["id"] if self.active else None}

    # -- what the frozen levels' takeover also answers; under the profile each has one answer ---------------------
    def at_packet(self, packet, truth):
        return None

    def on_skill_check(self, params):
        return None

    def holding(self) -> bool:
        return False

    def observed(self) -> bool:
        return True

    def enforcing(self) -> bool:
        return False

    def required_for(self, packet) -> bool:
        return False

    def origin_for(self, packet):
        return "model"

    def declined(self, packet):
        return None

    # -- budget, view, authorization ----------------------------------------------------------------------------
    def budget_now(self) -> int:
        # The same number on every packet of every task: the harness does not know how many steps the episode has left.
        return self.cfg["budget_steps"]

    def record_choice(self, packet, arguments, *, available):
        """``available``: what the check of this answer holds (the cell's own reason and this policy's together), not
        what the packet said when it was shown: a packet asked again after a program that moved nothing says the
        latter."""
        self.counts["choices"] += 1
        self.runtime.emit("takeover_choice", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              "native_step": packet.get("native_step"), "mode": arguments.get("mode"),
                                              "reason": str(arguments.get("reason", ""))[:600],
                                              "available": bool(available)})

    def unavailable(self, packet):
        """Why no program may start on this packet, or None. The one answer behind ``rescue_cell.available``,
        ``takeover.available`` and the check of the model's answer: where no program may start, the model's
        judgement (``intervene`` true or false) goes with any other mode."""
        if self.active is not None:
            return "a program of yours has not ended"
        if self.budget_now() < 1:
            return "no rows are left for a program"
        if len(self.programs) >= self.cfg["max_programs"]:
            return "every program this episode may run has been used"
        if self.quiet_until > packet["decision"]:
            return "a program just ended: " + BASE + " runs before another one"
        return None

    def fold(self, brain, packet, result=None):
        """The active program's cell ended: record its receipt and start the cooldown. The first thing done on a
        packet the model is about to see, so that what the packet says about availability counts that program."""
        result = result if result is not None else getattr(brain, "_rescue_result", None)
        if result is None:
            return self._fold_from_disk(brain, packet)
        self._record(packet, result)

    def _record(self, packet, result):
        active = self.active
        if active is None or result.get("cell_id") != active["cell_id"]:
            return
        summary = {"id": active["id"], "cell_id": active["cell_id"], "started_decision": active["started_decision"],
                   "ended_decision": packet["decision"], "native_step": active["native_step"],
                   "budget": active["budget"], "rows": result.get("acknowledged_rows"), "status": result.get("status"),
                   "error_type": result.get("error_type"), "reason": result.get("reason"), "value": result.get("value")}
        self.programs.append({"summary": summary})
        self.active, self.last_result = None, summary
        self.quiet_until = packet["decision"] + self.cfg["cooldown"]
        (self.directory / f"program-{len(self.programs):03d}.json").write_bytes(encoded(summary))
        self.runtime.emit("takeover_result", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              **plain(summary)})

    def _fold_from_disk(self, brain, packet):
        """A cell that ended without a row on its own packet leaves its result file: fold from it."""
        active = self.active
        if active is None or getattr(brain, "_rescue_cell", None) is not None:
            return
        path = self.runtime.output / "teacher" / "rescue" / active["cell_id"] / "result.json"
        if path.exists():
            try:
                self._record(packet, json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                pass
        if self.active is active and packet["decision"] > active["started_decision"]:
            self._record(packet, {"cell_id": active["cell_id"], "status": "unknown", "acknowledged_rows": 0,
                                  "reason": "no result reached the program"})

    def view(self, brain, packet, available, truth=None):
        """``packet['takeover']``: whether a program may run on this packet, its budget and the last program's receipt."""
        self._fold_from_disk(brain, packet)  # nothing left to do when fold() ran first, as it does on a shown packet
        budget = self.budget_now()
        left = self.cfg["max_programs"] - len(self.programs)
        can = bool(available and self.unavailable(packet) is None)
        self.pending = (packet["request_id"], can)
        keep = ("id", "rows", "status", "error_type", "reason", "value")
        result = {"available": can, "required": False, "origin": "model" if can else None, "budget_steps": budget,
                  "programs_used": len(self.programs), "programs_left": left,
                  "last_result": {k: self.last_result.get(k) for k in keep} if self.last_result else None}
        if can:
            result["instructions"] = INSTRUCTIONS.format(budget=budget) + ("" if packet.get("task_started", True) else FIRST)
        self.runtime.emit("takeover_view", {"request_id": packet["request_id"], "decision": packet["decision"],
                                            "available": can, "required": False, "origin": result["origin"],
                                            "budget_steps": budget})
        return result

    def authorize(self, brain, packet, cell):
        self.counts["programs"] += 1
        self.active = {"id": f"takeover-{len(self.programs) + 1:03d}", "cell_id": cell.cell_id,
                       "started_decision": packet["decision"], "native_step": self.runtime.gate.step,
                       "budget": cell.row_budget}
        self.runtime.emit("takeover_program", {"request_id": packet["request_id"], **plain(self.active)})
