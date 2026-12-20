"""Review ladder L3: the takeover program (``review.takeover_program``; experiments/review-ladder/L3).

The mechanism audit (experiments/review-ladder/mechanism-audit) found that the leaderboard methods gain from one closed-loop
program per intervention: absolute tool-centre targets with reached/blocked feedback, truth reads inside the program, a
budget of hundreds of native steps, retries with changed variables. ``review.rescue_skills`` (model_cells) already gives a
model-written rescue cell that api: ``move_to``, ``regrasp``, ``box_approach``, ``truth``, cells of up to 400 rows whose
primitives measure their envelope from their own start. This module is the policy around such a cell:

- **triggers**: a simulator-truth trigger (``truth``: carry_slip / release_check, as ``oeh_policy.rescue_auto``), the first
  packet the model sees (``start``), no progress for ``no_progress_steps`` native steps, or the model's own choice on any
  packet (``model``). A truth / start / no_progress trigger makes the cell *required* on that packet: the model's answer
  must be ``mode: rescue`` with code. With ``model`` the cell is merely available.
- **budget**: one authorization is one cell of at most ``min(budget_steps, native_step_limit - native_step - 2)`` rows,
  so the episode's step limit is never extended; ``max_programs`` authorizations per episode; a trigger kind cools down
  ``cooldown`` decisions after a program.
- **subgoal**: generic, from the truth at authorization: the program is done when the episode succeeds, a scoring stage
  is gained, or an object newly qualifies (its own check group); no task name is written here. The recipe text the model
  sees is picked by a substring of the episode's instruction (``recipes``).
- **hand-back**: when the cell ends (returned, expired, error, unknown) OpenWAM's next chunk runs; the next packet the
  model sees carries ``takeover.last_result`` with the truth-measured progress.

Every row of the program is still one ``eef`` decision through the review guard (handback rule exempt, as program cells)
and Kernel admission; the cell's authorization, receipt prefix and unknown-delivery handling are ``review_rescue_cell``'s.
``observed_only`` (with ``advisory``; absent, the block and its hash are as before): the model decides from what the final
evaluation also has. The view carries no truth, progress, simulator check or gain, the cell's source cannot name
``api.truth``, and the host still reads the truth (event ``sim_truth``, ``takeover_choice.situation``) for offline labels.
Under ``observed_only`` ``review.sim_truth`` may be left out (user 2026-11-02: no round executes with truth read, labels
come afterwards); the takeover then needs no truth trigger, no start and no ``no_progress_steps``, it is offered from the
first packet, and nothing reads the simulator while the episode runs.

Absent the key nothing here runs: no packet field, event, file or prompt text.
"""
from __future__ import annotations

from collections.abc import Mapping
import json

from .contracts import encoded, plain
from .rescue_auto import DEFAULT_TRIGGERS
from .sim_truth import TCP_OFFSET, TruthTriggers, tool_center

SCHEMA = "oeh.review.takeover_program.v1"
KEYS = {"budget_steps", "max_programs", "cooldown", "triggers", "recipes", "no_progress_steps", "recipe_only", "hold_after_lock",
        "lock_mode", "advisory", "observed_only", "hold_after_program", "max_cell_rows", "skills_only"}
DEFAULTS = {"budget_steps": 300, "max_programs": 3, "cooldown": 3, "no_progress_steps": 0, "recipe_only": False, "hold_after_lock": False,
            "lock_mode": "enforce", "advisory": False, "hold_after_program": False}
LOCK_MODES = ("enforce", "advise")
MAX_CELL_ROWS = 400
MAX_CELL_ROWS_CEILING = 3000
TRUTH_KINDS = ("truth_carry_slip", "truth_release_check")
TRIGGER_DEFAULTS = {"truth": list(TRUTH_KINDS), "start": False, "model": True}
MAX_RECIPE = 4000

ADVISORY = (
    "You decide, at every packet, whether OpenWAM continues (mode student), its chunk is edited (edit / eef), or a program of "
    "yours runs (mode rescue, up to {budget} rows this time): nothing here forces a choice. takeover.evidence states what "
    "the record shows about this task (where OpenWAM has done well, where it has failed, what the skills did and under which "
    "preconditions); takeover.situation states the present (what is held, what is placed, what the simulator's checks say). "
    "Weigh them: a program is worth its rows when the evidence says OpenWAM is unlikely to complete the step from here and a "
    "skill's precondition holds; OpenWAM is worth keeping when the evidence says it handles this step. An object listed under "
    "takeover.placed has passed its checks: moving it again, by a program or by an OpenWAM chunk you let through, risks "
    "undoing that; you may edit or refuse such a chunk. Give your reason in the decision's reason field every time: it is "
    "recorded and judged offline against the simulator. ")

OBSERVED = (
    "You decide, at every packet, whether OpenWAM continues (mode student), its chunk is edited (edit / eef), or a program of "
    "yours runs (mode rescue, up to {budget} rows this time): nothing here forces a choice. takeover.evidence states what the "
    "record shows about this task: where OpenWAM has done well, where it has failed, what each means has done and under which "
    "preconditions. Weigh it against what the images and the arms show now: a program is worth its rows when OpenWAM looks "
    "unlikely to complete the step from here and the means' preconditions hold; OpenWAM is worth keeping when it is handling "
    "the step. Give your reason in the decision's reason field every time: it is recorded and reviewed afterwards. Write def "
    "rescue(api): one program that returns a short dict of what it did. A program sees no images: it reads api.state() -> "
    "{{native_step, eef: {{left|right: {{position, quaternion_wxyz, gripper_command, gripper_opening}}}}, initial_eef, "
    "remaining_rows, scope}} (gripper_opening is RoboDojo's rate-limited per-row gripper target, not a measured width: the command held within 0.2 of the measured opening, about one row behind it; under a closed command above 0.05 means something is between the fingers and 0 means empty or slipped. Use it only as a threshold aid; whether the object is held is decided by co-motion (it rises with the tool when lifted) or by the images.) and moves with api.eef_target(arm, {{'position': [x, y, z], 'quaternion_wxyz': [w, x, y, z]}}, "
    "gripper='keep'|'open'|'closed') and api.hold(n<=5), within rescue_cell.envelope measured from the arm's pose at the "
    "cell start. A closing gripper settles in about 5 held rows. Use .get() on anything optional; a KeyError ends the program. "
    "Set assessment.execution_status failed and intent_status misaligned: the program replaces OpenWAM's proposal. When it "
    "ends, OpenWAM's next chunk runs and the next packet shows you the images and takeover.last_result.")

INSTRUCTIONS = (
    "Takeover program ({origin}). Write def rescue(api): one closed-loop program that moves the task forward and returns; "
    "it may use up to {budget} rows (steps; the episode's step limit is not extended). api.truth() returns the simulator's "
    "poses of every object and arm (world frame, quaternion wxyz), each object's qualifies and checks, stage_count and "
    "success; takeover.truth below is the same read at this packet and takeover.truth.tcp[arm] is each arm's tool centre "
    "(arm position + 0.15 m along the arm frame's x axis). api.move_to(arm, {{'position': [x, y, z], 'quaternion_wxyz': "
    "[w, x, y, z]}}, gripper='keep'|'open'|'closed', path=None) moves the tool centre to an absolute target of any "
    "distance and returns reached, ik_error (measured residual), blocked (two primitives without motion: change the "
    "approach), rows, refused; api.regrasp(object, arm) and api.box_approach(object, arm) run the library skills (60 and "
    "80 rows) and return status, passed, measures; api.eef_target and api.hold(n<=5) are the short primitives. Verify with "
    "api.truth() after every move; on a failed check retry with a changed variable (approach height, grasp yaw, side of "
    "the box). The gripper has three commands (open / closed / keep); a closing gripper settles in about 5 held rows. The "
    "subgoal is a gain the simulator itself scores: an object newly qualifying, a stage gained, or success. Set "
    "assessment.execution_status failed and intent_status misaligned: the program replaces OpenWAM's proposal. Return a "
    "short dict describing what happened. Exact shapes: api.truth() -> {{native_step, objects: {{label: {{pos, quat, "
    "qualifies, checks}}}}, arms: {{left|right: {{pos, quat, opening}}}}, tcp: {{left|right: [x, y, z]}}, stage_count, "
    "success, scene: {{rest: {{label: {{pos, quat}}}}, box: {{center, bottom_z, top_z, lid_dir, bottom}} or null}}}} (the box "
    "entry has no qualifies); api.move_to(...) -> {{reached, ik_error: {{position_m, rotation_rad}}, blocked, refused, rows, "
    "primitives, tcp}}; api.regrasp / api.box_approach -> {{skill, object, arm, status: passed|failed|blocked|refused|"
    "precondition_failed|budget_exhausted|error, passed, measures, rows_used, primitives, error, result, precondition}}; "
    "api.state() -> {{native_step, eef: {{left|right: {{position, quaternion_wxyz, gripper_command, gripper_opening}}}}, "
    "initial_eef, remaining_rows, scope}}. gripper_opening is RoboDojo's rate-limited per-row gripper target, not a measured width: the command held within 0.2 of the measured opening, about one row behind it; under a closed command above 0.05 means something is between the fingers and 0 means empty or slipped. Use it only as a threshold aid; whether the object is held is decided by co-motion (it rises with the tool when lifted) or by the images. Use .get() on anything optional; a KeyError ends the program with nothing gained. Your program's rows are exempt from the guard's "
    "wrist_turn rule (the workspace bounds still hold): regrasp picks the grasp template nearest the current wrist and reports "
    "wrist_turn_deg; when it says to use the other arm, do so instead of retrying. "
    "takeover.locked lists objects already placed to the task's satisfaction: every skill or move_to aimed at them is "
    "refused by the api; only withdrawing and going home are left for them. Fix an object's heading while you still hold it "
    "(yaw_gate_place), never after a release: a released object cannot be re-oriented without a new grasp.")


def skill_names(skills) -> list:
    """The primitives a ``skills_only`` program may be for: review.rescue_skills' list without locate (a reading, not a skill)."""
    return [str(name) for name in (skills or {}).get("primitives", []) if name != "locate"]


def skill_called(code: str, names) -> bool:
    """Whether the program's source calls one of ``names`` on the api (``api.<name>(``)."""
    import re
    return bool(names) and re.search(r"\bapi\s*\.\s*(?:" + "|".join(map(re.escape, names)) + r")\s*\(", code or "") is not None


def validate_takeover_program(value, review: Mapping) -> dict:
    if not isinstance(value, Mapping) or set(value) - KEYS:
        raise ValueError(f"review.takeover_program takes {sorted(KEYS)}")
    if review.get("rescue_cell") is not True:
        raise ValueError("review.takeover_program needs review.rescue_cell: its program is a rescue cell")
    skills = review.get("rescue_skills")
    observed = value.get("observed_only") is True
    if "sim_truth" not in review and not observed:
        raise ValueError("review.takeover_program needs review.sim_truth: its triggers and subgoal read the truth "
                         "(only observed_only runs without it)")
    if not isinstance(skills, Mapping) or not (skills.get("enabled") and skills.get("model_cells")
                                               and bool(skills.get("truth_in_cell")) is not observed):
        raise ValueError("review.takeover_program needs review.rescue_skills with enabled, model_cells and truth_in_cell "
                         "true (truth_in_cell false under observed_only): the program's api")
    if "rescue_auto" in review:
        raise ValueError("review.takeover_program and review.rescue_auto exclude each other")
    if not isinstance(review.get("guard"), Mapping) or review["guard"].get("hold_grip") is not True:
        raise ValueError("review.takeover_program needs review.guard.hold_grip")
    out = {**DEFAULTS, **{k: v for k, v in value.items() if k not in ("triggers", "recipes")}}
    # max_cell_rows (new-task line, 2026-11-02: sort_nesting_dolls needs one continuous program of 1000-1040 rows; cells split
    # apart let OpenWAM disturb the placed dolls between them): the per-level ceiling of budget_steps and of
    # review.rescue_cell_rows; absent, the ceiling stays 400 and nothing else changes
    if "max_cell_rows" in out and (type(out["max_cell_rows"]) is not int or not MAX_CELL_ROWS <= out["max_cell_rows"] <= MAX_CELL_ROWS_CEILING):
        raise ValueError(f"review.takeover_program.max_cell_rows must be {MAX_CELL_ROWS}..{MAX_CELL_ROWS_CEILING}")
    for key, high in (("budget_steps", out.get("max_cell_rows", MAX_CELL_ROWS)), ("max_programs", 20), ("cooldown", 100), ("no_progress_steps", 2000)):
        low = 0 if key in ("cooldown", "no_progress_steps") else 1
        if type(out[key]) is not int or not low <= out[key] <= high:
            raise ValueError(f"review.takeover_program.{key} must be {low}..{high}")
    if type(out["recipe_only"]) is not bool:
        raise ValueError("review.takeover_program.recipe_only must be boolean")
    if type(out["hold_after_lock"]) is not bool:
        raise ValueError("review.takeover_program.hold_after_lock must be boolean")
    if type(out["hold_after_program"]) is not bool:
        raise ValueError("review.takeover_program.hold_after_program must be boolean")
    if out["lock_mode"] not in LOCK_MODES:
        raise ValueError(f"review.takeover_program.lock_mode must be one of {list(LOCK_MODES)}")
    if type(out["advisory"]) is not bool:
        raise ValueError("review.takeover_program.advisory must be boolean")
    if out["advisory"] and (out["hold_after_lock"] or out["recipe_only"] or out["hold_after_program"]):
        raise ValueError("review.takeover_program.advisory excludes hold_after_lock, hold_after_program and recipe_only: the model decides")
    if "observed_only" in out and (type(out["observed_only"]) is not bool or (out["observed_only"] and not out["advisory"])):
        raise ValueError("review.takeover_program.observed_only is boolean and needs advisory")
    # skills_only (store line, round 8; absent, nothing changes): a program's code must call one of review.rescue_skills' primitives other
    # than locate. The model still decides whether a program runs; hand moves without a skill go through mode eef / edit, which use no
    # program. Store on WallX, rounds 5-7: random g1 spent 5, 5 and 9 programs on 1-19-row moves at the lid and had none at the laptop
    # hand-over; no free-form program is on record as having helped (0 re-hangs in 5 episodes).
    if "skills_only" in out:
        if type(out["skills_only"]) is not bool:
            raise ValueError("review.takeover_program.skills_only must be boolean")
        if out["skills_only"] and not skill_names(skills):
            raise ValueError("review.takeover_program.skills_only needs a review.rescue_skills primitive other than locate")
    rows = review.get("rescue_cell_rows")
    if type(rows) is not int or rows < out["budget_steps"]:
        raise ValueError("review.takeover_program.budget_steps must not exceed review.rescue_cell_rows")
    triggers = {**TRIGGER_DEFAULTS, **dict(value.get("triggers") or {})}
    if set(triggers) != set(TRIGGER_DEFAULTS):
        raise ValueError(f"review.takeover_program.triggers takes {sorted(TRIGGER_DEFAULTS)}")
    if not isinstance(triggers["truth"], list) or set(triggers["truth"]) - set(TRUTH_KINDS) \
            or len(set(triggers["truth"])) != len(triggers["truth"]):
        raise ValueError(f"review.takeover_program.triggers.truth is a list from {list(TRUTH_KINDS)}")
    for key in ("start", "model"):
        if type(triggers[key]) is not bool:
            raise ValueError(f"review.takeover_program.triggers.{key} must be boolean")
    out["triggers"] = {"truth": list(triggers["truth"]), "start": triggers["start"], "model": triggers["model"]}
    recipes = value.get("recipes") or {}
    if not isinstance(recipes, Mapping):
        raise ValueError("review.takeover_program.recipes is a mapping")
    normal = {}
    for k, v in recipes.items():
        entry = {"text": v, "start": False} if isinstance(v, str) else dict(v) if isinstance(v, Mapping) else None
        if (entry is None or not isinstance(k, str) or not k.strip() or len(k) > 64 or set(entry) - {"text", "start", "model"}
                or not isinstance(entry.get("text"), str) or not entry["text"].strip() or len(entry["text"]) > MAX_RECIPE
                or type(entry.get("start", False)) is not bool or type(entry.get("model", True)) is not bool):
            raise ValueError(f"review.takeover_program.recipes maps a non-empty instruction substring (<= 64 chars) to a "
                             f"non-empty text (<= {MAX_RECIPE} chars) or to {{text, start, model}} (start: the matched task "
                             f"is taken over on the first packet; model: the model may take over on its own, default true)")
        normal[k] = {"text": entry["text"], "start": bool(entry.get("start", False)), "model": bool(entry.get("model", True))}
    out["recipes"] = normal
    if "sim_truth" not in review and (out["triggers"]["truth"] or out["triggers"]["start"] or out["no_progress_steps"]
                                      or any(r["start"] for r in normal.values())):
        raise ValueError("review.takeover_program without review.sim_truth takes no truth trigger, start or no_progress_steps")
    return out


def _progress(truth) -> dict:
    """The simulator's own scoring state. ``truth["success"]`` (env.success) is not task success (it reads true in
    scoreless pack and push_T steps: L3PT 04:50), so success here is every registered success check true."""
    objects = (truth or {}).get("objects") or {}
    checks = (truth or {}).get("success_checks") or []
    return {"success": bool(checks) and all(bool(c) for c in checks), "stage_count": (truth or {}).get("stage_count") or 0,
            "qualified": sorted(k for k, v in objects.items() if isinstance(v, Mapping) and v.get("qualifies") is True)}


def _gained(before, now) -> dict:
    newly = sorted(set(now["qualified"]) - set(before["qualified"]))
    stages = now["stage_count"] - before["stage_count"]
    return {"success": now["success"] and not before["success"], "stages_gained": stages, "newly_qualified": newly,
            "done": bool((now["success"] and not before["success"]) or stages > 0 or newly)}


class TakeoverProgram:
    """The runtime's takeover policy: triggers at every packet, the view and the authorization on the teacher's turn."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.cfg = runtime.cfg["review"]["takeover_program"]
        self.triggers = TruthTriggers(DEFAULT_TRIGGERS)
        self.fired = None  # (request_id, {kind: measured})
        self.pending = None  # (request_id, origin, trigger, required) of the view shown on the packet at hand
        self.active = None  # the authorized program until its cell's result is folded in
        self.programs = []
        self.cooldown = {}  # origin kind -> decision until which it stays quiet
        self.counts = {"triggers": 0, "programs": 0, "required": 0, "declined": 0}
        self.shown = 0
        self.started = False  # the start authorization was offered once
        self.last_result = None
        self.last_progress_step = None
        self.locked = {}  # round 5: object label -> {native_step, why} once a skill passed and the task's checks agree
        self.choices = 0  # L3H: decision points recorded (takeover_choice events)
        self.marks = None  # the progress snapshot the no_progress trigger measures from
        self.directory = runtime.output / "teacher" / "takeover"
        self.directory.mkdir(parents=True, exist_ok=True)

    def identity(self):
        return {"schema": SCHEMA, **self.cfg}

    def summary(self):
        return {**self.counts, "programs": [p["summary"] for p in self.programs], "active": self.active["id"] if self.active else None}

    # -- at every packet (runtime._review_wake) ----------------------------------------------------------------
    def at_packet(self, packet, truth):
        fired = {}
        if truth and "error" not in truth:
            raw = self.triggers.at_packet(packet, truth)
            fired = {k: v for k, v in raw.items() if k in self.cfg["triggers"]["truth"]}
            now = _progress(truth)
            step = self.runtime.gate.step
            if self.marks is None or _gained(self.marks, now)["done"]:
                self.marks, self.last_progress_step = now, step
            elif self.cfg["no_progress_steps"] and step - self.last_progress_step >= self.cfg["no_progress_steps"]:
                fired["no_progress"] = {"since_native_step": self.last_progress_step, "steps": step - self.last_progress_step}
                self.marks, self.last_progress_step = now, step  # one fire per window
        self.fired = (packet["request_id"], fired)
        if fired:
            self.counts["triggers"] += 1
            self.runtime.emit("takeover_trigger", {"request_id": packet["request_id"], "decision": packet["decision"],
                                                   "native_step": packet.get("native_step"), "fired": plain(fired)})

    # -- on the teacher's turn ---------------------------------------------------------------------------------
    def holding(self) -> bool:
        """Round 6 (main node, decision A): once an object is locked the takeover never hands back to OpenWAM (every
        broken condition in L3K4 was broken by OpenWAM between programs): every packet requires a program, the budget is
        the rest of the episode, the program count is not capped, and no OpenWAM chunk runs between cells."""
        if self.cfg["hold_after_lock"] and self.locked:
            return True
        # round 7 (L3K6: no lock ever formed, so decision A never engaged and the third program's end handed 400 to 450
        # steps to OpenWAM, which broke 36 of 41 conditions): from the first program's end the takeover keeps the episode
        return bool(self.cfg.get("hold_after_program") and self.programs)

    def hold_origin(self) -> str:
        return "locked_hold" if self.cfg["hold_after_lock"] and self.locked else "program_hold"

    def budget_now(self) -> int:
        rest = self.runtime.cfg["native_step_limit"] - self.runtime.gate.step - 2
        return max(0, rest if self.holding() else min(self.cfg["budget_steps"], rest))

    def on_skill_check(self, params):
        """A skill's check record (rescue_skill_check): when it passed and the simulator agrees the object is where the
        task wants it, the object is locked for the rest of the episode (round 5, main node 2026-11-02): any further
        skill or move_to at it is refused by the worker's api; only withdrawing and going home remain."""
        label = params.get("object")
        if not label or not params.get("passed") or label in self.locked:
            return
        measures = params.get("measures") or {}
        checks = measures.get("task_success_checks")
        truth = self.runtime.sim_truth_latest or {}
        obj = ((truth.get("objects") or {}).get(label) or {})
        agreed = obj.get("qualifies") is True or (isinstance(checks, list) and len(checks) >= 2 and all(checks[:2]))
        if not agreed:
            return
        if self.observed():
            # observed_only: the lock comes from the host's truth, and through placed, holding and the budget it would reach
            # the execution (user, 2026-11-02: the host's truth is for scoring and records only). Recorded, nothing locked.
            self.runtime.emit("takeover_lock_offline", {"object": label, "native_step": self.runtime.gate.step, "skill": params.get("skill")})
            return
        self.locked[label] = {"native_step": self.runtime.gate.step, "why": "skill passed and the task's checks agree",
                              "skill": params.get("skill"), "pos": [float(v) for v in (obj.get("pos") or [])[:3]] or None}
        self.runtime.emit("takeover_locked", {"object": label, **self.locked[label]})

    def observed(self) -> bool:
        return self.cfg.get("observed_only") is True

    def reads_truth(self) -> bool:
        return "sim_truth" in self.runtime.cfg["review"]

    def enforcing(self) -> bool:
        return self.cfg["lock_mode"] == "enforce"

    def situation(self, truth) -> dict:
        """What the present looks like (L3H: a statement for the model, not a trigger)."""
        truth = truth or {}
        objects = truth.get("objects") or {}; arms = truth.get("arms") or {}
        held = {}
        for arm, a in arms.items():
            if not a.get("pos") or (a.get("opening") is None) or float(a["opening"]) >= 0.8:
                continue
            tcp = tool_center(a)
            for label, o in objects.items():
                if o.get("pos") and not o.get("missing"):
                    d = sum((float(p) - float(q)) ** 2 for p, q in zip(o["pos"][:3], tcp)) ** 0.5
                    if d <= 0.08:
                        held[arm] = {"object": label, "distance_m": round(d, 3)}
        placed = sorted(k for k, v in objects.items() if isinstance(v, Mapping) and v.get("qualifies") is True)
        return {"held": held, "placed": placed, "stage_count": truth.get("stage_count"),
                "success_checks": truth.get("success_checks"), "locked_by_skill": sorted(self.locked),
                "programs_so_far": [{k: p["summary"].get(k) for k in ("id", "origin", "why", "rows")} for p in self.programs]}

    def record_choice(self, packet, arguments):
        """L3H: the model's choice at a decision point, with what it saw, for offline labelling against the truth."""
        if not self.cfg["advisory"]:
            return
        self.choices += 1
        view = packet.get("takeover") or {}
        situation = self.situation(self.runtime.sim_truth_latest) if self.observed() else view.get("situation")
        self.runtime.emit("takeover_choice", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              "native_step": packet.get("native_step"), "mode": arguments.get("mode"),
                                              "reason": str(arguments.get("reason", ""))[:600],
                                              "situation": situation, "available": view.get("available")})

    def recipe(self):
        text = str((self.runtime.observation or {}).get("instruction") or
                   (self.runtime.observation or {}).get("task_instruction") or "")
        for key, value in self.cfg["recipes"].items():
            if key.lower() in text.lower():
                return {"matched": key, **value}
        return None

    def fold(self, brain, packet, result=None):
        """The active program's cell ended (its result, taken by _show): measure the gain, record, cool down."""
        active = self.active
        result = result if result is not None else getattr(brain, "_rescue_result", None)
        if active is None or result is None or result.get("cell_id") != active["cell_id"]:
            return
        truth = self.runtime.sim_truth_latest
        gain = _gained(active["before"], _progress(truth)) if truth and "error" not in truth else None
        status = result.get("status")
        if gain and gain["done"]:
            why = "subgoal_done"
        elif status == "completed":
            why = "returned"
        elif status == "expired" and result.get("acknowledged_rows", 0) >= active["budget"]:
            why = "budget_exhausted"
        else:
            why = str(status)
        summary = {"id": active["id"], "origin": active["origin"], "trigger": active["trigger"], "cell_id": active["cell_id"],
                   "started_decision": active["started_decision"], "ended_decision": packet["decision"],
                   "native_step": active["native_step"], "budget": active["budget"], "rows": result.get("acknowledged_rows"),
                   "status": status, "error_type": result.get("error_type"), "reason": result.get("reason"),
                   "value": result.get("value"), "gain": gain, "why": why}
        self.programs.append({"summary": summary})
        self.active, self.last_result = None, summary
        kind = active["origin"].split(":")[0]
        self.cooldown[kind] = packet["decision"] + self.cfg["cooldown"]
        (self.directory / f"program-{len(self.programs):03d}.json").write_bytes(encoded(summary))
        self.runtime.emit("takeover_result", {"request_id": packet["request_id"], "decision": packet["decision"], **plain(summary)})

    def _fold_from_disk(self, brain, packet):
        """A cell that ended without a row on its own packet is folded by take() into the model's feedback before _show
        runs (L3K r1/r2 reruns: a KeyError at row 0 left the program active for the rest of the episode). Its result
        file is the record: fold from it when the cell is gone and nothing was folded."""
        active = self.active
        if active is None or getattr(brain, "_rescue_cell", None) is not None:
            return
        path = self.runtime.output / "teacher" / "rescue" / active["cell_id"] / "result.json"
        if path.exists():
            try:
                self.fold(brain, packet, json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                pass
        if self.active is active and packet["decision"] > active["started_decision"]:
            self.fold(brain, packet, {"cell_id": active["cell_id"], "status": "unknown", "acknowledged_rows": 0,
                                       "reason": "no result reached the program"})

    def view(self, brain, packet, available, truth):
        """``packet['takeover']``: what the model may or must do on this packet. None (no field at all) when
        ``recipe_only`` is set and no recipe matches this episode's instruction: that task keeps the plain Review path."""
        self.shown += 1
        self._fold_from_disk(brain, packet)
        if self.cfg["recipe_only"] and self.recipe() is None:
            self.pending = (packet["request_id"], None, None, False)
            return None
        fired = self.fired[1] if self.fired and self.fired[0] == packet["request_id"] else {}
        budget = self.budget_now()
        left = 10 ** 6 if self.holding() else self.cfg["max_programs"] - len(self.programs)
        origin, trigger, required = None, None, False
        can = available and self.active is None and left > 0 and budget >= 1
        recipe = self.recipe()
        start = self.cfg["triggers"]["start"] or bool(recipe and recipe.get("start"))  # a recipe may ask for the first packet
        # the start authorization waits for the first truth read: the skills' poses RPC has nothing before the first
        # acknowledged row (L3PT 04:50: grip_drag died at row 0 with "no simulator truth has arrived")
        has_truth = bool(truth) and "error" not in truth
        # no program before the first truth read: the skills' poses RPC would fail at row 0 (L3PT-r4 g1); without
        # review.sim_truth (no primitive) there is no truth to wait for, and observed_only opens no skill that reads the
        # truth, so availability does not wait on it (sweep_blocks 098ed2c6)
        if not self.observed():
            can = can and (has_truth or not self.reads_truth())
        if can and self.cfg["advisory"]:
            origin = "model"  # L3H: available on every packet with truth, never required
        elif can and self.holding():
            origin, required = self.hold_origin(), True  # decision A: no hand-back once something is placed (round 7: once a program ran)
        elif can:
            if start and not self.started and has_truth and self.cooldown.get("start", -1) <= packet["decision"]:
                self.started = True
                origin, required = "start", True
            else:
                for kind, measured in fired.items():
                    if self.cooldown.get(kind, -1) > packet["decision"]:
                        continue
                    origin, trigger, required = f"{kind}", {"kind": kind, "measured": measured}, True
                    break
            model_ok = self.cfg["triggers"]["model"] or bool(recipe and recipe.get("model"))  # a recipe may open self-triggering
            if origin is None and model_ok and self.cooldown.get("model", -1) <= packet["decision"]:
                origin = "model"
        self.pending = (packet["request_id"], origin, trigger, required)
        if required:
            self.counts["required"] += 1
        if self.observed():
            return self._observed_view(packet, bool(can and origin is not None), origin, budget, left, recipe)
        arms = (truth or {}).get("arms") or {}
        objects = {k: v for k, v in ((truth or {}).get("objects") or {}).items() if not (isinstance(v, Mapping) and v.get("missing"))}
        tcp = {arm: [round(float(x), 4) for x in tool_center(arms[arm])] for arm in arms if arms[arm].get("pos")}
        result = {"available": bool(can and origin is not None), "required": required, "origin": origin, "trigger": trigger,
                  "budget_steps": budget, "programs_used": len(self.programs), "programs_left": None if self.holding() else left,
                  "holding": self.holding(),
                  "progress": _progress(truth) if truth else None,
                  "truth": {"native_step": (truth or {}).get("native_step"), "objects": objects, "arms": arms, "tcp": tcp,
                            "tcp_offset_m": list(TCP_OFFSET), "scene": (truth or {}).get("scene")} if truth else None,
                  "recipe": recipe, "last_result": self.last_result,
                  "locked": {k: v for k, v in self.locked.items()} if self.enforcing() else {},
                  "placed": sorted(self.locked) if not self.enforcing() else []}
        if self.cfg["advisory"]:
            result["situation"] = self.situation(truth)
            result["evidence"] = (recipe or {}).get("text")
        if result["available"] and self.cfg["advisory"]:
            result["instructions"] = ADVISORY.format(budget=budget) + INSTRUCTIONS.format(origin=origin, budget=budget).split("Takeover program (model).", 1)[-1]
        elif result["available"]:
            result["instructions"] = INSTRUCTIONS.format(origin=origin, budget=budget)
            if self.holding() and origin == "locked_hold":
                result["instructions"] += (" An object is already placed (takeover.locked): from here on OpenWAM does not run "
                                           "again; every packet needs your program until the episode ends. Place the remaining "
                                           "objects, then send both arms home and return.")
            elif self.holding():
                result["instructions"] += (" Your first program has run: from here on OpenWAM does not run again; every packet "
                                           "needs your program until the episode ends, with the rest of the episode as its "
                                           "budget. Continue the task from the truth, one object at a time, then send both arms "
                                           "home and return.")
            if not packet.get("task_started", True):
                # the first decision's assessment schema (review.validate_assessment): not_started, not failed
                result["instructions"] += (" This is the first decision of the episode: set assessment.execution_status "
                                           "not_started (failed is refused here) and intent_status misaligned.")
        self.runtime.emit("takeover_view", {"request_id": packet["request_id"], "decision": packet["decision"],
                                            "available": result["available"], "required": required, "origin": origin,
                                            "budget_steps": budget})
        return result

    def _observed_view(self, packet, available, origin, budget, left, recipe):
        """What the model sees under observed_only: its own programs' receipts and the evidence, no truth or gain."""
        keep = ("id", "rows", "status", "error_type", "reason", "value")
        last = {k: self.last_result.get(k) for k in keep} if self.last_result else None
        result = {"available": available, "required": False, "origin": origin, "budget_steps": budget,
                  "programs_used": len(self.programs), "programs_left": left, "last_result": last,
                  "evidence": (recipe or {}).get("text")}
        if available:
            result["instructions"] = OBSERVED.format(budget=budget)
            if not packet.get("task_started", True):
                result["instructions"] += (" This is the first decision of the episode: set assessment.execution_status "
                                           "not_started (failed is refused here) and intent_status misaligned.")
        self.runtime.emit("takeover_view", {"request_id": packet["request_id"], "decision": packet["decision"],
                                            "available": available, "required": False, "origin": origin,
                                            "budget_steps": budget})
        return result

    def required_for(self, packet) -> bool:
        return bool(self.pending and self.pending[0] == packet["request_id"] and self.pending[3])

    def origin_for(self, packet):
        return self.pending[1] if self.pending and self.pending[0] == packet["request_id"] else None

    def declined(self, packet):
        self.counts["declined"] += 1

    def authorize(self, brain, packet, cell):
        origin, trigger = self.pending[1] if self.pending else "model", self.pending[2] if self.pending else None
        truth = self.runtime.sim_truth_latest
        self.counts["programs"] += 1
        self.active = {"id": f"takeover-{len(self.programs) + 1:03d}", "origin": origin or "model", "trigger": trigger,
                       "cell_id": cell.cell_id, "started_decision": packet["decision"], "native_step": self.runtime.gate.step,
                       "budget": cell.row_budget, "before": _progress(truth)}
        self.runtime.emit("takeover_program", {"request_id": packet["request_id"], **plain(
            {k: v for k, v in self.active.items() if k != "before"}), "before": self.active["before"]})
