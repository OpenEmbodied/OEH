"""Review ladder L3: truth-triggered program rescue cells (``review.rescue_auto``; experiments/review-ladder/L3).

Step 2 (exp/same-state-retry, ``oeh_policy.sim_truth``) showed that the simulator's own judgements catch a bad placement
before the release (97% against the model's 80%) and every carried object that slips, and that telling the model about it
in text changes nothing (H2c: ON median 25 = OFF). This module is the action layer: when a truth trigger fires on a teacher
packet, the harness itself (never the model) authorizes a rescue cell whose code it writes from the trigger's numbers, and
that cell moves the arm through the same ``_RescueApi`` (state / eef_target / hold / locate), the same validation, review
guard and Kernel admission as a cell the model would write (``oeh_policy.review_rescue_cell``). The packets a program cell
runs on never reach the model; when the program ends, the next packet the model sees carries the whole chain in
``rescue_cell.last_result`` (``auto`` names the trigger, the program and each cell's result).

Programs (v1, written before any episode; experiments/review-ladder/L3/README.md):

- ``regrip`` (truth_carry_slip, the object still within 0.15 m of the tool centre): close again where the arm is, hold.
- ``regrasp`` (truth_carry_slip, the object farther: dropped): open and lift, approach above the object's truth pose,
  descend, close, hold, lift. Each cell keeps the review limits' envelope (0.05 m from the cell's start), so the program
  chains cells; the chain is bounded by ``max_cells`` (12: a 0.36 m drop takes about 8 cells of 0.048 m plus the grasp).
- ``prerelease`` (truth_release_check): a failing ``is_axis_aligned`` turns the held object about the world z axis toward
  the required axis (at most ``correction_max_rotation_rad`` per cell, the tool centre staying where it is); a failing
  ``is_pointA_in_B_functional_bbox`` moves the tool centre toward the box's truth position. Then the model decides.
- ``probe`` (``probe: true``, H3b only): one scripted cell of at least ten calls (state, locate when the locate service is
  configured, eef_target, hold) on the first live packet; it exists to show the worker survives, not to help the task.

Differences from a model cell, on purpose and only for program cells: a program may start on the packet right after one of
its own cells ended (a chain), where a model cell waits for OpenWAM to run; and its rows are not held to the guard's
handback rule (H3b's probe showed every program row counts as a takeover judged failed, so the third row of any program
triggers the hand-back and blocks the rest of the chain; the rule bounds a model's run of takeovers, a program chain is
bounded by ``max_cells``). Its assessments say ``uncertain`` / ``misaligned``, so they do not add to the model's own
failed-run count. The wrist-turn, bounds and release rules stay. Absent ``rescue_auto``
nothing here runs: no packet field, event, file or prompt text.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import json
import math
import re

import numpy as np

from .contracts import digest, encoded, plain
from . import rescue_skills
from .sim_truth import TCP_OFFSET, TruthTriggers, held_object, tool_center

SCHEMA = "oeh.review.rescue_auto.v1"
KEYS = {"triggers", "rows", "max_cells", "cooldown", "probe", "model"}
DEFAULT_TRIGGERS = {"min_hold": 0.75, "hold_radius_m": 0.12, "max_mismatch_m": 0.03, "min_z": 0.0, "rows_ahead": 8}
DEFAULTS = {"rows": 12, "max_cells": 12, "cooldown": 3, "probe": False, "model": False}
MAX_ROWS = 32
PROGRAMS = ("regrip", "regrasp", "prerelease", "probe", "model")
DROPPED_M = 0.15  # beyond this from the tool centre the object is not in the fingers (sim-truth H2b's carry_slip outcome)
ARRIVED_M = 0.012  # a phase target reached within this (less than one row's 0.02 m)
MARGIN_M = 0.002  # kept inside the envelope so that the rounded pose never lands outside it
LIFT_M = 0.04
ABOVE_M = 0.10  # the approach height above the object's centre
GRASP_DZ = 0.01  # the tool centre's height above the object's centre at the grasp
HOLD_AFTER_CLOSE = 5  # a close takes about 8 rows to settle (the rescue prompt's number); hold's cap is correction_max_steps
                      # (5): the L3B-p2b-r1 regrasp chains ended at their close because hold(8) was refused
REACH_M = 0.6  # a dropped object farther than this from the tool centre is left to the model
ARMS = ("left", "right")


def validate_rescue_auto(value, review: Mapping) -> dict:
    if not isinstance(value, Mapping) or set(value) - KEYS:
        raise ValueError(f"review.rescue_auto takes {sorted(KEYS)}")
    if review.get("rescue_cell") is not True:
        raise ValueError("review.rescue_auto needs review.rescue_cell: its cells are rescue cells")
    if "sim_truth" not in review:
        raise ValueError("review.rescue_auto needs review.sim_truth: its triggers read the simulator truth")
    if not isinstance(review.get("guard"), Mapping) or review["guard"].get("hold_grip") is not True:
        raise ValueError("review.rescue_auto needs review.guard.hold_grip")
    out = {**DEFAULTS, **{k: v for k, v in value.items() if k != "triggers"}}
    triggers = {**DEFAULT_TRIGGERS, **dict(value.get("triggers") or {})}
    if set(triggers) - set(DEFAULT_TRIGGERS):
        raise ValueError(f"review.rescue_auto.triggers takes {sorted(DEFAULT_TRIGGERS)}")
    for key, item in triggers.items():
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0:
            raise ValueError(f"review.rescue_auto.triggers.{key} must be a finite non-negative number")
    out["triggers"] = triggers
    if type(out["rows"]) is not int or not 1 <= out["rows"] <= MAX_ROWS:
        raise ValueError(f"review.rescue_auto.rows must be 1..{MAX_ROWS}")
    if type(out["max_cells"]) is not int or not 1 <= out["max_cells"] <= 32:
        raise ValueError("review.rescue_auto.max_cells must be 1..32")
    if type(out["cooldown"]) is not int or not 0 <= out["cooldown"] <= 100:
        raise ValueError("review.rescue_auto.cooldown must be 0..100 packets")
    if type(out["probe"]) is not bool:
        raise ValueError("review.rescue_auto.probe must be boolean")
    if type(out["model"]) is not bool:
        raise ValueError("review.rescue_auto.model must be boolean")
    if out["model"] and out["probe"]:
        raise ValueError("review.rescue_auto.model and probe exclude each other")
    return out


# ------------------------------------------------------------------------------------------------ geometry

def _rot(q):
    w, x, y, z = [float(v) for v in q[:4]]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _yaw_quat(angle):
    return [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]


def _eef_for_tcp(tcp, quaternion):
    """The ee link position that puts the tool centre at ``tcp`` under ``quaternion``."""
    return (np.asarray(tcp, dtype=float) - _rot(quaternion) @ np.asarray(TCP_OFFSET)).tolist()


def _clamp_to(start, target, limit):
    """``target`` moved back toward ``start`` so that it lies within ``limit`` of it."""
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    d = target - start
    n = float(np.linalg.norm(d))
    if n <= limit:
        return target.tolist(), n
    return (start + d * (limit / n)).tolist(), limit


def _r(values, digits=4):
    return [round(float(v), digits) for v in values]


def _axis_check(name):
    """``is_axis_aligned(label_A=hammer, axis_A=[-1, 0, 0], world_axis=[1, 0, 0], align_threshold=60)`` → its parts."""
    if not name.startswith("is_axis_aligned("):
        return None
    out = {}
    for key in ("axis_A", "axis_B", "world_axis"):
        found = re.search(key + r"=\[([^\]]*)\]", name)
        if found:
            out[key] = [float(v) for v in found.group(1).split(",")]
    found = re.search(r"label_B=([A-Za-z0-9_]+)", name)
    if found:
        out["label_B"] = found.group(1)
    found = re.search(r"align_threshold=([0-9.]+)", name)
    out["threshold_deg"] = float(found.group(1)) if found else 60.0
    return out if "axis_A" in out and ("world_axis" in out or ("axis_B" in out and "label_B" in out)) else None


def _yaw_delta(truth, label, check):
    """The rotation about the world z axis (rad, signed) that aligns the object's ``axis_A`` with the required axis in
    the horizontal plane, and the current angle between them (deg); None when either axis is vertical."""
    obj = truth["objects"][label]
    have = _rot(obj["quat"]) @ np.asarray(check["axis_A"], dtype=float)
    if "world_axis" in check:
        want = np.asarray(check["world_axis"], dtype=float)
    else:
        other = (truth.get("objects") or {}).get(check["label_B"]) or {}
        if not other.get("quat"):
            return None
        want = _rot(other["quat"]) @ np.asarray(check["axis_B"], dtype=float)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(have, want)) /
                                                 (np.linalg.norm(have) * np.linalg.norm(want) + 1e-12)))))
    have_xy, want_xy = have[:2], want[:2]
    if np.linalg.norm(have_xy) < 0.2 or np.linalg.norm(want_xy) < 0.2:
        return None
    delta = math.atan2(want_xy[1], want_xy[0]) - math.atan2(have_xy[1], have_xy[0])
    delta = (delta + math.pi) % (2 * math.pi) - math.pi
    return {"delta_rad": delta, "angle_deg": angle}


# ------------------------------------------------------------------------------------------------ the cell code

CODE = '''GOALS = {goals}
HOLD = {hold}
NAME = {name!r}
def rescue(api):
    log = []
    for g in GOALS:
        for i in range(g["rows"]):
            try:
                r = api.eef_target(g["arm"], g["pose"], g["gripper"])
            except Exception as e:
                log.append(["refused", g["name"], i, str(e)[:160]])
                return {{"program": NAME, "log": log, "done": False}}
            log.append([g["name"], i, r["executed_rows"], r["state"]["eef"][g["arm"]]["position"]])
    if HOLD:
        try:
            api.hold(HOLD)
        except Exception as e:
            log.append(["refused", "hold", 0, str(e)[:160]])
            return {{"program": NAME, "log": log, "done": False}}
    return {{"program": NAME, "log": log, "done": True}}
'''

PROBE_CODE = '''ARM = {arm!r}
def rescue(api):
    calls = []
    s = api.state()
    calls.append(["state", s["native_step"]])
{locate_shoe}    p = s["eef"][ARM]
    x, y, z = p["position"]
    q = p["quaternion_wxyz"]
    for i in range(3):
        r = api.eef_target(ARM, {{"position": [x, y, z + 0.006 * (i + 1)], "quaternion_wxyz": q}}, "keep")
        calls.append(["eef_target", r["executed_rows"], r["state"]["eef"][ARM]["position"]])
    calls.append(["hold", api.hold(1)["executed_rows"]])
    s = api.state()
    calls.append(["state", s["native_step"]])
{locate_box}    for i in range(3):
        r = api.eef_target(ARM, {{"position": [x, y, z + 0.006 * (2 - i)], "quaternion_wxyz": q}}, "keep")
        calls.append(["eef_target", r["executed_rows"], r["state"]["eef"][ARM]["position"]])
    calls.append(["hold", api.hold(1)["executed_rows"]])
    s = api.state()
    calls.append(["state", s["native_step"]])
    return {{"program": "probe", "calls": len(calls), "log": calls}}
'''


def probe_code(arm, locate):
    return PROBE_CODE.format(arm=arm, locate_shoe='    calls.append(["locate", api.locate("shoe")])\n' if locate else '',
                             locate_box='    calls.append(["locate", api.locate("box")])\n' if locate else '')


# review.rescue_skills: one cell, the primitive's own row budget (oeh_policy.rescue_skills, L3/skill-merge.md).
SKILL_CODE = '''LABEL = {label!r}
ARM = {arm!r}
def rescue(api):
    r = api.{skill}(LABEL, ARM)
    return {{"program": {name!r}, "done": r["passed"], "status": r["status"], "rows_used": r["rows_used"],
             "measures": r["measures"], "error": r["error"]}}
'''


def _goal(name, arm, position, quaternion, gripper, rows):
    return {"name": name, "arm": arm, "pose": {"position": _r(position), "quaternion_wxyz": _r(quaternion, 6)},
            "gripper": gripper, "rows": int(rows)}


def _rows_for(distance, row_m):
    return max(1, min(MAX_ROWS, int(math.ceil(distance / row_m + 1e-9))))


# ------------------------------------------------------------------------------------------------ programs

class Plan:
    """One program's chain of cells for one trigger on one arm. ``next_cell`` writes the next cell's code from the
    packet and the truth at hand, or returns None when the program is over (``why`` says how it ended)."""

    def __init__(self, program, arm, label, trigger, limits, cfg):
        self.program, self.arm, self.label, self.trigger = program, arm, label, trigger
        self.limits, self.cfg = limits, cfg
        self.cells = []  # each cell's authorization id and result
        self.phase = "start"
        self.why = None
        self.started_decision = None

    @property
    def over(self):
        return self.why is not None

    def end(self, why):
        self.why = why

    def summary(self):
        return {"program": self.program, "arm": self.arm, "object": self.label, "trigger": self.trigger,
                "cells": [{k: c.get(k) for k in ("cell_id", "phase", "status", "error_type", "acknowledged_rows", "value")}
                          for c in self.cells], "phase": self.phase, "why": self.why}

    def _arm_now(self, packet):
        now = packet["current_eef"][self.arm]
        return list(now["position"]), list(now["quaternion_wxyz"]), float(now["gripper_command"])

    def next_cell(self, packet, truth):
        if self.over or len(self.cells) >= self.cfg["max_cells"]:
            if not self.over:
                self.end("max_cells")
            return None
        if self.program != "probe" and (not truth or "error" in truth):
            self.end("no_truth")
            return None
        return getattr(self, "_" + self.program)(packet, truth)

    # -- regrip: close again, hold -------------------------------------------------------------------------------
    def _regrip(self, packet, truth):
        if self.cells:
            self.end("done")
            return None
        position, quaternion, _ = self._arm_now(packet)
        goals = [_goal("close", self.arm, position, quaternion, "closed", 1)]
        return self._code("regrip", "closed", goals, 3)

    # -- regrasp: open, lift, approach above, descend, close, hold, lift -----------------------------------------
    def _regrasp(self, packet, truth):
        obj = (truth.get("objects") or {}).get(self.label) or {}
        if not obj.get("pos"):
            self.end("object_missing")
            return None
        position, quaternion, _ = self._arm_now(packet)
        tcp = np.asarray(tool_center({"pos": position, "quat": quaternion}))
        target_obj = np.asarray(obj["pos"][:3], dtype=float)
        far = float(np.linalg.norm(target_obj - tcp))
        env, row = self.limits["correction_max_translation_m"] - MARGIN_M, self.limits["row_max_translation_m"]
        if self.phase == "start":
            if far > REACH_M:
                self.end("object_out_of_reach")
                return None
            self.phase = "open_lift"
            lifted = [position[0], position[1], position[2] + LIFT_M]
            goals = [_goal("open", self.arm, position, quaternion, "open", 1),
                     _goal("lift", self.arm, lifted, quaternion, "open", _rows_for(LIFT_M, row))]
            return self._code("open_lift", "open", goals, 0)
        if self.phase in ("open_lift", "approach"):
            above = target_obj + np.array([0.0, 0.0, ABOVE_M])
            goal_tcp, moved = _clamp_to(tcp, above, env)
            if float(np.linalg.norm(above - tcp)) <= ARRIVED_M:
                self.phase = "descend"
            else:
                self.phase = "approach"
                goals = [_goal("approach", self.arm, _eef_for_tcp(goal_tcp, quaternion), quaternion, "open",
                               _rows_for(moved, row))]
                return self._code("approach", "open", goals, 0)
        if self.phase == "descend":
            grasp = target_obj + np.array([0.0, 0.0, GRASP_DZ])
            goal_tcp, moved = _clamp_to(tcp, grasp, env)
            if float(np.linalg.norm(grasp - tcp)) <= ARRIVED_M:
                self.phase = "close"
            else:
                goals = [_goal("descend", self.arm, _eef_for_tcp(goal_tcp, quaternion), quaternion, "open",
                               _rows_for(moved, row))]
                return self._code("descend", "open", goals, 0)
        if self.phase == "close":
            self.phase = "lift"
            goals = [_goal("close", self.arm, position, quaternion, "closed", 1)]
            return self._code("close", "closed", goals, HOLD_AFTER_CLOSE)
        if self.phase == "lift":
            self.phase = "verify"
            lifted = [position[0], position[1], position[2] + LIFT_M]
            goals = [_goal("lift", self.arm, lifted, quaternion, "closed", _rows_for(LIFT_M, row))]
            return self._code("lift", "closed", goals, 0)
        held = held_object(truth, self.arm, self.cfg["triggers"]["hold_radius_m"])
        self.end("done" if held is not None and held[0] == self.label else "regrasp_missed")
        return None

    # -- prerelease: turn and move the held object before the model lets go --------------------------------------
    def _prerelease(self, packet, truth):
        obj = (truth.get("objects") or {}).get(self.label) or {}
        if not obj.get("pos") or obj.get("qualifies") is None:
            self.end("object_missing")
            return None
        if obj["qualifies"]:
            self.end("done")
            return None
        failing = [name for name, ok in (obj.get("checks") or {}).items() if not ok]
        position, quaternion, _ = self._arm_now(packet)
        tcp = np.asarray(tool_center({"pos": position, "quat": quaternion}))
        env, row = self.limits["correction_max_translation_m"] - MARGIN_M, self.limits["row_max_translation_m"]
        rot_env, rot_row = self.limits["correction_max_rotation_rad"], self.limits["row_max_rotation_rad"]
        axis = next((c for c in (_axis_check(n) for n in failing) if c), None)
        turn = _yaw_delta(truth, self.label, axis) if axis else None
        if turn is not None and abs(turn["delta_rad"]) > 1e-3:
            delta = max(-rot_env, min(rot_env, turn["delta_rad"]))
            new_q = _qmul(_yaw_quat(delta), quaternion)
            goals = [_goal("turn", self.arm, _eef_for_tcp(tcp, new_q), new_q, "closed", _rows_for(abs(delta), rot_row))]
            self.phase = "turn"
            return self._code("turn", "closed", goals, 0,
                              extra={"axis_angle_deg": round(turn["angle_deg"], 1), "delta_rad": round(delta, 3)})
        box = (truth.get("objects") or {}).get("box") or {}
        if any(n.startswith("is_pointA_in_B_functional_bbox(") for n in failing) and box.get("pos"):
            goal = np.array([box["pos"][0], box["pos"][1], tcp[2]], dtype=float)
            goal_tcp, moved = _clamp_to(tcp, goal, env)
            if moved > ARRIVED_M:
                goals = [_goal("centre", self.arm, _eef_for_tcp(goal_tcp, quaternion), quaternion, "closed",
                               _rows_for(moved, row))]
                self.phase = "centre"
                return self._code("centre", "closed", goals, 0, extra={"box_xy_m": round(float(np.linalg.norm(goal - tcp)), 3)})
        self.end("no_program_for_checks")
        return None

    # -- review.rescue_skills: one cell around the primitive -------------------------------------------------------
    def _skill(self, skill):
        if self.cells:
            self.end("done")
            return None
        self.phase = skill
        return {"phase": skill, "rows": rescue_skills.SKILL_ROWS[skill], "gripper": "keep", "extra": {},
                "code": SKILL_CODE.format(label=self.label, arm=self.arm, skill=skill, name=self.program)}

    def _skill_regrasp(self, packet, truth):
        return self._skill("regrasp")

    def _skill_box_approach(self, packet, truth):
        return self._skill("box_approach")

    # -- probe (H3b) ---------------------------------------------------------------------------------------------
    def _probe(self, packet, truth):
        if self.cells:
            self.end("done")
            return None
        self.phase = "probe"
        locate = bool(self.cfg.get("_locate"))
        return {"phase": "probe", "code": probe_code(self.arm, locate), "rows": 8, "gripper": "keep",
                "extra": {"locate": locate}}

    def _code(self, phase, gripper, goals, hold, extra=None):
        rows = sum(g["rows"] for g in goals) + hold
        if rows > self.cfg["rows"]:
            scale = (self.cfg["rows"] - hold) / max(1, sum(g["rows"] for g in goals))
            for g in goals:
                g["rows"] = max(1, int(g["rows"] * scale))
            rows = sum(g["rows"] for g in goals) + hold
        return {"phase": phase, "code": CODE.format(goals=json.dumps(goals), hold=int(hold), name=self.program),
                "rows": int(min(rows, MAX_ROWS)), "gripper": gripper, "extra": extra or {}}


# ------------------------------------------------------------------------------------------- H3e: model chain

REQUIRED_TEXT = (
    "A simulator truth trigger fired ({kind}). Until subgoal.done is true by the simulator's own checks, or chain.cells_left "
    "is 0, answer mode rescue with code: def rescue(api) using api.state(), api.eef_target(arm, {{'position': [x, y, z], "
    "'quaternion_wxyz': [w, x, y, z]}}, gripper='keep'|'open'|'closed') and api.hold(n) with n <= {hold}. Each cell may use "
    "up to {rows} rows (steps); each eef_target row moves at most {row_m} m / {row_rad} rad; targets stay within {env_m} m / "
    "{env_rad} rad of the arm pose at the cell start (the envelope does not renew within a cell; your next cell starts a "
    "new one, so a long move is a chain of cells). Poses are in the world frame shared by truth and api.state(). "
    "truth.objects.*.pos is the object's centre; truth.tcp[arm] is the fingers' centre (arm position + 0.15 m along the "
    "arm frame's x axis): to grasp, bring truth.tcp onto the object centre, then gripper 'closed' and hold about 5 rows. "
    "OpenWAM does not run between your cells; each new packet carries the truth after your last cell in "
    "rescue_cell.required.truth and its result in rescue_cell.last_result. Set assessment.execution_status failed and "
    "intent_status misaligned: the rescue takes over. The subgoal: the object qualifies by the task's checks (in the box, "
    "aligned) and the gripper is open again.")


class ModelPlan:
    """One truth trigger's chain of model-written cells (``review.rescue_auto.model``): the harness asks, the model writes,
    the truth says when the subgoal is done."""
    program = "model"

    def __init__(self, arm, label, trigger, cfg):
        self.arm, self.label, self.trigger, self.cfg = arm, label, trigger, cfg
        self.cells = []
        self.phase = "model"
        self.why = None
        self.started_decision = None
        self.declined = 0  # answers that were not mode rescue while required

    @property
    def over(self):
        return self.why is not None

    def end(self, why):
        self.why = why

    def summary(self):
        return {"program": self.program, "arm": self.arm, "object": self.label, "trigger": self.trigger,
                "cells": [{k: c.get(k) for k in ("cell_id", "decision", "status", "error_type", "acknowledged_rows",
                                                 "value", "reason")} for c in self.cells],
                "phase": self.phase, "why": self.why, "declined": self.declined}

    def subgoal(self, truth):
        obj = ((truth or {}).get("objects") or {}).get(self.label) or {}
        arm = ((truth or {}).get("arms") or {}).get(self.arm) or {}
        opening = arm.get("opening")
        released = opening is not None and float(opening) >= 0.8
        return {"object": self.label, "arm": self.arm, "qualifies": obj.get("qualifies"), "checks": obj.get("checks"),
                "gripper_open": released, "done": obj.get("qualifies") is True and released}


def _required_view(plan, packet, truth, cfg, limits):
    arms = (truth or {}).get("arms") or {}
    objects = (truth or {}).get("objects") or {}
    shown = {k: v for k, v in objects.items() if k in (plan.label, "box") or not v.get("missing")}
    tcp = {arm: [round(float(x), 4) for x in tool_center(arms[arm])] for arm in arms if arms[arm].get("pos")}
    cells_left = max(0, cfg["max_cells"] - len(plan.cells))
    last = plan.cells[-1] if plan.cells else None
    return {"trigger": plan.trigger, "subgoal": plan.subgoal(truth),
            "truth": {"native_step": (truth or {}).get("native_step", packet.get("native_step")), "objects": shown,
                      "arms": arms, "tcp": tcp, "tcp_offset_m": list(TCP_OFFSET)},
            "chain": {"cells_used": len(plan.cells), "max_cells": cfg["max_cells"], "cells_left": cells_left,
                      "last_cell": {k: last.get(k) for k in ("cell_id", "status", "error_type", "acknowledged_rows",
                                                              "reason")} if last else None},
            "instructions": REQUIRED_TEXT.format(kind=plan.trigger["kind"], hold=limits["correction_max_steps"],
                                                 rows=cfg["_rescue_cell_rows"], row_m=limits["row_max_translation_m"],
                                                 row_rad=limits["row_max_rotation_rad"],
                                                 env_m=limits["correction_max_translation_m"],
                                                 env_rad=limits["correction_max_rotation_rad"])}


def _assessment(plan, packet):
    text = f"simulator truth ({plan.trigger['kind']}): {json.dumps(plan.trigger.get('measured'))[:300]}"
    return {"task_progress": {"verified_completed": [], "currently_attempting": f"{plan.program} on the {plan.arm} arm",
                              "remaining": []},
            "current_subgoal": f"program rescue {plan.program}: {plan.label} with the {plan.arm} arm",
            "execution_status": "uncertain", "execution_evidence": text,
            "expected_next_intent": f"{plan.program} ({plan.phase})", "predicted_next_intent": "OpenWAM's own chunk",
            "intent_status": "misaligned", "intent_evidence": text}


class RescueAuto:
    """The runtime's program rescue: triggers at every packet, cells on the teacher's turn. On the runtime's loop."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.cfg = dict(runtime.cfg["review"]["rescue_auto"])
        self.cfg["_locate"] = runtime.cfg["review"].get("rescue_progress") is not None
        self.triggers = TruthTriggers(self.cfg["triggers"])
        self.plan = None  # the active program chain
        self.fired = None  # (request_id, {kind: measured}) of the packet at hand
        self.truth = None  # the truth handed with it
        self.cooldown = {}  # (kind, arm) -> decision index until which it stays quiet
        self.plans = []  # every finished plan's summary
        self.counts = {"triggers": 0, "plans": 0, "cells": 0, "skipped": 0}
        self.probed = False
        self.next_id = 0
        self.required = None  # (request_id, view) while a model chain asks for a cell on the packet at hand
        skills = rescue_skills.config(runtime.cfg)  # review.rescue_skills: these primitives replace their template programs
        self.skills = frozenset(skills["primitives"]) if skills else frozenset()
        self.directory = runtime.output / "teacher" / "rescue" / "auto"
        self.directory.mkdir(parents=True, exist_ok=True)

    def identity(self):
        return {"schema": SCHEMA, **{k: v for k, v in self.cfg.items() if not k.startswith("_")},
                "programs": list(PROGRAMS),
                **({"skills": sorted(self.skills)} if self.skills else {})}

    def _program(self, program):
        """The program a trigger asks for: its primitive when review.rescue_skills lists one, else the template."""
        skill = {"regrasp": "regrasp", "prerelease": "box_approach"}.get(program)
        return f"skill_{skill}" if skill in self.skills else program

    def summary(self):
        return {**self.counts, "plans": len(self.plans), "active": self.plan.summary() if self.plan else None}

    # -- at every packet (runtime._review_wake) ----------------------------------------------------------------
    def at_packet(self, packet, truth):
        fired = self.triggers.at_packet(packet, truth)
        self.fired, self.truth = (packet["request_id"], fired), truth
        if fired:
            self.counts["triggers"] += 1
            self.runtime.emit("rescue_auto_trigger", {"request_id": packet["request_id"], "decision": packet["decision"],
                                                      "native_step": packet.get("native_step"), "fired": fired})

    # -- on the teacher's turn (review_rescue_cell.before_model) -------------------------------------------------
    def _choose(self, packet, fired, truth):
        """The program a packet's triggers ask for, or None."""
        decision = packet["decision"]
        if self.cfg["probe"] and not self.probed:
            self.probed = True
            return Plan("probe", "right", None, {"kind": "probe", "measured": None}, self.runtime.method.limits, self.cfg)
        if not fired or not truth:
            return None
        if "truth_release_check" in fired:
            measured = fired["truth_release_check"]
            for arm, item in measured["arms"].items():
                if self.cooldown.get((self._program("prerelease"), arm), -1) > decision:
                    continue
                return Plan(self._program("prerelease"), arm, item["object"],
                            {"kind": "truth_release_check", "measured": {"arms": {arm: item}, "why": measured["why"]}},
                            self.runtime.method.limits, self.cfg)
        if "truth_carry_slip" in fired:
            for arm, item in fired["truth_carry_slip"]["arms"].items():
                program = self._program("regrasp" if item["object_to_tcp_m"] > DROPPED_M else "regrip")
                if self.cooldown.get((program, arm), -1) > decision:
                    continue
                return Plan(program, arm, item["object"], {"kind": "truth_carry_slip", "measured": {"arms": {arm: item}}},
                            self.runtime.method.limits, self.cfg)
        return None

    def _skip(self, packet, plan, why):
        self.counts["skipped"] += 1
        self.runtime.emit("rescue_auto_skipped", {"request_id": packet["request_id"], "decision": packet["decision"],
                                                  "program": plan.program, "arm": plan.arm, "why": why})

    # -- H3e: the model writes the chain -------------------------------------------------------------------------
    def required_for(self, packet):
        """The ``rescue_cell.required`` view of this packet while a model chain is active, else None."""
        if self.required is not None and self.required[0] == packet["request_id"]:
            return self.required[1]
        return None

    def model_cell(self, brain, packet, cell):
        """A model-written cell started on a required packet: it belongs to the chain."""
        plan = self.plan
        if plan is None or not isinstance(plan, ModelPlan):
            return
        self.counts["cells"] += 1
        plan.cells.append({"cell_id": cell.cell_id, "status": None, "decision": packet["decision"],
                           "native_step": self.runtime.gate.step, "rows": cell.row_budget})
        self.runtime.emit("rescue_auto_cell", {"request_id": packet["request_id"], "decision": packet["decision"],
                                               "native_step": self.runtime.gate.step, "cell_id": cell.cell_id,
                                               "program": "model", "phase": "model", "rows": cell.row_budget})

    def model_declined(self, packet):
        plan = self.plan
        if isinstance(plan, ModelPlan):
            plan.declined += 1

    def _model_turn(self, brain, packet):
        from .review_rescue_cell import _unavailable
        runtime = self.runtime
        fired = self.fired[1] if self.fired and self.fired[0] == packet["request_id"] else {}
        truth = runtime.sim_truth_latest if runtime.sim_truth_latest else self.truth
        plan = self.plan
        self.required = None
        if plan is not None:
            result = getattr(brain, "_rescue_result", None)  # left for _show: the model sees it as last_result
            if result is not None and plan.cells and plan.cells[-1].get("status") is None \
                    and result.get("cell_id") == plan.cells[-1]["cell_id"]:
                plan.cells[-1].update({k: result.get(k) for k in ("status", "error_type", "acknowledged_rows", "value",
                                                                     "reason", "native_step")})
            if plan.subgoal(truth)["done"]:
                plan.end("subgoal_done")
            elif len(plan.cells) >= self.cfg["max_cells"]:
                plan.end("max_cells")
            elif packet.get("remaining_steps", 0) <= 2:
                plan.end("no_native_steps")
            elif plan.declined >= 2:
                plan.end("model_declined")
            else:
                reason = _unavailable(brain, packet, after_cell_ok=True)
                if reason is not None:
                    plan.end(f"unavailable: {reason}"[:200])
            if plan.over:
                self._finish(brain, packet)
                return None
        else:
            if not fired or not truth or "error" in truth:
                return None
            plan = self._choose_model(packet, fired)
            if plan is None:
                return None
            self.plan = plan
            plan.started_decision = packet["decision"]
            self.counts["plans"] += 1
            runtime.emit("rescue_auto_plan", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              "native_step": packet.get("native_step"), **plan.summary()})
        view = _required_view(plan, packet, truth, {**self.cfg, "_rescue_cell_rows": self._cell_rows()},
                              runtime.method.limits)
        self.required = (packet["request_id"], view)
        runtime.emit("rescue_auto_required", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              "native_step": packet.get("native_step"), "cells_used": len(plan.cells),
                                              "subgoal": view["subgoal"]})
        return None

    def _cell_rows(self):
        from .review_rescue_cell import max_rows
        return max_rows(self.runtime.cfg)

    def _choose_model(self, packet, fired):
        decision = packet["decision"]
        for kind in ("truth_carry_slip", "truth_release_check"):
            measured = fired.get(kind)
            if not measured:
                continue
            for arm, item in (measured.get("arms") or {}).items():
                if self.cooldown.get(("model", arm), -1) > decision:
                    continue
                trigger = {"kind": kind, "measured": {"arms": {arm: item}}}
                if "why" in measured:
                    trigger["measured"]["why"] = measured["why"]
                return ModelPlan(arm, item["object"], trigger, self.cfg)
        return None

    async def take(self, brain, ctx, packet):
        """Start or continue a program on this packet. 'motion': the packet is the cell's. 'ended': the chain is over
        on this packet (its summary is the model's, with the packet). None: nothing to do."""
        from .review_rescue_cell import RescueCell
        runtime = self.runtime
        if self.cfg["model"]:
            return self._model_turn(brain, packet)
        fired = self.fired[1] if self.fired and self.fired[0] == packet["request_id"] else {}
        truth = self.truth if self.fired and self.fired[0] == packet["request_id"] else None
        if self.plan is not None:
            # A cell of the chain ended on this packet (brain._rescue_result): fold it in, plan the next.
            result = getattr(brain, "_rescue_result", None)
            if result is not None and self.plan.cells and self.plan.cells[-1].get("status") is None:
                self.plan.cells[-1].update({k: result.get(k) for k in ("status", "error_type", "acknowledged_rows",
                                                                         "value", "reason", "native_step")})
                brain._rescue_result = None
                if result.get("status") != "completed" or not (result.get("value") or {}).get("done", True):
                    self.plan.end(f"cell_{result.get('status')}")
        elif self.plan is None:
            self.plan = self._choose(packet, fired, truth)
            if self.plan is None:
                return None
            self.plan.started_decision = packet["decision"]
            self.counts["plans"] += 1
            runtime.emit("rescue_auto_plan", {"request_id": packet["request_id"], "decision": packet["decision"],
                                              "native_step": packet.get("native_step"), **self.plan.summary()})
        plan = self.plan
        cell_spec = None
        if not plan.over:
            if packet.get("remaining_steps", 0) <= 2:
                plan.end("no_native_steps")
            else:
                cell_spec = plan.next_cell(packet, truth if truth is not None else runtime.sim_truth_latest)
        if cell_spec is None:
            return self._finish(brain, packet)
        rows = min(cell_spec["rows"], runtime.cfg["native_step_limit"] - runtime.gate.step)
        if rows < 1:
            plan.end("no_native_steps")
            return self._finish(brain, packet)
        self.next_id += 1
        cell_id = f"auto-{packet['decision']:04d}-{self.next_id}"
        arguments = {"request_id": packet["request_id"], "mode": "rescue", "steps": int(rows),
                     "reason": f"program rescue {plan.program} ({cell_spec['phase']}) on the {plan.arm} arm, from "
                               f"the simulator truth trigger {plan.trigger['kind']}",
                     "assessment": _assessment(plan, packet)}
        try:
            cell = RescueCell(brain, packet, cell_spec["code"], arguments, f"auto:{cell_id}", None, cell_id=cell_id,
                              exempt=("handback",), skills="program" if plan.program.startswith("skill_") else None)
        except (ValueError, RuntimeError, OSError) as exc:
            plan.end(f"cell_start_failed: {type(exc).__name__}: {exc}"[:200])
            return self._finish(brain, packet)
        self.counts["cells"] += 1
        plan.cells.append({"cell_id": cell_id, "phase": cell_spec["phase"], "status": None, "rows": int(rows),
                           "decision": packet["decision"], "native_step": runtime.gate.step, **cell_spec.get("extra", {})})
        runtime.emit("rescue_auto_cell", {"request_id": packet["request_id"], "decision": packet["decision"],
                                          "native_step": runtime.gate.step, "cell_id": cell_id, "program": plan.program,
                                          "phase": cell_spec["phase"], "rows": int(rows), **cell_spec.get("extra", {})})
        brain._rescue_cell = cell
        status = await cell.run_turn(ctx, packet)
        if status == "motion":
            return "motion"
        # Over without a row on its own packet: fold the result in and go on with the chain on this same packet.
        return await self.take(brain, ctx, packet)

    def _finish(self, brain, packet):
        plan, self.plan = self.plan, None
        if plan is None:
            return None
        if plan.why in (None,):
            plan.end("done")
        summary = plan.summary()
        summary["started_decision"], summary["ended_decision"] = plan.started_decision, packet["decision"]
        self.plans.append(summary)
        self.cooldown[(plan.program, plan.arm)] = packet["decision"] + self.cfg["cooldown"]
        path = self.directory / f"plan-{len(self.plans):03d}.json"
        path.write_bytes(encoded(summary))
        self.runtime.emit("rescue_auto_result", {"request_id": packet["request_id"], "decision": packet["decision"],
                                                 "native_step": packet.get("native_step"),
                                                 "artifact": str(path.relative_to(self.runtime.output)), **summary})
        if plan.cells:
            # The model's view: one result for the chain, in rescue_cell.last_result.
            last = getattr(brain, "_rescue_result", None) or {}
            brain._rescue_result = {**last, "cell_id": plan.cells[-1]["cell_id"], "status": plan.why,
                                    "auto": {"trigger": plan.trigger["kind"], "program": plan.program, "arm": plan.arm,
                                             "object": plan.label, "cells": len(plan.cells), "why": plan.why,
                                             "phases": [c["phase"] for c in plan.cells]},
                                    "scope": "program rescue from the simulator truth; whether it helped is not verified"}
            brain._rescue_after_cell = True
        return "ended"

    def after_primitive(self, cell, entry):
        """A program cell's executed primitive: the truth right after it beside the target (H3b's check)."""
        truth = self.runtime.sim_truth_latest
        record = {"cell_id": cell.cell_id, "sequence": entry.get("sequence"), "method": entry.get("method"),
                  "executed_rows": entry.get("executed_rows"), "native_step": self.runtime.gate.step, "truth": None}
        if truth and "error" not in truth:
            arms = truth.get("arms") or {}
            record["truth"] = {"native_step": truth.get("native_step"),
                               "arms": {arm: {"pos": arms[arm].get("pos"), "opening": arms[arm].get("opening")}
                                        for arm in arms}}
            target = entry.get("target") or {}
            for arm in ARMS:
                if arm in target and arm in arms and arms[arm].get("pos"):
                    record.setdefault("target_error_m", {})[arm] = round(float(np.linalg.norm(
                        np.asarray(target[arm]["position"], dtype=float) - np.asarray(arms[arm]["pos"][:3]))), 4)
        self.runtime.emit("rescue_auto_truth_check", plain(record))
