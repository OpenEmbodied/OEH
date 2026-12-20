"""fold_clothes' interface for a program (experiments/review-ladder/L3N/round6-fix-design.md, fold F1): ``fold_sleeve_obs`` picks an extended
sleeve's cuff off the table and lays it on the opposite chest; ``fold_hem_obs`` (fold F2, round 7) takes the hem's two corners with both hands
at once and lays them up toward the shoulders.

A tool a program calls when it chooses to: it does not decide when, which side or whether the sleeve counts as folded. It reads ``api.locate``
('garment': oeh_policy.perception.garment_locate, the head camera) and the arm's own state, nothing else: no truth, no task check. It returns
what it read and did: ``status``, the readings, ``rows``.

What it does (the scripted skill v3, fold-f1/fold_sleeve.py; 24 scripted trials 2026-11-03, see round6-fix-design.md):

- the hand opens and holds still; the garment is read where the hand is. Only when the garment is not seen, or the hand's tool centre is
  within HAND_NEAR of the cuff it read (the hand may hide it), the hand lifts straight up and goes to the start pose, and the garment is read
  again (v2: an area rule for "hidden" fired on garments merely smaller after the other sleeve was folded; reads in place were within 1.5 cm);
- the cuff is the garment's farthest end on that side (the reading's tip); the target is the opposite chest in the garment's own frame
  (fixed at the attempt's first reading): CHEST_ACROSS of the other sleeve's first reach across the middle, CHEST_UP of the way from hem to
  collar;
- above the cuff, down to pinch height, close, lift to carry height, carry over a midpoint, lower, open, rise RISE_M; read the garment again.
  It does not send the arm home (the task scores the garment only with both arms home and hands open; that is the caller's).
"""
from __future__ import annotations

import math

import numpy as np

SKILL_ROWS = 160  # the 24 v3 trials used 68 to 74 rows; clearing the view adds about 55 (v1)
ARM_Q = {"left": [0.67, -0.21, 0.66, 0.25], "right": [0.31, -0.62, 0.29, 0.65]}  # OpenWAM's own cuff-grasp wrists (frames, f-r4-rg1 / f-r5-sg0ok)
HOME = {"left": [-0.30, -0.202, 0.922], "right": [0.30, -0.202, 0.922]}          # the start pose's tool centres: out of the head view of the cloth
Z_CLEAR, Z_PINCH, Z_CARRY, Z_DROP = 0.88, 0.772, 0.80, 0.785
RISE_M = 0.06
HAND_NEAR = 0.08
HOME_NEAR = 0.05  # fold_hem_obs: a hand this near its HOME (x, y) is out of the head view of the cloth
CHEST_ACROSS, CHEST_UP = 0.30, 0.62  # the opposite chest in the garment frame: 0.30 x the first reading's other sleeve reach across the middle,
                                     # 62 % of the way from hem to collar (truth of f-r4-rg1 at step 0: right_chest (0.079, 0.071), reach 0.26)


# fold_hem_obs (fold F2, round 7): both hands take the hem's two corners at once and lay them toward the shoulders.
HEM_ROWS = 160
HEM_Q = {"left": [0.691, -0.147, 0.688, 0.166], "right": [0.385, -0.592, 0.361, 0.609]}  # OpenWAM's own hem-grasp wrists (round 6
                                                                                     # standard g1, steps 226-238, both closing)
HEM_IN_M, HEM_UP_IN_M = 0.025, 0.015  # pinch this far in from a hem corner (across, and up the garment) so the fingers close on cloth
HEM_UP = 0.65  # the corners go this share of the first reading's y_span up the garment. The task checks each hem within -0.095..+0.17 m
               # of its shoulder along y. Offline on round 6 random g1/g2 (head frames at step 0, 345, 255): corners read within 1.0-1.7 cm of
               # the truth's hem points at step 0, span 0.345-0.353 m; 0.55 put the targets 4-5 cm below the shoulders, 0.65 about 1 cm, the
               # middle of the checked range less the cloth's pull-back


class _Stop(Exception):
    """The interface stops here; the text is the status."""


def _brief(reading):
    if reading is None or "garment" not in reading:
        return {"status": "not_seen"}
    g = reading["garment"]
    return {"status": "seen", "confidence": reading.get("confidence"), "area_px": g.get("area_px"), "y_span": g.get("y_span"),
            "sides": g.get("sides"), "hem": g.get("hem")}


def fold_sleeve_obs(api, side, arm=None, budget=SKILL_ROWS):
    """Lay the ``side`` sleeve ('left' or 'right') on the opposite chest with ``arm`` (default the sleeve's side)."""
    if side not in ("left", "right") or arm not in (None, "left", "right"):
        raise ValueError("fold_sleeve_obs: side is 'left' or 'right', arm None, 'left' or 'right'")
    return _run(api, budget, lambda out: _fold(api, side, arm or side, out))


def _run(api, budget, body, skill="fold_sleeve_obs"):
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    out = {"skill": skill, "status": None, "rows": 0, "error": None, "moves": []}
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    api._skill_budget, api._skill_used, api._skill_primitives = (budget if remaining is None else min(budget, remaining)), 0, 0
    try:
        try:
            out["status"] = body(out)
        except _Stop as stop:
            out["status"] = str(stop)
        except BudgetExhausted as exc:
            out.update(status="budget_exhausted", error=str(exc))
        except (SkillRefused, SkillBlocked) as exc:
            out.update(status="refused", error=str(exc)[:400])
    finally:
        out["rows"] = api._skill_used
        api._skill_budget = None
        api._skill_used += used
        api._skill_primitives += primitives
    out["remaining_rows"] = api._state().get("remaining_rows")
    return out


def _fold(api, side, arm, out):
    out.update(side=side, arm=arm, cleared_view=False)

    def move(tag, xyz, gripper="keep", path=None, q=None):
        r = api.move_to(arm, {"position": [float(v) for v in xyz], "quaternion_wxyz": q or ARM_Q[arm]}, gripper=gripper,
                        path=[[float(v) for v in p] for p in path] if path else None)
        out["moves"].append({"tag": tag, "reached": r["reached"], "rows": r["rows"], "err_m": round(float(r["ik_error"]["position_m"]), 4),
                             "refused": r["refused"], "blocked": r["blocked"]})
        return r

    api._hold(2, gripper="open", arm=arm)
    before = api.locate("garment")
    now = np.asarray(api._tcp(arm), dtype=float)
    seen = before is not None and "garment" in before
    near = seen and math.dist(now[:2], before["garment"]["sides"][side]["tip_xy"]) < HAND_NEAR
    if not seen or near:
        out["in_place_read"] = _brief(before)
        move("lift_open", [now[0], now[1], Z_CLEAR], gripper="open")
        move("clear_view", HOME[arm], gripper="open")
        out["cleared_view"] = True
        before = api.locate("garment")
    out["before"] = _brief(before)
    if before is None or "garment" not in before:
        raise _Stop("garment_not_seen")
    g = before["garment"]
    tip = g["sides"][side]["tip_xy"]
    frame, first = g["frame"], g["first"]
    reach0 = first["reach_m"]["right" if side == "left" else "left"]
    y0, y1 = first["y_span"]
    xg, yg = (1 if side == "left" else -1) * CHEST_ACROSS * reach0, y0 + CHEST_UP * (y1 - y0)
    target = (np.asarray(frame["center"]) + xg * np.asarray(frame["ax"]) + yg * np.asarray(frame["ay"])).tolist()
    out["tip_xy"], out["target_xy"] = [round(float(v), 4) for v in tip], [round(float(v), 4) for v in target]
    move("above_cuff", [tip[0], tip[1], Z_CLEAR], gripper="open")
    move("down_cuff", [tip[0], tip[1], Z_PINCH], gripper="open")
    api._hold(4, gripper="closed", arm=arm)  # a grip starts only through a gripper field
    move("lift_cuff", [tip[0], tip[1], Z_CARRY], gripper="closed")
    mid = [(tip[0] + target[0]) / 2, (tip[1] + target[1]) / 2, Z_CARRY + 0.01]
    move("carry", [target[0], target[1], Z_CARRY], gripper="closed", path=[mid])
    move("lower", [target[0], target[1], Z_DROP], gripper="closed")
    api._hold(2, gripper="open", arm=arm)
    now = np.asarray(api._tcp(arm), dtype=float)
    move("rise", [now[0], now[1], now[2] + RISE_M], gripper="open")
    after = api.locate("garment")
    out["after"] = _brief(after)
    return "read" if after is not None and "garment" in after else "garment_not_seen_after"


def fold_hem_obs(api, budget=HEM_ROWS):
    """Fold the hem up: both hands take its two corners (the garment reading's hem corners) at once and lay them HEM_UP of the garment's
    first span toward the collar, then rise and read again. Both arms move in the same rows (api.move_both)."""
    return _run(api, budget, lambda out: _hem(api, out), skill="fold_hem_obs")


def _hem(api, out):
    out.update(cleared_view=False)
    arms = ("left", "right")

    def both(tag, xyz, gripper):
        r = api.move_both({arm: {"position": [float(v) for v in xyz[arm]], "quaternion_wxyz": HEM_Q[arm]} for arm in arms},
                          gripper={arm: gripper for arm in arms})
        out["moves"].append({"tag": tag, "rows": r["rows"], "refused": r["refused"],
                             **{arm: {"reached": r[arm]["reached"], "err_m": round(float(r[arm]["ik_error"]["position_m"]), 4),
                                      "blocked": r[arm]["blocked"]} for arm in arms}})
        return r

    def hold_both(steps, gripper):  # skill_hold takes one arm; both hands in one decision, each where it is (round-7 trial 1: refused)
        eef = api._state()["eef"]
        api._eef2({arm: (eef[arm]["position"], eef[arm]["quaternion_wxyz"], gripper) for arm in arms}, steps)

    hold_both(2, "open")
    now = {arm: np.asarray(api._tcp(arm), dtype=float) for arm in arms}
    # the corners are read with both hands home: round-7 trials (head frames after the sleeve program, an arm over the garment's
    # side) read a corner 3-8 cm inward of the truth's hem point, 1-1.8 cm with the hands home; home before the hem fold is harmless
    if any(math.dist(now[arm][:2], HOME[arm][:2]) > HOME_NEAR for arm in arms):
        both("lift_open", {arm: [now[arm][0], now[arm][1], Z_CLEAR] for arm in arms}, "open")
        both("clear_view", HOME, "open")
        out["cleared_view"] = True
    before = api.locate("garment")
    out["before"] = _brief(before)
    if before is None or "hem" not in before.get("garment", {}):
        raise _Stop("garment_not_seen")
    g = before["garment"]
    ax, ay = np.asarray(g["frame"]["ax"]), np.asarray(g["frame"]["ay"])
    y0, y1 = g["first"]["y_span"]
    up = HEM_UP * (y1 - y0)
    grasp, target = {}, {}
    for arm, sgn in (("left", -1.0), ("right", 1.0)):
        corner = np.asarray(g["hem"][arm]["corner_xy"])
        grasp[arm] = corner - sgn * HEM_IN_M * ax + HEM_UP_IN_M * ay
        target[arm] = grasp[arm] + up * ay
    out["corners_xy"] = {arm: g["hem"][arm]["corner_xy"] for arm in arms}
    out["grasp_xy"] = {arm: [round(float(v), 4) for v in grasp[arm]] for arm in arms}
    out["target_xy"] = {arm: [round(float(v), 4) for v in target[arm]] for arm in arms}
    at = lambda pts, z: {arm: [pts[arm][0], pts[arm][1], z] for arm in arms}
    both("above_hem", at(grasp, Z_CLEAR), "open")
    both("down_hem", at(grasp, Z_PINCH), "open")
    hold_both(4, "closed")  # a grip starts only through a gripper field
    both("lift_hem", at(grasp, Z_CARRY), "closed")
    both("carry_mid", at({arm: (grasp[arm] + target[arm]) / 2 for arm in arms}, Z_CARRY + 0.02), "closed")
    both("carry", at(target, Z_CARRY), "closed")
    both("lower", at(target, Z_DROP), "closed")
    hold_both(2, "open")
    now = {arm: np.asarray(api._tcp(arm), dtype=float) for arm in arms}
    both("rise", {arm: [now[arm][0], now[arm][1], now[arm][2] + RISE_M] for arm in arms}, "open")
    after = api.locate("garment")
    out["after"] = _brief(after)
    return "read" if after is not None and "garment" in after else "garment_not_seen_after"
