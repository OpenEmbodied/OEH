"""make_toast's interfaces for a program (experiments/review-ladder/toast/README.md): ``place_in_opening`` sets the slice a hand holds into one of
the toaster's two openings, ``verify_after_release`` reads what the openings hold.

Tools a program calls when it chooses to: they do not decide when, which slice or whether the episode is won. ``side`` is the caller's; without
it the free opening is taken. They read ``api.locate`` (the toaster and slice locate, oeh_policy.perception.toast_locate, one observation with
the hands still) and the arms' own state, nothing else: no truth, no task check. They return what they observed: ``status``, the readings,
``rows``.

What ``place_in_opening`` does (all-tasks/make_toast.md §4 S1, §9; R08 and OpenWAM alone: every one of 19 releases OpenWAM brought to the
toaster went to the right-hand opening or its middle wall, released 4-9 cm over the floor):

- the openings are read (the head camera's outline of the toaster against the published outlines); the opening is ``side`` or the one
  read free; one read occupied is refused unless ``force``;
- the slice in the hand is read on the hand's pinch plane (the fingers pinch it, so its middle plane is across the fingers' line through the
  tool centre): its edges, middle and lowest corner;
- the hand is turned so the slice stands upright with its long edge along the opening (the turn is the one between the slice as read and
  the slice as wanted, applied to the hand: in-hand rotation included) and brought over the opening, the slice's bottom HOVER_M over the rim;
  the slice is read again there and the place corrected once;
- lowered in steps of STEP_M until the arm no longer follows (something holds the slice) or the slice's bottom reaches the floor; stopped
  while the bottom is still at the opening's rim: up, a few mm across or up to RESEAT's 1.2 cm along, down again (PR #213's reseat,
  all-tasks §9), the deepest kept;
- up BACK_OFF_M, let go, the hand straight up RISE_M (not sideways: the fingers swing open across the opening), read again.

``verify_after_release`` reads with the hands still: per opening ``in_slot`` (bread in it, not higher than a slice resting on its floor),
``high`` (bread standing over that: caught at the rim or on another slice), ``empty`` or ``unknown``; slices loose on the table or the toaster.
``unknown`` is not ``in_slot``.

No constant here is a toaster model's: the openings' size, rim and floor come from the reading (published outlines); the rest are the slice's
(published size, through the reading), the robot's and the table's.
"""
from __future__ import annotations

import math

import numpy as np

from .perception import toast_geometry as geo  # no cv2: the policy environment has none

TABLE_Z = 0.765
SKILL_ROWS = 260
VERIFY_ROWS = 40
HOVER_M = 0.035  # the slice's bottom this far over the rim before the descent
CARRY_CLEAR_M = 0.03  # over the hover height while the hand turns and crosses
STEP_M = 0.008  # one step down (all-tasks §4: <= 1 cm)
STALL_STEPS = 2
SEAT_PAST_M = 0.004  # the last step's target: the bottom this far under the floor (contact, not a stop short of it)
CAUGHT_M = 0.015  # stopped with the bottom over (rim - this): caught at the opening, not in it
# along, across the opening (m), tried in turn while rows last: the outline's error along an opening reaches 1-2 cm on the long-bodied toaster
# (R08 starts, toast/README.md), across stays within the opening's play
RESEAT = ((0.004, 0.0), (-0.004, 0.0), (0.0, 0.003), (0.0, -0.003), (0.008, 0.0), (-0.008, 0.0), (0.012, 0.0), (-0.012, 0.0))
RESEAT_UP_M = 0.01
WRIST_FOR_PLACE = False  # the wrist camera's refinement of the openings (toast_locate) kept out of the place until it is shown to help
RESERVE_ROWS = 95  # no further reseat with fewer rows than this left: back to the deepest try, the release, the rise and the read (75-85 rows on the fake)
BACK_OFF_M = 0.003
RISE_M = 0.15  # the hand this far up before the read: clear of the head camera's view of the openings
CORRECT_M, CORRECT_DEG = 0.003, 2.0  # the second read corrects the place when off by more than these
TURN_MAX_DEG = 80.0
HOLD_OPENING = 0.6  # a public opening at most this is a closed hand (the rate-limited command)
HELD_OPENING = 0.05  # under a closed command: 0 on nothing or after a slip, above this on something (an aid, not a width)
HAND_OVER_TABLE_M = 0.08
SURE = 0.4
GRIP_FROM_TOP_M = 0.02  # an unread slice: assumed pinched this far under its top edge, edges along the hand
SLICE_H = 0.116  # the published slice (11.7 x 11.6 x 1.18 cm, Rigid/bread/00000): used only when the slice is not read
STALL = 0.3  # a step down that moved the tool centre less than this share of STEP_M: the slice is held up
SPEED_FREE, SPEED_CARRY, SPEED_FINE = 0.016, 0.012, 0.005
SETTLE_M, SETTLE_RAD = 0.0005, 0.003
SETTLE_HOLDS = 3
HOLDS = 2
STILL_M, STILL_RAD = 0.002, 0.01
BLOCKED_AFTER = 2
NEAR_SLOT_M = 0.20
ARMS = ("left", "right")


class _Stop(Exception):
    """The interface stops here; the text is the status."""


def _geom():
    from .rescue_skills import geom
    return geom


def _angle(a, b):
    from .rescue_skills import angle_between
    return angle_between(a, b)


def _settle(api, arm):
    from .rescue_skills import SkillBlocked
    for _ in range(SETTLE_HOLDS):
        was, used = api._state()["eef"][arm], api._skill_used
        api._hold(2)
        if api._skill_used == used:
            raise SkillBlocked("a hold ran no rows")
        now = api._state()["eef"][arm]
        if math.dist(was["position"], now["position"]) < SETTLE_M and _angle(was["quaternion_wxyz"], now["quaternion_wxyz"]) < SETTLE_RAD:
            return


def _go(api, arm, tcp, quat, gripper, speed, tolerance_m=0.003, max_primitives=40):
    """Toward a tool centre target at ``speed`` m a row, each primitive from the measured pose: reached, residual, blocked (rescue_hang._go)."""
    from .rescue_skills import quat_from_rotvec, quat_mul, rotvec_between
    goal = _geom().link_for_tcp(tcp, quat)
    limits = api.limits
    lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
    still, before, dist = 0, None, float("inf")
    for _ in range(max_primitives):
        now = api._state()["eef"][arm]
        p, q = np.asarray(now["position"], dtype=float), np.asarray(now["quaternion_wxyz"], dtype=float)
        if before is not None:
            still = still + 1 if float(np.linalg.norm(p - before[0])) < STILL_M and _angle(before[1], q) < STILL_RAD else 0
        before = (p, q)
        dp = goal - p
        dist = float(np.linalg.norm(dp))
        rv = rotvec_between(q, quat)
        ang = float(np.linalg.norm(rv))
        if dist <= tolerance_m and ang <= 0.03:
            return {"reached": True, "residual_m": round(dist, 4), "blocked": False}
        if still >= BLOCKED_AFTER:
            return {"reached": False, "residual_m": round(dist, 4), "blocked": True}
        frac = min(1.0, min(lim_t, speed * 5) / max(dist, 1e-9), lim_r / max(ang, 1e-9))
        q_next = _geom().unit(quat_mul(quat_from_rotvec(rv * frac), q))
        steps = max(1, min(5, math.ceil(max(dist * frac / speed, ang * frac / limits["row_max_rotation_rad"]) + 1e-9)))
        api._eef(arm, p + dp * frac, q_next, gripper, steps)
    return {"reached": False, "residual_m": round(dist, 4), "blocked": False}


def _r(v, digits=4):
    return [round(float(x), digits) for x in v]


def _tool(api, arm):
    now = api._state()["eef"][arm]
    return np.asarray(api._tcp(arm), dtype=float), geo.quat_matrix(now["quaternion_wxyz"])


def _read(api, label, near, log, cameras=None):
    """One reading with every hand still."""
    for arm in ARMS:
        _settle(api, arm)
    reading = api.locate(label, cameras=cameras, near=None if near is None else [float(v) for v in near[:3]])
    entry = {"read": label}
    if cameras:
        entry["cameras"] = list(cameras)
    if reading is not None:
        entry.update({k: reading[k] for k in ("pos", "confidence", "note", "place") if k in reading})
        if "toast" in reading:
            entry["toast"] = reading["toast"]
        if "items" in reading:
            entry["items"] = [{k: i.get(k) for k in ("pos", "place", "confidence")} for i in reading["items"]]
    log.append(entry)
    return reading


def _toaster(api, log, cameras=None):
    reading = _read(api, "toaster", None, log, cameras=cameras)
    if reading is None or not (reading.get("toast") or {}).get("slots"):
        raise _Stop("no_toaster_reading")
    return reading


def _slot_brief(slot):
    return {k: slot.get(k) for k in ("side", "occupied", "fill", "top_seen_z", "seat_top_z", "hidden")}


def _holding(api, toaster_pos):
    """The arms whose closed hand is held over the table, nearest the toaster first (the opening is an aid: the command, rate limited)."""
    state = api._state()
    out = []
    for arm in ARMS:
        opening = float(state["eef"][arm]["gripper_opening"])
        tcp = np.asarray(api._tcp(arm), dtype=float)
        if HELD_OPENING < opening <= HOLD_OPENING and tcp[2] >= TABLE_Z + HAND_OVER_TABLE_M:  # closed on something (0 is closed on nothing)
            out.append((float(np.linalg.norm(tcp[:2] - np.asarray(toaster_pos[:2]))), arm, opening))
    return [(arm, opening) for _, arm, opening in sorted(out)]


def _choose(slots, side, force, hand_xy):
    by_side = {s["side"]: s for s in slots}
    if side is not None:
        if side not in by_side:
            raise ValueError("side is right or left")
        slot = by_side[side]
        if slot.get("occupied") is True and not force:
            raise _Stop("side_occupied")
        return slot
    free = [s for s in slots if s.get("occupied") is False]
    unknown = [s for s in slots if s.get("occupied") is None]
    pool = free or unknown
    if not pool:
        raise _Stop("both_occupied")
    return min(pool, key=lambda s: math.dist(s["centre"][:2], hand_xy[:2]))


def _slice_in_hand(held, tcp, rot):
    """The slice as read, in the hand's own frame: (frame [a, n, b] with a its edge nearer horizontal, n across it, b = a x n pointing up when
    read, the middle's offset from the tool centre, its height along b), so that any later hand pose gives the slice's. Unread: the hand's
    own axes, pinched GRIP_FROM_TOP_M under the top edge."""
    if held is not None:
        t = held["toast"]
        a, n = np.asarray(t["edge_a"], dtype=float), np.asarray(t["normal"], dtype=float)
        a = a - n * float(a @ n)
        a /= np.linalg.norm(a)
        b = np.cross(a, n)
        if b[2] < 0:
            a, b = -a, -b
        frame, offset, height = np.column_stack([a, n, b]), np.asarray(t["centre"], dtype=float) - tcp, float(np.mean(t["size"]))
    else:
        n = rot[:, 1] / np.linalg.norm(rot[:, 1])
        b = -rot[:, 0]  # the hand points along its x; the slice hangs below the fingers
        b = b - n * float(b @ n)
        b /= np.linalg.norm(b)
        height = SLICE_H
        frame, offset = np.column_stack([np.cross(n, b), n, b]), -b * (height / 2.0 - GRIP_FROM_TOP_M)
    return rot.T @ frame, rot.T @ offset, height


def _target(in_hand, slot, bottom_z, rot):
    """Where the hand goes for the slice to stand upright along the opening, its middle over the opening's middle and its bottom at
    ``bottom_z``: (tool centre, hand rotation, turn in degrees from ``rot``). Of the two upright frames (a along the opening either way) the
    nearer."""
    frame_h, offset_h, height = in_hand
    frame = rot @ frame_h
    axis = np.array([slot["axis"][0], slot["axis"][1], 0.0])
    axis /= np.linalg.norm(axis)
    best = None
    for sign in (1.0, -1.0):
        a_t = sign * axis
        n_t = np.cross([0.0, 0.0, 1.0], a_t)
        want = np.column_stack([a_t, n_t, [0.0, 0.0, 1.0]])
        delta = want @ frame.T
        turn = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(delta) - 1.0) / 2.0))))
        if best is None or turn < best[0]:
            best = (turn, delta)
    turn, delta = best
    goal_rot = delta @ rot
    middle = np.array([slot["centre"][0], slot["centre"][1], bottom_z + height / 2.0])
    return middle - goal_rot @ offset_h, goal_rot, turn


def _bottom_under(in_hand, rot):
    """How far under the tool centre the slice's lowest corner is, the hand at ``rot``."""
    frame_h, offset_h, height = in_hand
    frame, offset = rot @ frame_h, rot @ offset_h
    corners = [offset + frame[:, 0] * su * height / 2.0 + frame[:, 2] * sv * height / 2.0 for su in (-1, 1) for sv in (-1, 1)]  # near square
    return -min(float(c[2]) for c in corners)


def place_in_opening(api, side=None, force=False, arm=None, budget=SKILL_ROWS):
    """Set the slice the hand holds into the toaster's ``side`` opening ("right": the one at larger world x; default: the free one)."""
    return _run(api, "place_in_opening", budget, lambda out: _place(api, side, force, arm, out))


def verify_after_release(api, budget=VERIFY_ROWS):
    """Read the openings and the loose slices with the hands still."""
    return _run(api, "verify_after_release", budget, lambda out: _verify(api, out))


def _run(api, name, budget, body):
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    out = {"skill": name, "status": None, "rows": 0, "error": None, "log": []}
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


def _loose(api, log):
    reading = _read(api, "slices", None, log)
    return [i for i in (reading or {}).get("items", []) if i.get("place") == "loose" and i.get("pos") is not None]


def _verdict(slot, loose_before, loose_after):
    """One opening after a release: in_slot, high, fallen (a new loose slice near it and the opening read empty), empty or unknown."""
    new = [i for i in loose_after if all(math.dist(i["pos"][:2], j["pos"][:2]) > 0.04 for j in loose_before)
           and math.dist(i["pos"][:2], slot["centre"][:2]) <= NEAR_SLOT_M]
    if slot.get("occupied") is True:
        top, seat = slot.get("top_seen_z"), slot.get("seat_top_z")
        if top is not None and seat is not None and top > seat + 0.015:
            return "high"
        return "in_slot"
    if slot.get("occupied") is False:
        return "fallen" if new else "empty"
    return "unknown"


def _place(api, side, force, arm, out):
    log = out["log"]
    toaster = _toaster(api, log)
    slots = toaster["toast"]["slots"]
    out["slot_read"] = [_slot_brief(s) for s in slots]
    holding = _holding(api, toaster["pos"])
    if arm is not None:
        holding = [h for h in holding if h[0] == arm]
    if not holding:
        raise _Stop("not_holding")
    arm = holding[0][0]
    out["arm"] = arm
    tcp, rot = _tool(api, arm)
    slot = _choose(slots, side, force, tcp)
    out.update(side=slot["side"], slot={k: slot[k] for k in ("centre", "axis", "length", "width", "rim_z", "floor_z")})
    loose_before = _loose(api, log)
    held = _read(api, "held_slice", tcp, log)
    if held is not None and (held.get("confidence") or 0.0) < SURE:
        held = None
    out["held"] = None if held is None else {k: held["toast"][k] for k in ("tilt_deg", "below_tcp_m", "along", "iou", "camera")}
    out["slice_assumed"] = held is None
    in_hand = _slice_in_hand(held, tcp, rot)
    hover = slot["rim_z"] + HOVER_M
    goal, goal_rot, turn = _target(in_hand, slot, hover, rot)
    out["turn_deg"] = round(turn, 1)
    if turn > TURN_MAX_DEG:
        raise _Stop("turn_too_far")
    quat = geo.matrix_quat(goal_rot)
    step = {"carry": True}
    log.append(step)
    carry_z = max(float(tcp[2]), float(goal[2]) + CARRY_CLEAR_M)
    step["up"] = _go(api, arm, [tcp[0], tcp[1], carry_z], geo.matrix_quat(rot), "closed", SPEED_CARRY)
    step["across"] = _go(api, arm, [goal[0], goal[1], carry_z], quat, "closed", SPEED_CARRY)
    step["hover"] = _go(api, arm, goal, quat, "closed", SPEED_FINE, tolerance_m=0.002)
    _settle(api, arm)
    step["opening"] = round(float(api._state()["eef"][arm]["gripper_opening"]), 4)
    if step["opening"] <= HELD_OPENING:
        raise _Stop("slipped_in_carry")
    # the second look: the openings again (the head camera's outline: refining it by the wrist camera's view of the openings moved it the wrong
    # way as often as the right one on R08's frames, toast/README.md §2.1, so it is not used for the place), the slice again on its plane; the
    # place corrected once
    try:
        again = _toaster(api, log, cameras=WRIST_FOR_PLACE and [f"cam_{arm}_wrist"] or None)
        slot = next(s for s in again["toast"]["slots"] if s["side"] == out["side"])
        out["slot_wrist"] = _slot_brief(slot)
        hover = slot["rim_z"] + HOVER_M
    except _Stop:
        pass
    tcp, rot = _tool(api, arm)
    held2 = _read(api, "held_slice", tcp, log)
    if held2 is not None and (held2.get("confidence") or 0.0) >= SURE:
        in_hand = _slice_in_hand(held2, tcp, rot)
        out["held_again"] = {k: held2["toast"][k] for k in ("tilt_deg", "below_tcp_m", "along", "iou", "camera")}
    goal2, rot2, turn2 = _target(in_hand, slot, hover, rot)
    quat = geo.matrix_quat(rot)
    if float(np.linalg.norm(goal2 - tcp)) > CORRECT_M or turn2 > CORRECT_DEG:
        step["corrected"] = {"m": round(float(np.linalg.norm(goal2 - tcp)), 4), "deg": round(turn2, 1)}
        quat = geo.matrix_quat(rot2)
        step["hover2"] = _go(api, arm, goal2, quat, "closed", SPEED_FINE, tolerance_m=0.002)
        _settle(api, arm)
    tcp, rot = _tool(api, arm)
    # the slice's bottom under the tool centre, as held now: the descent is measured on it
    under = _bottom_under(in_hand, rot)
    out["bottom_under_tcp_m"] = round(under, 4)
    axis = np.array([slot["axis"][0], slot["axis"][1], 0.0])
    across = np.cross([0.0, 0.0, 1.0], axis)
    deepest, tries = None, []
    for k, (da, dc) in enumerate(((0.0, 0.0),) + RESEAT):
        start = np.asarray(api._tcp(arm), dtype=float)
        base = tcp + axis * da + across * dc
        if k and api._skill_budget is not None and api._skill_budget - api._skill_used < RESERVE_ROWS:
            out["reseats_cut"] = "rows kept for the release and the read"
            break
        if k:  # from 1 cm over the last stop, not from the hover
            base[2] = start[2] + RESEAT_UP_M
            _go(api, arm, [start[0], start[1], base[2]], quat, "closed", SPEED_FINE, tolerance_m=0.002)
            _go(api, arm, base, quat, "closed", SPEED_FINE, tolerance_m=0.002)
        stop = _descend(api, arm, base, quat, under, slot)
        stop["offset"] = [da, dc]
        tries.append(stop)
        if deepest is None or stop["bottom_z"] < deepest["bottom_z"]:
            deepest = stop
        if stop["bottom_z"] <= slot["rim_z"] - CAUGHT_M:
            break
    out["descents"] = tries
    if deepest is not tries[-1]:  # back to the deepest try's place
        now = np.asarray(api._tcp(arm), dtype=float)
        above = [deepest["tcp"][0], deepest["tcp"][1], max(float(now[2]), deepest["tcp"][2]) + RESEAT_UP_M]
        _go(api, arm, [now[0], now[1], above[2]], quat, "closed", SPEED_FINE, tolerance_m=0.002)
        _go(api, arm, above, quat, "closed", SPEED_FINE, tolerance_m=0.002)
        _descend(api, arm, np.asarray(above), quat, under, slot)
    here = np.asarray(api._tcp(arm), dtype=float)
    out["stop_z"] = round(float(here[2]), 4)
    out["bottom_z"] = round(float(here[2]) - under, 4)
    out["above_floor_m"] = round(float(here[2]) - under - slot["floor_z"], 4)
    out["high"] = bool(float(here[2]) - under > slot["rim_z"] - CAUGHT_M)
    _go(api, arm, [here[0], here[1], here[2] + BACK_OFF_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
    _settle(api, arm)
    for _ in range(HOLDS):
        api._hold(5, gripper="open", arm=arm)
    out["opening_released"] = round(float(api._state()["eef"][arm]["gripper_opening"]), 4)
    here = np.asarray(api._tcp(arm), dtype=float)
    _go(api, arm, [here[0], here[1], here[2] + 0.03], quat, "open", SPEED_FINE)
    _go(api, arm, [here[0], here[1], here[2] + RISE_M], quat, "open", SPEED_FREE)
    after = _toaster(api, log)
    slot_after = next(s for s in after["toast"]["slots"] if s["side"] == out["side"])
    verdict = _verdict(slot_after, loose_before, _loose(api, log))
    out["verify"] = {"verdict": verdict, **_slot_brief(slot_after)}
    return {"in_slot": "placed", "high": "placed_high", "fallen": "not_in_slot", "empty": "not_in_slot", "unknown": "placed_unverified"}[verdict]


def _descend(api, arm, base, quat, under, slot):
    """Down from ``base`` (a tool centre over the opening) in STEP_M steps until STALL_STEPS steps in a row each moved the tool centre less
    than STALL x STEP_M (the arm no longer follows: something holds the slice; a drop, not a lag, since the chain's steady residual is several
    mm) or the bottom is SEAT_PAST_M under the floor: the stop's tool centre and the slice's bottom there."""
    goal_bottom = slot["floor_z"] - SEAT_PAST_M
    z = float(base[2])
    stalled, steps = 0, 0
    before = float(api._tcp(arm)[2])
    while True:
        z = max(min(z, before) - STEP_M, goal_bottom + under)  # from the measured height: a held-up slice's targets do not run away
        _go(api, arm, [base[0], base[1], z], quat, "closed", SPEED_FINE, tolerance_m=0.002, max_primitives=4)
        steps += 1
        now = float(api._tcp(arm)[2])
        stalled = stalled + 1 if before - now < STALL * STEP_M else 0
        before = now
        floor = z <= goal_bottom + under + 1e-6
        if stalled >= STALL_STEPS or floor:
            here = [float(v) for v in api._tcp(arm)]
            return {"tcp": _r(here), "bottom_z": round(here[2] - under, 4), "steps": steps, "stopped": "held_up" if stalled >= STALL_STEPS else "floor"}


def _verify(api, out):
    log = out["log"]
    toaster = _toaster(api, log)
    loose = _loose(api, log)
    out["slots"] = []
    for slot in toaster["toast"]["slots"]:
        verdict = _verdict(slot, loose, [])
        out["slots"].append({"verdict": verdict, **_slot_brief(slot)})
    out["loose"] = [{"pos": i["pos"], "confidence": i.get("confidence")} for i in loose]
    return "read"
