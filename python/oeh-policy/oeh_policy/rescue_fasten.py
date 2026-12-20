"""fasten_screws' interface for a program (experiments/precision/fasten_screws/round1-plan.md, S4): ``nut_place_obs`` puts the nut a hand
holds onto its bolt so that the release self-centres it.

Why (failure-library-r0.md §6, the round-0 truth replay): OpenWAM lets the nut go on the bolt tip 4-16 mm off centre. Within about 9 mm
the released nut self-centres onto the shank (7 of 7); from about 11 mm it tumbles off and lands upside down (12 of 13), and an upside-down
nut threaded on never passes the axis rule. So the hand needs the nut within ~8 mm before it lets go: the bolt's xy from the head camera
(``api.locate("bolt_<colour>")``, kept from the episode's first observation: median 4.5 mm), the nut's from the arm (it sits 150.4 mm
along the tool x axis in the hand: truth-calibrated, spread median 3.6 mm). The release copies OpenWAM's: the gripper command rises to
open over about 14 rows so the fingers guide the nut down the tip (an instant release left it tilted 60 degrees on the tip once).

What ``nut_place_obs(arm, colour)`` does: reads the bolt; moves the hand so the nut's estimated xy is over it, at the current height;
lowers to a stop height computed from scene constants (every bolt stands on the table at z 0.765; a level nut resting on a tip has its
centre 60.8 mm above the bolt's base; the nut hangs 150.4 mm along the tool x axis) so that the nut's bottom hangs about 2-5 mm over the
tip; opens the gripper over 14 rows (the nut drops onto the tip and self-centres); holds 5; lifts 6 cm. It never presses: pressing a
half-closed grip onto the tip slid the nut up the fingers, tilted it ~7 degrees and stalled the hand itself, and 4 of the 5 nuts left
hanging that way fell off tilted (round 1d pre-check 3), while OpenWAM's releases at first contact self-centred 7 of 7 within 9 mm.
Then, before the lift, it rights a nut left leaning on the tip (round 1g): the fingers are put over the bolt reading (the point where
the nut sat in the hand on the bolt's xy), lowered open to RIGHT_START_DZ, closed to RIGHT_GRIP (0.5), pressed RIGHT_PRESS_M down in
3 mm steps (stopping as soon as the arm stops following: a seated nut), opened, and lifted. This copies OpenWAM's one recovery of a
leaning nut in the round-0 truth replay (r0a-rerun g0 l0 nut0, rows 312-324: fingers 1.6-3.5 mm off the bolt axis, command 0.51,
7.8 mm down; 65 degrees -> 0.9, seated); pre-checks 4 and 5 left 4 of 8 failed nuts in that leaning state (8-15 mm off, 39-67
degrees). It does not help a nut that tumbled onto the table.
It reads ``api.locate`` and the arm's own state, nothing else: no truth, no task check. Returns status, the readings, rows.
"""
from __future__ import annotations

import math

import numpy as np

SKILL_ROWS = 200
NUT_IN_HAND = (0.1504, -0.0003, -0.0002)  # m, link frame
BOLT_BASE_Z = 0.765     # m: every bolt stands on the table with its origin here (truth geometry, all layouts)
NUT_ON_TIP_DZ = 0.0608  # m: a level nut resting on a tip has its origin this far above the bolt's (OpenWAM's lowering plateaus at 60.8-61.1)
HOVER_CLEAR_M = 0.0045  # m: estimated gap under the nut at the stop; the held nut sits 0.1-2.2 mm lower than NUT_IN_HAND says (truth,
                        # 8 pre-check states), so the real gap is about 2.3-4.4 mm (target 2-5)
APPROACH_M = 0.012      # m: travel down to this much over the stop height, then 3 mm steps
STEP_M = 0.003
STALL_FRAC = 0.35
SETTLE_ROWS = 2
RELEASE_ROWS = 14
RIGHT_START_DZ = 0.0565  # m: the fingers' grip point (NUT_IN_HAND) over the bolt base before the press (OpenWAM: 56.4 mm)
RIGHT_PRESS_M = 0.007    # m: press depth with half-closed fingers (OpenWAM: link z 0.9719 -> 0.9641)
RIGHT_GRIP = 0.5         # the half-closed command OpenWAM pressed with (0.51)
RIGHT_CLOSE_ROWS = 6
RIGHT_OPEN_ROWS = 6
LIFT_M = 0.06
SPEED_M = 0.015  # a row of travel
COLOURS = ("red", "blue", "pink", "yellow")


def _rot(quat):
    w, x, y, z = (float(v) for v in quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _eef(api, arm):
    e = api._state()["eef"][arm]
    return np.asarray(e["position"], dtype=float), np.asarray(e["quaternion_wxyz"], dtype=float), float(e["gripper_command"])


def _nut_xy(api, arm):
    p, q, _ = _eef(api, arm)
    return (p + _rot(q) @ np.asarray(NUT_IN_HAND))[:2]


def _go(api, arm, target, quat, gripper, tolerance_m=0.002, max_primitives=10):
    """Toward a link target, each primitive from the measured pose within the correction limits; (reached, residual_m)."""
    limits = api.limits
    lim_t = limits["correction_max_translation_m"] - 0.002
    target = np.asarray(target, dtype=float)
    dist = float("inf")
    for _ in range(max_primitives):
        p, _, _ = _eef(api, arm)
        dp = target - p
        dist = float(np.linalg.norm(dp))
        if dist <= tolerance_m:
            return True, round(dist, 4)
        frac = min(1.0, lim_t / max(dist, 1e-9))
        steps = max(1, min(5, math.ceil(dist * frac / SPEED_M)))
        api._eef(arm, p + dp * frac, quat, gripper, steps)
    return False, round(dist, 4)


def nut_below_link(quat):
    """How far the held nut's origin sits below the link (world z), from the calibrated in-hand offset."""
    return -float((_rot(quat) @ np.asarray(NUT_IN_HAND))[2])


def hover_link_z(quat):
    """The link height at which the held nut's bottom hangs HOVER_CLEAR_M over the bolt tip: scene constants and the arm only."""
    return BOLT_BASE_Z + NUT_ON_TIP_DZ + HOVER_CLEAR_M + nut_below_link(quat)


def _lower_to(api, arm, quat, z_stop):
    """3 mm steps down to z_stop, never below it; stops early if the arm stops following (something already under the nut)."""
    while True:
        p, _, _ = _eef(api, arm)
        if p[2] <= z_stop + 0.0005:
            return float(p[2]), "reached"
        step = min(STEP_M, float(p[2]) - z_stop)
        api._eef(arm, np.array([p[0], p[1], p[2] - step]), quat, "keep", 2)
        now = float(_eef(api, arm)[0][2])
        if p[2] - now < STALL_FRAC * step:
            return now, "blocked"


def _release(api, arm, start, rows=RELEASE_ROWS):
    """The gripper command from ``start`` to open over ``rows`` rows, two rows a primitive."""
    n = max(2, rows // 2)
    for i in range(n):
        api._set_opening(arm, start + (1.0 - start) * (i + 1) / n, 2)


def _grip_point(api, arm):
    p, q, _ = _eef(api, arm)
    return p + _rot(q) @ np.asarray(NUT_IN_HAND)


def _right(api, arm, quat, bolt):
    """Fingers over the bolt reading, open down to RIGHT_START_DZ, close to RIGHT_GRIP, press RIGHT_PRESS_M, open. Returns a record."""
    p, _, start = _eef(api, arm)
    g = _grip_point(api, arm)
    _go(api, arm, [p[0] + bolt[0] - g[0], p[1] + bolt[1] - g[1], p[2]], quat, "keep", tolerance_m=0.0015, max_primitives=4)
    z_start = BOLT_BASE_Z + RIGHT_START_DZ + nut_below_link(quat)
    p, _, _ = _eef(api, arm)
    if p[2] > z_start:
        _go(api, arm, [p[0], p[1], z_start], quat, "keep", tolerance_m=0.0015, max_primitives=4)
    n = max(2, RIGHT_CLOSE_ROWS // 2)
    for i in range(n):
        api._set_opening(arm, start + (RIGHT_GRIP - start) * (i + 1) / n, 2)
    z0 = float(_eef(api, arm)[0][2])
    z1, how = _lower_to(api, arm, quat, z0 - RIGHT_PRESS_M)
    _release(api, arm, RIGHT_GRIP, RIGHT_OPEN_ROWS)
    g = _grip_point(api, arm)
    return {"how": how, "pressed_mm": round((z0 - z1) * 1000, 1), "over_bolt_mm": round(float(np.linalg.norm(g[:2] - bolt)) * 1000, 1),
            "start_dz_mm": round((z0 - nut_below_link(quat) - BOLT_BASE_Z) * 1000, 1)}


def nut_place_obs(api, arm, colour, budget=SKILL_ROWS):
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    out = {"skill": "nut_place_obs", "status": None, "arm": arm, "colour": colour, "rows": 0, "error": None, "log": []}
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    api._skill_budget, api._skill_used, api._skill_primitives = (budget if remaining is None else min(budget, remaining)), 0, 0
    try:
        try:
            out["status"] = _place(api, arm, colour, out)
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


def _place(api, arm, colour, out):
    if arm not in ("left", "right"):
        return "refused_arm"
    if colour not in COLOURS:
        return "refused_colour"
    p0, quat, grip = _eef(api, arm)
    if grip > 0.75:
        return "not_holding"
    reading = api.locate(f"bolt_{colour}")
    out["bolt"] = None if reading is None else {k: reading.get(k) for k in ("pos", "confidence", "note")}
    if reading is None or not reading.get("pos"):
        return "no_bolt_reading"
    bolt = np.asarray(reading["pos"][:2], dtype=float)
    nut = _nut_xy(api, arm)
    delta = bolt - nut
    out["delta_mm"] = [round(float(v) * 1000, 1) for v in delta]
    if float(np.linalg.norm(delta)) > 0.25:
        return "bolt_too_far"
    # the stop height from scene constants (the nut's bottom just over the tip); a nut already lower is not carried sideways
    z_stop = hover_link_z(quat)
    out["stop_z"] = round(z_stop, 4)
    if float(p0[2]) < z_stop - 0.005:
        return "below_stop_height"
    reached, residual = _go(api, arm, [p0[0] + delta[0], p0[1] + delta[1], p0[2]], quat, "keep")
    out["log"].append({"over_bolt": reached, "residual_m": residual})
    # lower to it: no contact, no press
    p, _, _ = _eef(api, arm)
    if float(p[2]) > z_stop + APPROACH_M:
        _go(api, arm, [p[0], p[1], z_stop + APPROACH_M], quat, "keep", tolerance_m=0.002, max_primitives=8)
    _, how = _lower_to(api, arm, quat, z_stop)
    api._hold(SETTLE_ROWS)
    z_now = float(_eef(api, arm)[0][2])
    out["hover"] = how
    out["est_clear_mm"] = round((z_now - nut_below_link(quat) - BOLT_BASE_Z - NUT_ON_TIP_DZ) * 1000, 1)
    out["log"].append({"hover": how, "z": round(z_now, 4)})
    _release(api, arm, grip)
    api._hold(5)
    out["righting"] = _right(api, arm, quat, bolt)
    api._hold(3)
    p, _, _ = _eef(api, arm)
    _go(api, arm, [p[0], p[1], p[2] + LIFT_M], quat, "open", tolerance_m=0.005, max_primitives=6)
    return "released"


# ------------------------------------------------------------------------------------------------------------------------------------
# Round 2 (experiments/precision/fasten_screws/round2-plan.md): nut_seat_obs. The nut-over-bolt offset is read from the holding arm's
# wrist camera (perception/fasten_wrist.py through api.locate("seat_<colour>", cameras=["cam_<arm>_wrist"]); median 0.4 mm against the
# round-0 truth replay), so the hand puts the nut where it means to, to about a millimetre, instead of the 2-8 mm of round 1.
#
# One body, ``seat_nut``, run by the online primitive below and by the trial skill (experiments/.../skills/skills/nut_seat_obs.py)
# through a small adapter each, so the scripted pre-check runs the code that goes online.
#   mode "screw": the nut is never let go before it is on the thread: wind the wrist +60 degrees about the nut's own axis (OpenWAM's
#     wind-up), read, bring the nut's axis onto the bolt's, lower to 85 mm over the bolt's base, read again and correct, lower until
#     the nut's bottom is SEAT_PRESS_M under the tip (it slides that much up the fingers), then ``strokes`` times: turn -120 degrees
#     about the bolt's axis while lowering SEAT_LEAD_M (OpenWAM's tightening stroke gained 1 mm a stroke in the replay), open, turn
#     back, close.
#   mode "drop": OpenWAM's own release at a chosen offset: the nut ``along`` (fingers' closing axis) and ``across`` (toward the wrist
#     camera's side: the link's +z) off the bolt's axis, a fast descent SEAT_OVERTRAVEL_M past first contact, open over 10 rows, hold,
#     then the half-closed press over the bolt, open. In the replay OpenWAM's releases 3.7-7 mm off went on 9 of 11 times, all with
#     the nut on the camera's side of the bolt.
SEAT_ROWS = 400
SEAT_LOOK_DZ = 0.085         # second reading: the nut's origin this far over the bolt's base (the bolt is still in view there)
SEAT_PRESS_M = 0.001         # screw: the nut's bottom this far under the tip at the start of the first turn
SEAT_LEAD_M = 0.0015         # screw: the hand goes down this much during a turn
SEAT_FOLLOW_M = 0.001        # screw: the hand's height drops this much from one stroke to the next
SEAT_OVERTRAVEL_M = 0.006    # drop: OpenWAM's hand went 3-8 mm past first contact before it opened
SEAT_WIND_DEG, SEAT_TURN_DEG, SEAT_PIECE_DEG = 60.0, -120.0, 17.0
SEAT_REST_YAW = {"left": 150.0, "right": 210.0}   # the fingers' closing axis at rest, world yaw in degrees (round-0 replay)
SEAT_SETTLE_ROWS = 2         # the rendered frame trails the arm by a row: read at rest
SEAT_MODE, SEAT_ALONG_M, SEAT_ACROSS_M, SEAT_STROKES = "hook+pulse", 0.0, 0.0045, 3   # what the online primitive runs
# "+pulse" (pre-check 12): the rescue cell's gripper is open or closed, nothing between. Opened at once after the first turn the fingers
# threw the nut 8.7-12.6 mm off / 43-58 degrees in 4 of 16 put-ons and 2 of those did not hook (pre-checks 10, 11; the trial api's 4-row
# ramp of pre-check 9: 2.7-5.3 mm / 20-30 degrees, 9 of 9). The first let-go is therefore open 1 row, closed 1, open 1, closed 1, open 2:
# 4 of 4 put on with the nut 0.3-2.1 mm off after it (plain 7.0-9.1 mm on three of the same four; "+settle", 3 rows at rest first: 3.4-8.6
# mm, 4 of 4; "+first", let go before any turn: 2 of 4).
# mode "hook" (pre-check 8, 5 of 5 nuts that were picked): the nut is held SEAT_HOOK_ACROSS_M off the bolt's axis on the wrist camera's
# side (the link's +z) and SEAT_HOOK_UP_M higher than mode screw holds it, through the first turn; let go there it drops about 2 mm
# onto the tip, tilts 22-41 degrees and hooks the tip; the fingers closing again for the second stroke right it and it slides down
# to 47 mm over the bolt's base (the depth rule passes near 52.7). In pre-check 8 this happened by a reading error (the held nut was
# matched with the wrong turn about its axis: its place in the hand read 4.3 mm off across the fingers and 4.5 mm long); here it is asked for.
SEAT_HOOK_ACROSS_M, SEAT_HOOK_UP_M = 0.0043, 0.0045


def _qz(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def finger_yaw(quat):
    """World yaw (degrees, 0..360) of the fingers' closing axis (the link's y)."""
    r = _rot(quat)
    return math.degrees(math.atan2(r[1, 1], r[0, 1])) % 360.0


def _turn(hand, arm, centre_xy, nut_in_hand, quat_from, deg, z_from, dz):
    """The hand turned ``deg`` from ``quat_from`` with the point ``nut_in_hand`` of the hand kept over ``centre_xy``: every piece's
    target comes from the centre, the nut's place in the hand and the piece's own orientation, never from the last measured pose
    (the arm's tracking error does not add up over the strokes)."""
    pieces = max(1, int(math.ceil(abs(deg) / SEAT_PIECE_DEG)))
    for i in range(pieces):
        q = _qmul(_qz(deg * (i + 1) / pieces), quat_from)
        xy = np.asarray(centre_xy) - (_rot(q) @ np.asarray(nut_in_hand))[:2]
        hand.go(arm, np.array([xy[0], xy[1], z_from + dz * (i + 1) / pieces]), q, 0.0015 if i + 1 == pieces else 0.004, 2)
    return _qmul(_qz(deg), quat_from)


def _below(quat, nut_in_hand):
    return -float((_rot(quat) @ np.asarray(nut_in_hand))[2])


def _seat_align(hand, arm, colour, target_off, tag, prior):
    out = hand.read(arm, colour, prior, tag)
    if not out.get("ok"):
        return None
    p, q = hand.pose(arm)
    delta = np.asarray(target_off) - np.asarray(out["offset"])
    if float(np.linalg.norm(delta)) > 0.0004:
        hand.go(arm, np.array([p[0] + delta[0], p[1] + delta[1], p[2]]), q, 0.0008, 4)
    hand.mark({"event": "aligned", "tag": tag, "moved_mm": [round(float(v) * 1000, 2) for v in delta]})
    return out


def seat_nut(hand, arm, colour, mode=SEAT_MODE, along_m=SEAT_ALONG_M, across_m=SEAT_ACROSS_M, strokes=SEAT_STROKES):
    """Place the nut ``arm`` holds on its bolt. ``hand``: pose(arm), go(arm, pos, quat, tolerance_m, max_primitives), hold(rows),
    grip(arm, closed, rows) (the fingers fully closed or fully open: the online gripper has no opening between), read(arm, colour, prior_xy, tag) -> the wrist reading, mark(event). Returns the status."""
    mode, *opts = mode.split("+")     # "hook+settle" / "hook+first" / "hook+pulse": how the first let-go is made (SEAT_MODE's note)
    first = hand.read(arm, colour, None, "start")
    if not first.get("ok"):
        return "no_wrist_reading"
    hand_nut = first["nut_in_hand"]
    if mode in ("screw", "hook"):
        p, q = hand.pose(arm)
        wind = ((SEAT_REST_YAW[arm] + SEAT_WIND_DEG) - finger_yaw(q) + 180.0) % 360.0 - 180.0
        _turn(hand, arm, np.asarray(first["nut_xy"]), hand_nut, q, wind, float(p[2]), 0.0)   # about the nut's own axis: it stays put
        hand.mark({"event": "wound", "deg": round(wind, 1), "yaw": round(finger_yaw(hand.pose(arm)[1]), 1)})
        target = np.zeros(2)
        if mode == "hook":
            fz = _rot(hand.pose(arm)[1])[:2, 2]
            target = SEAT_HOOK_ACROSS_M * fz / np.linalg.norm(fz)
    else:
        r = _rot(hand.pose(arm)[1])
        fy, fz = r[:2, 1] / np.linalg.norm(r[:2, 1]), r[:2, 2] / np.linalg.norm(r[:2, 2])
        target = along_m * fy + across_m * fz
    out = _seat_align(hand, arm, colour, target, "high", first["bolt_xy"])
    if out is None:
        return "no_wrist_reading_high"
    hand_nut, bolt = out["nut_in_hand"], np.asarray(out["bolt_xy"])
    p, q = hand.pose(arm)
    z_look = BOLT_BASE_Z + SEAT_LOOK_DZ + _below(q, hand_nut)
    if p[2] > z_look + 0.002:
        hand.go(arm, np.array([p[0], p[1], z_look]), q, 0.0015, 6)
    out2 = _seat_align(hand, arm, colour, target, "low", bolt)
    if out2 is not None:
        hand_nut, bolt = out2["nut_in_hand"], np.asarray(out2["bolt_xy"])
    if mode == "hook":   # steer by a point of the hand that sits on the bolt's axis when the nut is SEAT_HOOK_ACROSS_M off it, and higher
        hand_nut = (hand_nut[0] + SEAT_HOOK_UP_M, hand_nut[1], hand_nut[2] - SEAT_HOOK_ACROSS_M)
    p, q = hand.pose(arm)
    z_touch = BOLT_BASE_Z + NUT_ON_TIP_DZ + _below(q, hand_nut)   # the nut's bottom on the tip
    if mode == "drop":
        hand.go(arm, np.array([p[0], p[1], z_touch - SEAT_OVERTRAVEL_M]), q, 0.002, 3)
        hand.mark({"event": "arrived"})
        hand.grip(arm, False, 10)
        hand.mark({"event": "opened"})
        hand.hold(5)
        hand.hold(5)
        hand.mark({"event": "released"})
        p, q = hand.pose(arm)
        g = p + _rot(q) @ np.asarray(hand_nut)
        hand.go(arm, np.array([p[0] + bolt[0] - g[0], p[1] + bolt[1] - g[1], p[2]]), q, 0.0015, 4)
        p, q = hand.pose(arm)
        hand.go(arm, np.array([p[0], p[1], BOLT_BASE_Z + RIGHT_START_DZ + _below(q, hand_nut)]), q, 0.0015, 4)
        hand.grip(arm, True, 6)
        p, q = hand.pose(arm)
        hand.go(arm, np.array([p[0], p[1], p[2] - RIGHT_PRESS_M]), q, 0.002, 3)
        hand.mark({"event": "pressed"})
        hand.grip(arm, False, 6)
        hand.hold(3)
    else:
        hand.go(arm, np.array([p[0], p[1], z_touch + 0.004]), q, 0.0015, 6)
        hand.go(arm, np.array([p[0], p[1], z_touch - SEAT_PRESS_M]), q, 0.001, 3)
        hand.hold(1)
        hand.mark({"event": "on_tip"})
        q_wind, z0 = q, z_touch - SEAT_PRESS_M
        for k in range(strokes):
            z_k = z0 - k * SEAT_FOLLOW_M
            still = k == 0 and "first" in opts        # the first let-go without the turn before it: the hand is at rest
            if still:
                q_end = q_wind
                _turn(hand, arm, bolt, hand_nut, q_wind, 0.0, z_k, -SEAT_LEAD_M)
            else:
                q_end = _turn(hand, arm, bolt, hand_nut, q_wind, SEAT_TURN_DEG, z_k, -SEAT_LEAD_M)
            hand.mark({"event": "turned", "stroke": k + 1})
            if "settle" in opts or still:
                hand.hold(3)                           # the hand at rest before the fingers open (they open at once)
            if "pulse" in opts and k == 0:
                for closed, rows in ((False, 1), (True, 1), (False, 1), (True, 1), (False, 2)):
                    hand.grip(arm, closed, rows)       # open / closed by turns: the fingers part more slowly
            else:
                hand.grip(arm, False, 4)
            hand.hold(1)
            hand.mark({"event": "let_go", "stroke": k + 1})
            if k + 1 == strokes:
                break
            _turn(hand, arm, bolt, hand_nut, q_end, 0.0 if still else -SEAT_TURN_DEG, z_k - SEAT_LEAD_M, SEAT_LEAD_M - SEAT_FOLLOW_M)
            hand.grip(arm, True, 6)
            hand.hold(3)
            hand.mark({"event": "regripped", "stroke": k + 1})
    p, q = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], p[2] + LIFT_M]), q, 0.005, 6, gripper="open")
    hand.mark({"event": "lifted"})
    return "done"


# Round 2, the pick (the WallX stage: the base's own pick-ups are not relied on). ``pick_nut``: open hand, tool pointing down over the
# nut's coarse place (the head camera's first frame), the wrist camera reads the nut on the table (median 0.3 mm against the replay),
# the fingers go down round it at their rest yaw (a nut gripped across its corners turns onto its flats, as in the replay), close,
# lift, and the nut is carried to a hover over its bolt's coarse place, a little to the far side of the bolt from the wrist camera so
# that nut_seat_obs's first reading sees the bolt.
PICK_ROWS = 200
PICK_TRANSIT_DZ = 0.125      # the grip point over the bolt's base while travelling: the held nut's bottom clears every bolt tip by 6 cm
ARM_BASE = {"left": (-0.3, -0.45), "right": (0.3, -0.45)}   # dual_x5.yml default_root_pos
REACH_M = 0.485              # a hand works top-down this far (horizontally) from its base: pre-check 8 reached 0.478 and stalled at 0.50
PICK_LOOK_M = 0.06           # the grip point this far over the nut's origin for the wrist reading
PICK_CLOSE_ROWS, PICK_SETTLE_ROWS = 6, 4
PICK_HELD_MIN = 0.2          # fingers stopped on a nut read 0.35 (across corners, pre-check 8) to 0.5; closed on nothing they read the command (0.0)
PICK_BACK_M = 0.008          # the carried nut hovers this far from the bolt on the side away from the wrist camera
NUT_REST_Z = 0.7736          # an upright nut lying on the table: its origin


def quat_down(yaw_deg):
    """The link orientation with the tool x straight down and the fingers' closing axis (link y) at ``yaw_deg`` in the world."""
    y = math.radians(yaw_deg)
    ly = np.array([math.cos(y), math.sin(y), 0.0])
    lx = np.array([0.0, 0.0, -1.0])
    m = np.stack([lx, ly, np.cross(lx, ly)], 1)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        w = math.sqrt(1.0 + tr) / 2
        return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    r = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
    q = np.zeros(4)
    q[1 + i], q[0] = r / 2, (m[k, j] - m[j, k]) / (2 * r)
    q[1 + j], q[1 + k] = (m[j, i] + m[i, j]) / (2 * r), (m[k, i] + m[i, k]) / (2 * r)
    return q


PICK_FLATS = False            # close the fingers on two flats (True) or at the rest yaw, across two corners, as pre-check 8's picks did


def pick_nut(hand, arm, colour, nut_xy, bolt_xy, flats=None):
    """Pick the nut lying at about ``nut_xy`` and hold it over ``bolt_xy``. ``hand`` as for seat_nut, plus read_table(arm, colour,
    prior_xy, tag) -> the wrist reading of a nut on the table, and opening(arm) -> the measured finger opening. Returns the status."""
    grip = np.array([NUT_IN_HAND[0], 0.0, 0.0])
    quat = quat_down(SEAT_REST_YAW[arm])
    z_transit = BOLT_BASE_Z + PICK_TRANSIT_DZ + NUT_IN_HAND[0]
    if hand.command(arm) < 0.99:
        hand.grip(arm, False, 4)
    p, _ = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], max(float(p[2]), z_transit)]), quat, 0.006, 12)             # up and tool down, in place
    hand.go(arm, np.array([nut_xy[0], nut_xy[1], z_transit]), quat, 0.004, 16)
    hand.go(arm, np.array([nut_xy[0], nut_xy[1], NUT_REST_Z + PICK_LOOK_M + grip[0]]), quat, 0.003, 4)
    out = hand.read_table(arm, colour, nut_xy, "nut")
    if not out.get("ok"):
        return "no_nut_reading"
    nut = np.asarray(out["nut_xy"], dtype=float)
    # the fingers close on two flats: the flats' normals are at the nut's yaw + k * 60 degrees; of those within 30 degrees of the rest
    # yaw, the one toward the seat's wind-up (pre-check 8: gripped across its corners the nut did not turn onto its flats)
    if (PICK_FLATS if flats is None else flats) and out.get("yaw_deg") is not None:
        rest, nut_yaw = SEAT_REST_YAW[arm], float(out["yaw_deg"])
        options = [nut_yaw + 60.0 * k for k in range(-1, 8) if abs(nut_yaw + 60.0 * k - rest) <= 30.0 + 1e-6]
        quat = quat_down(max(options) if options else rest)
    p, q = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], p[2]]), quat, 0.003, 4)
    p, q = hand.pose(arm)
    g = (_rot(q) @ grip)[:2]
    hand.go(arm, np.array([nut[0] - g[0], nut[1] - g[1], p[2]]), quat, 0.001, 4)
    p, q = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], NUT_REST_Z + grip[0]]), quat, 0.0015, 4)
    hand.mark({"event": "at_nut"})
    hand.grip(arm, True, PICK_CLOSE_ROWS)
    hand.hold(PICK_SETTLE_ROWS)
    p, q = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], z_transit]), quat, 0.004, 6)
    opening = hand.opening(arm)
    hand.mark({"event": "lifted", "opening": None if opening is None else round(float(opening), 3)})
    if opening is not None and opening < PICK_HELD_MIN:
        hand.grip(arm, False, 4)
        return "missed"
    if bolt_xy is None:
        return "holding"
    fz = _rot(quat)[:2, 2]
    over = np.asarray(bolt_xy, dtype=float)[:2] - PICK_BACK_M * fz / np.linalg.norm(fz)
    hand.go(arm, np.array([over[0], over[1], z_transit]), quat, 0.004, 16)
    hand.hold(2)
    hand.mark({"event": "over_bolt"})
    return "holding_over_bolt"


MOVE_ROWS = 200
MIDDLE_XY = (0.0, -0.15)     # the strip the task keeps free of parts (x -0.05..0.05, y -0.17..-0.13): both hands reach it
MOVE_DROP_M = 0.002          # the nut is let go this far over the table
MOVE_PARK_X = 0.22           # after the put-down the hand waits here (its own side), out of the other hand's way


def move_nut(hand, arm, colour, nut_xy, to_xy=MIDDLE_XY, flats=None):
    """Pick the nut at about ``nut_xy`` and set it down upright at ``to_xy`` (default: the free strip in the middle, for the other
    hand to pick when the nut's bolt is on the other side). The hand then parks on its own side, open. Returns the status."""
    status = pick_nut(hand, arm, colour, nut_xy, None, flats=flats)
    if status != "holding":
        return status
    grip = np.array([NUT_IN_HAND[0], 0.0, 0.0])
    quat = quat_down(SEAT_REST_YAW[arm])
    z_transit = BOLT_BASE_Z + PICK_TRANSIT_DZ + NUT_IN_HAND[0]
    hand.go(arm, np.array([to_xy[0], to_xy[1], z_transit]), quat, 0.004, 16)
    hand.go(arm, np.array([to_xy[0], to_xy[1], NUT_REST_Z + MOVE_DROP_M + grip[0]]), quat, 0.002, 6)
    hand.grip(arm, False, 6)
    hand.hold(2)
    hand.mark({"event": "set_down"})
    p, q = hand.pose(arm)
    hand.go(arm, np.array([p[0], p[1], z_transit]), quat, 0.006, 6)
    side = -1.0 if arm == "left" else 1.0
    hand.go(arm, np.array([side * MOVE_PARK_X, -0.30, z_transit]), quat, 0.01, 12)
    hand.mark({"event": "parked"})
    return "set_down"


def _rotvec(q_from, q_to):
    """The rotation from q_from to q_to as a world-frame rotation vector."""
    w, x, y, z = _qmul(np.asarray(q_to, dtype=float), np.array([q_from[0], -q_from[1], -q_from[2], -q_from[3]]))
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    n = math.sqrt(x * x + y * y + z * z)
    return np.zeros(3) if n < 1e-12 else np.array([x, y, z]) / n * (2 * math.atan2(n, w))


def _qvec(rv):
    a = float(np.linalg.norm(rv))
    if a < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = np.asarray(rv) / a
    return np.array([math.cos(a / 2), *(math.sin(a / 2) * ax)])


class _OnlineHand:
    """seat_nut's adapter on the rescue api: eef primitives within the correction limits, the wrist reading through api.locate."""

    def __init__(self, api, out):
        self.api, self.out = api, out

    def pose(self, arm):
        p, q, _ = _eef(self.api, arm)
        return p, q

    def go(self, arm, position, quat, tolerance_m, max_primitives, gripper="keep"):
        limits = self.api.limits
        lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
        row_t, row_r = limits.get("row_max_translation_m", 0.02), limits.get("row_max_rotation_rad", 0.1)
        goal_p, goal_q = np.asarray(position, dtype=float), np.asarray(quat, dtype=float) / np.linalg.norm(quat)
        for _ in range(max_primitives):
            p, q, _ = _eef(self.api, arm)
            dp = goal_p - p
            dist = float(np.linalg.norm(dp))
            rv = _rotvec(q, goal_q)
            ang = float(np.linalg.norm(rv))
            if dist <= tolerance_m and ang <= 0.03:
                break
            frac = min(1.0, lim_t / max(dist, 1e-9), lim_r / max(ang, 1e-9))
            q_next = _qmul(_qvec(rv * frac), q)
            steps = max(1, min(5, math.ceil(max(dist * frac / row_t, ang * frac / row_r) + 1e-9)))
            self.api._eef(arm, p + dp * frac, q_next / np.linalg.norm(q_next), gripper, steps)

    def hold(self, rows):
        self.api._hold(rows)

    def grip(self, arm, closed, rows):
        # the rescue cell's gripper is "open" or "closed" (skill_opening only tightens a grip that is already held): no opening between
        left = rows
        while left > 0:
            n = min(5, left)
            self.api._hold(n, gripper="closed" if closed else "open", arm=arm)
            left -= n

    def read(self, arm, colour, prior_xy, tag):
        self.api._hold(SEAT_SETTLE_ROWS)
        near = None if prior_xy is None else [float(prior_xy[0]), float(prior_xy[1]), BOLT_BASE_Z + 0.0525]
        reading = self.api.locate(f"seat_{colour}", cameras=[f"cam_{arm}_wrist"], near=near)
        seat = (reading or {}).get("seat") or {}
        out = {**seat, "ok": bool(seat.get("ok")), "bolt_xy": (reading or {}).get("pos", [None, None])[:2]}
        self.out["log"].append({"event": "read", "tag": tag, "ok": out["ok"], "offset_mm": None if not seat else [round(v * 1000, 2) for v in seat["offset"]],
                                "joint_iou": seat.get("joint_iou"), "bolt_visible_px": seat.get("bolt_visible_px")})
        return out

    def read_table(self, arm, colour, prior_xy, tag):
        self.api._hold(SEAT_SETTLE_ROWS)
        reading = self.api.locate(f"lying_{colour}", cameras=[f"cam_{arm}_wrist"], near=[float(prior_xy[0]), float(prior_xy[1]), NUT_REST_Z])
        seat = (reading or {}).get("seat") or {}
        out = {**seat, "ok": bool(seat.get("ok")), "nut_xy": (reading or {}).get("pos", [None, None])[:2]}
        self.out["log"].append({"event": "read_table", "tag": tag, "ok": out["ok"], "nut_xy": None if not reading else [round(float(v), 4) for v in out["nut_xy"]],
                                "iou": seat.get("iou")})
        return out

    def opening(self, arm):
        value = self.api._state()["eef"][arm].get("gripper_opening")
        return None if value is None else float(value)

    def command(self, arm):
        return _eef(self.api, arm)[2]

    def mark(self, event):
        self.out["log"].append(event)


def _run(api, out, budget, body):
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    api._skill_budget, api._skill_used, api._skill_primitives = (budget if remaining is None else min(budget, remaining)), 0, 0
    try:
        try:
            out["status"] = body()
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


def nut_pick_obs(api, arm, colour, near=None, budget=PICK_ROWS):
    """The online pick: pick_nut with the head camera's first-frame places (api.locate("parts")); ``near`` = [x, y] overrides the
    nut's coarse place (a nut that has moved since the start). Observation only."""
    out = {"skill": "nut_pick_obs", "status": None, "arm": arm, "colour": colour, "rows": 0, "error": None, "log": []}

    def body():
        if arm not in ("left", "right"):
            return "refused_arm"
        if colour not in COLOURS + ("white",):
            return "refused_colour"
        parts = ((api.locate("parts", cameras=["cam_head"]) or {}).get("seat") or {}).get(colour)
        if not parts:
            return "no_parts_reading"
        out["parts"] = parts
        nut_xy = parts["nut"] if near is None else [float(near[0]), float(near[1])]
        return pick_nut(_OnlineHand(api, out), arm, colour, nut_xy, parts["bolt"])

    return _run(api, out, budget, body)


ALL_ROWS = 1900


def reaches(arm, xy):
    return math.hypot(xy[0] - ARM_BASE[arm][0], xy[1] - ARM_BASE[arm][1]) <= REACH_M


HOME = {"left": ((-0.3, -0.352, 0.922), (0.70710678, 0.0, 0.0, 0.70710678)), "right": ((0.3, -0.352, 0.922), (0.70710678, 0.0, 0.0, 0.70710678))}
# A closed hand's nut is on a bolt when the grip point is on that bolt's axis (within CLEAR_ON_XY_M) and has gone CLEAR_ON_M or more
# below where a nut resting on the tip has its origin (it is down the shank). Round 1c, development standard g1 l1, row 159: WallX held
# the blue nut 10 mm off its bolt's axis, 5 mm under that height (pressed on the tip's edge); the first rule (within 45 mm, at most 4 mm
# over that height) opened the hand there, the nut stayed off the bolt, was read "not_seen_apart" and never put on. Such a nut is now
# lifted and carried to the strip like any other.
CLEAR_ON_XY_M = 0.005
CLEAR_ON_M = 0.002
CLEAR_SPOT = {"left": (-0.025, -0.15), "right": (0.025, -0.15)}   # where a held nut is set down: the free strip, each hand its half


def clear_hands(hand, bolts):
    """From any state: a closed hand (it may hold a nut) is emptied and both hands go to their start poses, out of the head camera's
    way. A hand whose nut is already on a bolt opens where it is and rises (the nut stays as it was put). Any other closed hand
    rises, carries what it holds to the free strip in the middle, sets it down upright there and parks on its own side: on the strip
    the head camera sees the nut apart from every bolt, and both hands reach it."""
    z_transit = BOLT_BASE_Z + PICK_TRANSIT_DZ + NUT_IN_HAND[0]
    grip = np.array([NUT_IN_HAND[0], 0.0, 0.0])
    for arm in ("left", "right"):
        p, q = hand.pose(arm)
        down = float(_rot(q)[2, 0]) < -0.9
        if hand.command(arm) <= 0.75 and down:
            g = p + _rot(q) @ grip
            on_axis = any(math.hypot(g[0] - b[0], g[1] - b[1]) < CLEAR_ON_XY_M for b in bolts)
            if on_axis and g[2] < BOLT_BASE_Z + NUT_ON_TIP_DZ - CLEAR_ON_M:
                hand.grip(arm, False, 6)
                hand.hold(2)
                hand.mark({"event": "let_go_on_bolt", "arm": arm})
                hand.go(arm, np.array([p[0], p[1], max(float(p[2]), z_transit)]), q, 0.006, 8)
                continue
            z_up = max(float(p[2]), z_transit)
            hand.go(arm, np.array([p[0], p[1], z_up]), q, 0.006, 8)                      # straight up first
            spot = np.array(CLEAR_SPOT[arm]) - (_rot(q) @ grip)[:2]
            hand.go(arm, np.array([spot[0], spot[1], z_up]), q, 0.004, 16)
            hand.go(arm, np.array([spot[0], spot[1], NUT_REST_Z + MOVE_DROP_M + _below(q, grip)]), q, 0.003, 8)
            hand.grip(arm, False, 6)
            hand.hold(2)
            hand.mark({"event": "cleared", "arm": arm})
            hand.go(arm, np.array([spot[0], spot[1], z_transit]), q, 0.006, 8)
            side = -1.0 if arm == "left" else 1.0
            hand.go(arm, np.array([side * MOVE_PARK_X, -0.30, z_transit]), q, 0.01, 12)   # out of the other hand's way
        elif hand.command(arm) < 0.99:
            hand.grip(arm, False, 4)
    _go_home(hand)


def _go_home(hand):
    z_transit = BOLT_BASE_Z + PICK_TRANSIT_DZ + NUT_IN_HAND[0]
    for arm in ("left", "right"):
        if hand.command(arm) < 0.99:
            hand.grip(arm, False, 2)
        p, q = hand.pose(arm)
        home_p, home_q = np.array(HOME[arm][0]), np.array(HOME[arm][1])
        if float(np.linalg.norm(p - home_p)) < 0.004:
            continue
        hand.go(arm, np.array([p[0], p[1], max(float(p[2]), z_transit)]), q, 0.01, 4)
        hand.go(arm, np.array([home_p[0], home_p[1], max(float(home_p[2]), z_transit)]), q, 0.01, 16)
        hand.go(arm, home_p, home_q, 0.004, 12, gripper="open")


def fasten_all(hand, parts, strokes=SEAT_STROKES, done=()):
    """Every nut onto its bolt, one colour after another: the bolt's hand picks the nut and puts it on; a nut out of that hand's
    reach first goes through the middle strip with the other hand. At the end both hands open and go back to their start poses.
    ``parts``: {colour: {"bolt": [x, y], "nut": [x, y]}} or a function returning it (called after the hands are cleared, when the call
    may come in the middle of an episode); a colour marked "skip" is left alone. Returns {colour: status}."""
    if callable(parts):
        parts = parts()
    result = {c: p["skip"] for c, p in parts.items() if p.get("skip")}
    parts = {c: p for c, p in parts.items() if not p.get("skip")}

    # nuts their bolt's hand reaches go first: the middle strip stays free for the hand-overs after them
    def crosses(colour):
        bolt, nut = parts[colour]["bolt"], parts[colour]["nut"]
        return not reaches("left" if bolt[0] < 0 else "right", nut)
    for colour in sorted((c for c in parts if c not in done), key=lambda c: (crosses(c), parts[c]["bolt"][0])):
        bolt, nut = parts[colour]["bolt"], parts[colour]["nut"]
        seat_arm = "left" if bolt[0] < 0 else "right"
        hand.mark({"event": "nut", "colour": colour, "arm": seat_arm, "cross": crosses(colour)})
        if crosses(colour):
            other = "right" if seat_arm == "left" else "left"
            status = move_nut(hand, other, colour, nut)
            if status == "missed":
                status = move_nut(hand, other, colour, nut)       # once more, as the pick: the reading is taken again
            if status != "set_down":
                result[colour] = "move:" + status
                continue
            nut = MIDDLE_XY
        status = pick_nut(hand, seat_arm, colour, nut, bolt)
        if status == "missed":
            status = pick_nut(hand, seat_arm, colour, nut, bolt)      # once more: the reading is taken again
        if status == "holding_over_bolt":
            status = seat_nut(hand, seat_arm, colour, strokes=strokes)
        result[colour] = status
    _go_home(hand)
    hand.mark({"event": "home"})
    return result


def fasten_all_obs(api, budget=ALL_ROWS):
    """The online whole-episode call: fasten_all with the first head frame's places (api.locate("parts")). Observation only."""
    out = {"skill": "fasten_all_obs", "status": None, "rows": 0, "error": None, "log": [], "nuts": {}}

    def body():
        first = (api.locate("parts") or {}).get("seat") or {}
        if len(first) < 1:
            return "no_parts_reading"
        hand = _OnlineHand(api, out)
        clear_hands(hand, [p["bolt"] for p in first.values()])
        hand.hold(2)

        def now():
            parts = (api.locate("parts", cameras=["cam_head"]) or {}).get("seat") or first
            out["parts"] = parts
            return parts

        out["nuts"] = fasten_all(hand, now)
        return "done" if all(v == "done" for v in out["nuts"].values()) and len(out["nuts"]) >= 3 else "partly"

    return _run(api, out, budget, body)


def nut_move_obs(api, arm, colour, near=None, budget=MOVE_ROWS):
    """The online hand-over by the table: move_nut to the free middle strip. Observation only."""
    out = {"skill": "nut_move_obs", "status": None, "arm": arm, "colour": colour, "rows": 0, "error": None, "log": [], "to": list(MIDDLE_XY)}

    def body():
        if arm not in ("left", "right"):
            return "refused_arm"
        if colour not in COLOURS + ("white",):
            return "refused_colour"
        parts = ((api.locate("parts", cameras=["cam_head"]) or {}).get("seat") or {}).get(colour)
        if not parts and near is None:
            return "no_parts_reading"
        nut_xy = parts["nut"] if near is None else [float(near[0]), float(near[1])]
        return move_nut(_OnlineHand(api, out), arm, colour, nut_xy)

    return _run(api, out, budget, body)


def nut_seat_obs(api, arm, colour, budget=SEAT_ROWS):
    """The online primitive: seat_nut with the mode pre-check 7 chose (SEAT_MODE). Reads api.locate("seat_<colour>") and the arm; no truth."""
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    out = {"skill": "nut_seat_obs", "status": None, "arm": arm, "colour": colour, "mode": SEAT_MODE, "rows": 0, "error": None, "log": []}
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    api._skill_budget, api._skill_used, api._skill_primitives = (budget if remaining is None else min(budget, remaining)), 0, 0
    try:
        try:
            if arm not in ("left", "right"):
                out["status"] = "refused_arm"
            elif colour not in COLOURS + ("white",):
                out["status"] = "refused_colour"
            elif _eef(api, arm)[2] > 0.75:
                out["status"] = "not_holding"
            else:
                out["status"] = seat_nut(_OnlineHand(api, out), arm, colour)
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
