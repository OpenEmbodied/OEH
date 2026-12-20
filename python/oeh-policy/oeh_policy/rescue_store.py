"""store_laptop_and_headphones' interfaces for a program (experiments/review-ladder/store/README.md): ``rack_insert_obs`` sets the closed laptop
a hand holds upright into the rack's slot, ``laptop_check_obs`` reads where the laptop is and whether it stands in the rack.

Tools a program calls when it chooses to: they do not decide when, or whether the episode is won. They read ``api.locate`` (the rack, slot and
laptop locate, oeh_policy.perception.store_locate, one observation with the hands still) and the arms' own state, nothing else: no truth, no
task check. They return what they observed: ``status``, the readings, ``rows``.

Why (all-tasks/store_laptop_and_headphones.md §2, §4; store/README.md): OpenWAM brings the laptop over the rack upright in 4 of 4 standard
attempts and puts it into the slot 0 of 4 times at the first try. Its tool centre ends 6-7 cm over the wall tops at the release in the first
tries and in the one success alike; what differs is the held laptop's heading against the slot, read from the wrist camera: 3-4 degrees (g1)
and 8 then 1.5 degrees (g2) at the first tries, under 1 degree in the success. The closed laptop is 13.5 mm thick and the slot's mouth 14 mm
wide (published meshes), so a few degrees over the walls' 13.7 cm stop it on the walls' tops; let go there, it falls toward the robot.

What ``rack_insert_obs`` does:

- the arm holding (a closed command and an opening above HELD_OPENING, over the table; the right one first); the rack read from the head
  camera;
- the hand carried over the slot's middle CROSS_LIFT_M over the hover (HOVER_TCP_M over the wall tops), keeping its orientation, and down
  to the hover after the level below; every later move across at the hover goes CROSS_LIFT_M higher and comes down after (a corner of a
  plate turned in its own plane can hang under the wall tops);
- the grip tightened to GRIP_COMMAND, and the hand turned about the horizontal until the fingers' line (link y) is level within LEVEL_TOL_DEG:
  the fingers close on the laptop's faces, so the plate's normal follows that line and the plate then hangs plumb under the hand;
- there the wrist camera sees the rack beside the held laptop (else from READ_ASIDE_M across, either way) and reads the laptop's heading against the slot (``api.locate("slot",
  cameras=[wrist])``, ``held.rel_yaw_deg``) and the plate's tilt in the grip (``held.plate_rel_tilt_deg``);
- the hand turned about the vertical through its tool centre by minus that, read again, up to YAW_TRIES times until within YAW_TOL_DEG;
  not within YAW_LOOSE_DEG after them: ``misaligned`` (the laptop is still held, over the rack);
- the hand moved across, not turned, so that the plate's bottom edge (LEVER_M under the tool centre along the plate, which hangs at the hand's
  tilt plus the tilt read in the grip) is over the slot's middle; read again there and at the descent's start, and moved again;
- lowered from START_TCP_M in STEP_M steps until the arm no longer follows; stopped with the tool centre higher than SEATED_MAX_M over the wall
  tops (the laptop's bottom on the walls, not in the slot): up, levelled, the heading read and corrected once more, then across the slot by the next of
  ACROSS_TRIES_M, down again; the deepest kept;
- let go in place, the hand straight up RISE_M (OpenWAM lets go while moving up and sideways), the laptop read from the head camera.

Why the grip and the level (B2, 2026-11-02, store/README.md §8): with the heading turned to within 0.1 degrees the laptop still went in 0 of
4 times. OpenWAM holds the fingers' line 4-12 degrees up and the plate follows it within 2 (the truth, read offline), so the bottom edge, about
10 cm under the fingers, hung 12-13 mm across the slot from where the hand put the plate's middle: on a wall's top, where OpenWAM's grip
(commanded 0.06-0.13, the plate holds the fingers at 0.26) let it turn further across in the fingers instead of holding the arm up, and it fell
toward the robot.

Why across and not turned (round 3, 2026-11-02, store/README.md §11): levelled, the plate still hangs 1-17 degrees off the fingers' line, turned
about its gripped edge; turning the hand to hang it plumb made it stick and jump in the grip (one start overshot to -10 degrees). The walls guide
a plate tilted up to about 11 degrees in; what decides is the bottom edge across the slot at the release, within about 4 mm in every success.
Given the tilt, the hand's pose places that edge within 1.5 mm (median; the truth, offline), and moving the hand across does not turn the plate.

The laptop's place in the hand across the slot (PLATE_Y_IN_HAND_M) is from the four B2 starts' holds (truth, offline) and is a starting point only: the descent's
search across covers the first tries' spread. The hand is not sent home: OpenWAM returns it (4 of 4), or the program's own move.

No constant here is a world position: the slot's heading and middle come from the readings; the rest are the published rack and laptop sizes,
the robot's and the table's.
"""
from __future__ import annotations

import math

import numpy as np

TABLE_Z = 0.765
SKILL_ROWS = 400  # round 7: the lifts over the walls at SPEED_FINE add about 20 rows a move across (a run used 75-200 of 300)
CHECK_ROWS = 30
# --- this task's objects (perception/store_assets.json)
SLOT_TOP_Z = 0.0243  # the walls' tops over the rack's middle
SLOT_DEPTH_M = 0.045  # wall tops to the floor
PLATE_DEPTH_M = 0.126  # the closed laptop's front-to-hinge depth: how far its bottom hangs under the fingers, at most
# --- skill writing from R08 (store/README.md §2; layout truth for the rack, offline)
PLATE_Y_IN_HAND_M = 0.0  # the plate's middle plane from the tool centre along its normal: -1.8..2.4 mm over the 4 B2 starts (truth, offline;
# 2026-11-02). The success's 1-7.5 mm (rows 772-782) was read along a hand tilted 6.6 degrees and included the tilt
SEATED_MAX_M = 0.088  # a tool centre lower than this over the wall tops at the stop: the bottom is in the slot (grip 1-3 cm under the hinge edge)
# --- the motion
HOVER_TCP_M = 0.15  # the tool centre over the wall tops while reading (R08 row 375, 15.6 cm: the rack beside the laptop in the wrist view)
READ_ASIDE_M = (0.0, 0.025, -0.025)  # where the hand reads from, across the slot: over it, then beside it either way
START_TCP_M = 0.13  # the descent starts here: the bottom 0-3 cm over the wall tops
DEEPEST_TCP_M = 0.045  # the descent's last target: the bottom past the floor for a grip at the hinge edge
STEP_M = 0.005
STALL = 0.3  # a step that moved the tool centre less than this share of STEP_M: held up (the headset's rest pass)
# store round 7 (store/round7/README.md, class L3): over the walls a descent step is one primitive, and the first step that moved less than
# WALL_MOVED x STEP_M or ended WALL_SHORT_M or more short of its target ends the descent "held_up". Before, a step's target was sent up to three
# times and the next was 5 mm lower until two steps in a row had stalled: round 6 random g0 (both attempts) pressed the laptop on a wall top
# for 19 and 26 rows, the targets up to 12.7 mm under the hand, the gripper opening reading falling from 0.053 to 0; after it the bottom
# met the floor without a clear stop and the laptop tipped. The free descent over the walls moves 3.5-5.9 mm a step and ends at most 1.8 mm
# short (round 6 dev, 4 successes and the 2 failures before the wall); the first step on a wall top moved 1.9 and 2.6 mm, 4.3 and 4.1 short.
WALL_MOVED = 0.5
WALL_SHORT_M = 0.003
# store round 5 (wallx-round1.md "Round 5"): in the slot (tool centre at most SEATED_MAX_M over the wall tops) one step is enough to stop: one
# that moved less than CONTACT_MOVED x STEP_M, or that ended CONTACT_SHORT_M or more short of its target. The bottom is then on the floor
# (tool centre 7.2-7.5 cm over the tops at a grip LEVER_M under the hinge edge, the clean stops of round 3 std g2, round 4 std g1/g2). Past it,
# held, the descent went on to DEEPEST_TCP_M in 6 of 10 dev runs, 1.8-2.9 cm more, the laptop pushed through or turned in the fingers: it tipped
# past 10 degrees while still held (round 4 rnd g1 row 990, rnd g0 row 690) or jumped in the grip (round 3 rnd g1 row 753), each 1-3 steps
# after the step this stop fires on (offline replay of the 10 dev runs' rows; the free descent moves 4.0-5.3 mm a step, 0.2-1.5 mm short).
CONTACT_MOVED = 0.8
CONTACT_SHORT_M = 0.0016
YAW_TOL_DEG = 0.4
YAW_LOOSE_DEG = 1.0
YAW_TRIES = 4
TURN_MAX_DEG = 25.0  # a heading this far off is not a hand's error over the rack: refused
GRIP_COMMAND = 0.0  # at least this tight (skill_opening): the fingers stop on the plate; OpenWAM's 0.06-0.13 let it turn on a wall's top
LEVEL_TOL_DEG = 0.5  # the fingers' line this close to level: 0.5 degrees is 1 mm across at the bottom edge
LEVEL_MAX_DEG = 20.0  # a fingers' line this far from level is not OpenWAM's carry (4-12 degrees): refused
LEVEL_TRIES = 2
TIGHT_SLIPPED_OPENING = 0.02  # under the tightened command the reading is the measured opening less 0.2 (0.05-0.10 on the laptop, B2 22:31): 0 is empty
READ_SPREAD_MAX_DEG = 2.5  # a wrist heading read from plate lines this far apart is not used, nor one from no rack line, nor one from fewer
READ_RACK_LINES_MIN = 3  # than READ_RACK_LINES_MIN rack lines with the plate lines over READ_SPREAD_FEW_RACK_DEG apart: over the 75 levelled
READ_SPREAD_FEW_RACK_DEG = 0.9  # reads of 22:31 and 23:00 (the truth, offline) the kept 67 are within 1.2 degrees but the first read after levelling (2-3, short)
# Rounds 6-7 (392 reads against the truth at each read): with 3 or more rack lines, plate lines 1.5-2.5 degrees apart read within 0.2-0.65
# (median; 26 reads, at most 2.9), and 1.5 had dropped the only reads from beside at std g1 l29 (0.7-0.9 off): the cut is 2.5
LEVER_M = 0.118  # the tool centre to the plate's bottom edge, along the plate: 0.116-0.123 over the round-3 reads (the truth, offline). The
# plate's normal is taken along the fingers' line (+link y) as OpenWAM's hand-over leaves it, tilted up from it by the lid reading
# store round 7 (store/round7/README.md, out-ht13/out-ht14, the truth offline): the lid reading is not the plate's lean when it is small.
# On the white-lid laptops the wrist's lid count takes in the rack's white base: 3.1-5.9 degrees read where the lean was 0.9-2.6; on the
# dark-lid one it reads 0-1.4 at 0.4-4.0. With the rack placed exactly (the wrist's base-edge reading) that put the bottom edge 5-8.6 mm
# to one side on the white lids: on a wall top, the laptop slid 4-5 cm up through the fingers before it slipped in. After the grip is tightened
# and the hand levelled the lean at the last read lay in 0.4-4.0 degrees over 17 trial runs, median 1.7, always to the lid's side. So a lid
# reading under LID_TRUST_DEG places the bottom edge by LEAN_IN_GRIP_DEG; at or over it (OpenWAM's carries, 4-12 degrees and more, which the
# reading was fitted on; one WallX read of 6.5 at 6.0 true) it is used as read. The refusals and the chase stop still use the reading.
LEAN_IN_GRIP_DEG = 1.8
LID_TRUST_DEG = 6.0
BOTTOM_TOL_M = 0.0015  # a bottom edge predicted this close to where it should be is not moved for
PLACE_TRIES = 4  # moves across, each read again, at the hover; PLACE_TRIES_LOW more at the descent's start. One start's plate swung 5 degrees
PLACE_TRIES_LOW = 2  # further in the grip as the hand moved across (round 4, R08 std g2: the bottom moved 3 of the hand's 14 mm), so a move is
PLACE_SPEED = 0.002  # read again and corrected, the moves slow (SPEED_FINE is 4 mm a row)
PLACE_READS = 2  # reads after a move until one gives the tilt in the grip: a stale tilt is not placed on
TILT_MAX_DEG = 20.0  # a plate read this far off plumb is not OpenWAM's hand-over (1-17 degrees in the grip, round 3): refused
PLACE_MAX_M = 0.015  # the moves across after the insert's first go at most this far from where it ended. Validation, std g1 l29: each cm
TILT_GROW_DEG = 2.0  # turned the plate 3.5 degrees further in the grip, its bottom edge fell behind, the next move chased it: 4 cm, 17
TILT_GROWN_MOVES = 2  # degrees (the truth, offline). After this many moves in a row each grew the tilt this much, no more; one swing that
DESCEND_TILT_MAX_DEG = 11.0  # stays (round 4) is placed again. A plate read further
DESCEND_SETTLE_ROWS = 10  # off plumb than the walls take (about 11; the passing runs reached 5-11) is held still, read again, not lowered
CROSS_LIFT_M = 0.04  # a move across at the hover goes this much higher and comes down after: OpenWAM's grip can leave the plate turned 24-31
CROSS_FREE_M = 0.004  # degrees in its own plane (round 6, std g1 l29 and g2 l5), its lowest corner 7-22 mm under the wall tops at the hover;
# moved across there it caught a wall's face and the plate turned 8-17 degrees further across in the grip (10 of 10 runs; the truth, offline).
# 4 cm puts the lowest corner seen over the 8 debug starts 18 mm over the tops. Moves shorter than CROSS_FREE_M stay at their height
ACROSS_TRIES_M = (0.0, 0.002, -0.002, 0.004, -0.004)
RESERVE_ROWS = 50  # no further try with fewer rows than this left: the release, the rise and the read need them
RISE_M = 0.12
RACK_SURE = 0.3
HELD_OPENING = 0.05  # under a closed command: 0 on nothing or after a slip, above this on something (an aid, not a width)
HOLD_OPENING = 0.6
HAND_OVER_TABLE_M = 0.08
SPEED_FREE, SPEED_CARRY, SPEED_FINE = 0.016, 0.010, 0.004
TURN_TOL_RAD = 0.002
SETTLE_M, SETTLE_RAD = 0.0005, 0.002
SETTLE_HOLDS = 3
HOLDS = 2
STILL_M, STILL_RAD = 0.002, 0.01
BLOCKED_AFTER = 2
ARMS = ("right", "left")


class _Stop(Exception):
    """The interface stops here; the text is the status."""


def _geom():
    from .rescue_skills import geom
    return geom


def _angle(a, b):
    from .rescue_skills import angle_between
    return angle_between(a, b)


def _r(v, digits=4):
    return [round(float(x), digits) for x in v]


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


def _go(api, arm, tcp, quat, gripper, speed, tolerance_m=0.003, ang_tol=0.03, max_primitives=40):
    """Toward a tool centre target at ``speed`` m a row, each primitive from the measured pose: reached, residual, blocked (rescue_toast._go,
    with the turn's tolerance a parameter: the heading is corrected to tenths of a degree)."""
    from .rescue_skills import quat_from_rotvec, quat_mul, rotvec_between
    goal = _geom().link_for_tcp(tcp, quat)
    limits = api.limits
    lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
    still, before, dist, ang = 0, None, float("inf"), float("inf")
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
        if dist <= tolerance_m and ang <= ang_tol:
            return {"reached": True, "residual_m": round(dist, 4), "residual_deg": round(math.degrees(ang), 2), "blocked": False}
        if still >= BLOCKED_AFTER:
            return {"reached": False, "residual_m": round(dist, 4), "residual_deg": round(math.degrees(ang), 2), "blocked": True}
        frac = min(1.0, min(lim_t, speed * 5) / max(dist, 1e-9), lim_r / max(ang, 1e-9))
        q_next = _geom().unit(quat_mul(quat_from_rotvec(rv * frac), q))
        steps = max(1, min(5, math.ceil(max(dist * frac / speed, ang * frac / limits["row_max_rotation_rad"]) + 1e-9)))
        api._eef(arm, p + dp * frac, q_next, gripper, steps)
    return {"reached": False, "residual_m": round(dist, 4), "residual_deg": round(math.degrees(ang), 2), "blocked": False}


def _across(api, arm, xy, z, quat, speed, tolerance_m=0.002):
    """The tool centre to ``xy`` at height ``z`` over the walls: a move across longer than CROSS_FREE_M goes up to CROSS_LIFT_M over ``z``
    (or stays higher), across there and down after, so a corner of the plate hanging under the wall tops does not catch a wall."""
    now = _tcp(api, arm)
    if math.hypot(float(xy[0] - now[0]), float(xy[1] - now[1])) <= CROSS_FREE_M:
        return _go(api, arm, [xy[0], xy[1], z], quat, "closed", speed, tolerance_m=tolerance_m)
    high = max(float(now[2]), z + CROSS_LIFT_M)
    up = _go(api, arm, [now[0], now[1], high], quat, "closed", SPEED_FINE, tolerance_m=0.002)  # straight up and down slowly: at SPEED_CARRY
    over = _go(api, arm, [xy[0], xy[1], high], quat, "closed", speed, tolerance_m=0.002)  # each leg let the plate slide 3 mm down the
    down = _go(api, arm, [xy[0], xy[1], z], quat, "closed", SPEED_FINE, tolerance_m=tolerance_m)  # fingers (round 7, std g2 l14)
    return {**down, "lifted": [up["reached"], over["reached"]]}


def _rot(quat):
    """wxyz to a rotation matrix (as perception.pose_geometry.quat_matrix; that module needs OpenCV, which the worker does not import)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat(api, arm):
    return np.asarray(api._state()["eef"][arm]["quaternion_wxyz"], dtype=float)


def _tcp(api, arm):
    return np.asarray(api._tcp(arm), dtype=float)


def _read(api, label, near, log, cameras=None):
    """One reading with every hand still."""
    for arm in ARMS:
        _settle(api, arm)
    reading = api.locate(label, cameras=cameras, near=None if near is None else [float(v) for v in near[:3]])
    entry = {"read": label}
    if cameras:
        entry["cameras"] = list(cameras)
    if reading is not None:
        entry.update({k: reading[k] for k in ("pos", "confidence", "note") if k in reading})
        if reading.get("yaw"):
            entry["yaw"] = round(float(reading["yaw"][0]["deg"]), 2)
        if "store" in reading:
            entry["store"] = reading["store"]
    log.append(entry)
    return reading


def _holding(api, arm):
    """The arm closed on something over the table (the right one first); the opening is an aid: the command, rate limited."""
    state = api._state()
    for a in ARMS if arm is None else (arm,):
        opening = float(state["eef"][a]["gripper_opening"])
        if HELD_OPENING < opening <= HOLD_OPENING and _tcp(api, a)[2] >= TABLE_Z + HAND_OVER_TABLE_M:
            return a
    raise _Stop("not_holding")


def _slot_axes(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])


def _over(api, arm, middle, yaw_deg, across_m):
    """The tool centre (x, y) that puts the held laptop's middle plane ``across_m`` across the slot from its middle, the hand as it is now."""
    _, across = _slot_axes(yaw_deg)
    hand_y = _rot(_quat(api, arm))[:, 1]
    hand_y = hand_y - np.array([0.0, 0.0, hand_y[2]])
    return np.asarray(middle[:2], dtype=float) + across[:2] * across_m - hand_y[:2] * PLATE_Y_IN_HAND_M


def _fold_deg(deg):
    """An angle between two lines (not directions), in (-90, 90]."""
    return -((-deg + 90.0) % 180.0 - 90.0)


def _heading(api, arm):
    """The fingers' line's heading over the table, in degrees."""
    y = _rot(_quat(api, arm))[:, 1]
    return math.degrees(math.atan2(float(y[1]), float(y[0])))


def _turn(api, arm, deg, out):
    """The hand about the vertical through its tool centre by ``deg``."""
    from .rescue_skills import quat_mul
    a = math.radians(deg)
    quat = _geom().unit(quat_mul((math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)), tuple(_quat(api, arm))))
    out.append({"turn_deg": round(deg, 2), **_go(api, arm, _tcp(api, arm), quat, "closed", SPEED_FINE, tolerance_m=0.002, ang_tol=TURN_TOL_RAD)})


def _tighten(api, arm):
    """The grip at least GRIP_COMMAND tight (a tighter one is kept): the measured opening after."""
    api._set_opening(arm, GRIP_COMMAND, 2)
    return {"command": GRIP_COMMAND, "opening": round(float(api._state()["eef"][arm]["gripper_opening"]), 4)}


def _level(api, arm, out):
    """The hand turned about the horizontal line across its fingers' line, the tool centre kept, until that line (link y) is level within
    LEVEL_TOL_DEG: the held plate's normal follows it, so the plate hangs plumb. The last tilt read, in degrees (up positive)."""
    from .rescue_skills import quat_from_rotvec, quat_mul
    tilt = 0.0
    for k in range(LEVEL_TRIES + 1):
        y = _rot(_quat(api, arm))[:, 1]
        tilt = math.degrees(math.asin(max(-1.0, min(1.0, float(y[2])))))
        if abs(tilt) <= LEVEL_TOL_DEG or k == LEVEL_TRIES:
            return tilt
        if abs(tilt) > LEVEL_MAX_DEG:
            raise _Stop("tilt_too_far")
        level = y - np.array([0.0, 0.0, y[2]])
        axis = np.cross(y, level / np.linalg.norm(level))
        rv = axis / np.linalg.norm(axis) * math.radians(abs(tilt))  # y about y x level by its angle to the level: onto the level
        quat = _geom().unit(quat_mul(quat_from_rotvec(rv), tuple(_quat(api, arm))))
        out.append({"level_deg": round(-tilt, 2), **_go(api, arm, _tcp(api, arm), quat, "closed", SPEED_FINE, tolerance_m=0.002,
                                                       ang_tol=TURN_TOL_RAD)})
    return tilt


def _hand_tilt(api, arm):
    """The fingers' line (link y) up from the level, in degrees."""
    y = _rot(_quat(api, arm))[:, 1]
    return math.degrees(math.asin(max(-1.0, min(1.0, float(y[2])))))


def _bottom(api, arm, middle, yaw_deg, rel_tilt):
    """Where the held plate's bottom edge hangs across the slot from its middle (m), and the plate's tilt as read (degrees): the plate's
    normal along the fingers' line turned up ``rel_tilt`` (the lid reading; 0 unread). The bottom edge is LEVER_M x sin(lean) along that
    line's level part from under the tool centre, the lean in the grip the reading when it is LID_TRUST_DEG or more, else LEAN_IN_GRIP_DEG."""
    _, across = _slot_axes(yaw_deg)
    y = _rot(_quat(api, arm))[:, 1]
    level = np.array([y[0], y[1], 0.0]) / max(1e-9, math.hypot(float(y[0]), float(y[1])))
    read = float(rel_tilt or 0.0)
    tilt = _hand_tilt(api, arm) + read
    if abs(tilt) > TILT_MAX_DEG:
        raise _Stop("plate_tilt_too_far")
    lean = _hand_tilt(api, arm) + (read if read >= LID_TRUST_DEG else LEAN_IN_GRIP_DEG)
    edge = float((_tcp(api, arm)[:2] - np.asarray(middle[:2], dtype=float)) @ across[:2]) + LEVER_M * math.sin(math.radians(lean)) * float(level @ across)
    return edge, tilt


def _place(api, arm, middle, yaw_deg, z, out, across_m=0.0, tries=PLACE_TRIES, lift=False):
    """At height ``z``, the hand moved across (its orientation kept; ``lift``: each move over the walls, ``_across``) until the bottom edge is
    predicted within BOTTOM_TOL_M of ``across_m`` from the slot's middle, the tilt in the grip read again after each move (``tries`` moves at
    most; the later moves of the insert within PLACE_MAX_M of where its first ended, none after TILT_GROWN_MOVES moves in a row each turned
    the plate TILT_GROW_DEG further off plumb). The last tilt off plumb."""
    _, across = _slot_axes(yaw_deg)
    if out.get("chase_stopped"):
        tries = 0
    last, grown = None, 0
    for k in range(tries + 1):
        rel = out["plate_rel_tilt_deg"][-1] if out.get("plate_rel_tilt_deg") else None
        edge, tilt = _bottom(api, arm, middle, yaw_deg, rel)
        out.setdefault("bottom", []).append({"across_m": round(edge, 4), "tilt_deg": round(tilt, 1), "rel_tilt_deg": rel})
        grown = grown + 1 if last is not None and abs(tilt) >= abs(last) + TILT_GROW_DEG else 0
        if grown >= TILT_GROWN_MOVES:
            out.setdefault("chase_stopped", []).append(len(out["bottom"]))
            return tilt
        last = tilt
        if abs(edge - across_m) <= BOTTOM_TOL_M or k == tries:
            return tilt
        here = float(_tcp(api, arm)[:2] @ across[:2])
        began = out.get("place_from_m")
        step = across_m - edge if began is None else max(began - PLACE_MAX_M, min(began + PLACE_MAX_M, here + across_m - edge)) - here
        if abs(step) < 1e-4:
            out.setdefault("place_capped", []).append(len(out["bottom"]))
            return tilt
        xy = _tcp(api, arm)[:2] + across[:2] * step
        out.setdefault("places", []).append(_across(api, arm, xy, z, _quat(api, arm), PLACE_SPEED, tolerance_m=0.001) if lift
                                            else _go(api, arm, [xy[0], xy[1], z], _quat(api, arm), "closed", PLACE_SPEED, tolerance_m=0.001))
        out.setdefault("place_from_m", float(_tcp(api, arm)[:2] @ across[:2]))
        before = len(out.get("plate_rel_tilt_deg") or [])
        for _ in range(PLACE_READS):
            _align(api, arm, middle, out, tries=0)
            if len(out.get("plate_rel_tilt_deg") or []) > before:
                break
        else:
            out.setdefault("stale_tilt", []).append(len(out["bottom"]))
    return last


def _align(api, arm, near, out, tries=YAW_TRIES):
    """Read the held laptop against the slot from the wrist camera (its tilt in the grip kept in ``out["plate_rel_tilt_deg"]``); turn the hand
    until its heading is within YAW_TOL_DEG of the slot's (``tries`` turns at most): the last reading. ``near`` is the slot's middle as kept
    (the insert's own array): a reading that places the rack across the slot (``rack_across_m``) moves it, in place."""
    reading, turns, last = None, 0, None
    while True:
        reading = _read(api, "slot", near, out["log"], cameras=[f"cam_{arm}_wrist"])
        held = ((reading or {}).get("store") or {}).get("held")
        if held is None:
            return _turned(last, out) if turns else None
        if held.get("rack_across_m") is not None and hasattr(near, "__setitem__"):
            # round 7: the wrist read the rack's place across the slot from its base's edges; ``near`` is the insert's slot middle and moves
            # there (the head camera's reading at row 0 was 7 mm off across on random g0, rounds 3-6: the laptop went down outside a wall)
            out.setdefault("rack_wrist", []).append({"across_m": held["rack_across_m"], "xy": _r(reading["pos"][:2])})
            near[0], near[1] = float(reading["pos"][0]), float(reading["pos"][1])
        if held.get("classified") == "lid_only":  # the plate's edges unseen: its tilt in the grip, no heading
            out.setdefault("plate_rel_tilt_deg", []).append(held.get("plate_rel_tilt_deg"))
            return _turned(last, out) if turns else None
        spread, rack_lines = float(held.get("plate_spread_deg") or 0.0), int((held.get("lines") or {}).get("rack") or 0)
        if spread > READ_SPREAD_MAX_DEG or rack_lines == 0 or (rack_lines < READ_RACK_LINES_MIN and spread > READ_SPREAD_FEW_RACK_DEG):  # read again from beside
            out.setdefault("loose_reads", []).append({k_: held.get(k_) for k_ in ("rel_yaw_deg", "plate_spread_deg", "lines")})
            return _turned(last, out) if turns else None
        out.setdefault("plate_rel_tilt_deg", []).append(held.get("plate_rel_tilt_deg"))
        rel = float(held["rel_yaw_deg"])
        out["rel_yaw_deg"].append(rel)
        if abs(rel) <= YAW_TOL_DEG or turns == tries:
            return reading
        if abs(rel) > TURN_MAX_DEG:
            raise _Stop("turn_too_far")
        _turn(api, arm, -rel, out["turns"])
        turns, last = turns + 1, reading


def _turned(last, out):
    """After a turn by a heading read, a read again that gives no heading (the lid only, or loose): the turn is kept, the last read's
    reading with the heading the turn left (0), unconfirmed. Round 7b, std g1 l29 and g2 l5: the read again after a good read and its turn
    gave the lid only or no rack line, and the read was dropped with the turn made; the reads from beside then gave none either."""
    held = dict(last["store"]["held"], rel_yaw_deg=0.0, unconfirmed=True)
    out.setdefault("unconfirmed_turns", []).append(round(float(last["store"]["held"]["rel_yaw_deg"]), 2))
    return dict(last, store=dict(last["store"], held=held))


def _descend(api, arm, xy, quat, top_z):
    """Down from where the hand is, over ``xy``, in STEP_M steps of one primitive each, until one step falls short: over the walls (WALL_MOVED,
    WALL_SHORT_M: the laptop stands on a wall top, "held_up"), in the slot (CONTACT_MOVED, CONTACT_SHORT_M: the bottom on the floor,
    "contact"), or the tool centre reaches DEEPEST_TCP_M over the wall tops. A step's target is not sent again: what holds the laptop up is
    not pressed on."""
    goal = top_z + DEEPEST_TCP_M
    before = float(_tcp(api, arm)[2])
    z, steps = before, 0
    while True:
        z = max(min(z, before) - STEP_M, goal)
        _go(api, arm, [xy[0], xy[1], z], quat, "closed", SPEED_FINE, tolerance_m=0.002, max_primitives=1)
        steps += 1
        now = float(_tcp(api, arm)[2])
        moved, short = before - now, now - z
        before = now
        in_slot = now - top_z <= SEATED_MAX_M
        contact = in_slot and (moved < CONTACT_MOVED * STEP_M or short >= CONTACT_SHORT_M)
        held_up = not in_slot and (moved < WALL_MOVED * STEP_M or short >= WALL_SHORT_M)
        if contact or held_up or z <= goal + 1e-6:
            return {"tcp": _r(_tcp(api, arm)), "over_tops_m": round(now - top_z, 4), "steps": steps,
                    "stopped": "contact" if contact else "held_up" if held_up else "deepest",
                    "opening": round(float(api._state()["eef"][arm]["gripper_opening"]), 3)}  # recorded for the next post-mortem, not judged


def rack_insert_obs(api, arm=None, budget=SKILL_ROWS):
    """Set the closed laptop the hand holds upright into the rack's slot (``arm``: default the arm holding, the right one first)."""
    return _run(api, "rack_insert_obs", budget, lambda out: _insert(api, arm, out))


def headset_hang_obs(api, budget=None):
    """Hang the headphones the left hand holds over the stand onto its cradle: centred across it from the head camera, then let go."""
    return _run(api, "headset_hang_obs", HANG_ROWS if budget is None else budget, lambda out: _hang(api, out))


def laptop_check_obs(api, budget=CHECK_ROWS):
    """Read, with the hands still, where the laptop is and whether it stands in the rack."""
    return _run(api, "laptop_check_obs", budget, lambda out: _check(api, out))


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


def _left(api):
    return None if api._skill_budget is None else api._skill_budget - api._skill_used


def _insert(api, arm, out):
    log = out["log"]
    arm = _holding(api, arm)
    out.update(arm=arm, rel_yaw_deg=[], turns=[])
    rack = _read(api, "rack", None, log)
    if rack is None or not rack.get("yaw") or float(rack.get("confidence") or 0.0) < RACK_SURE:
        raise _Stop("no_rack_reading")
    middle, yaw = np.asarray(rack["pos"], dtype=float), float(rack["yaw"][0]["deg"])
    top_z = float(middle[2]) + SLOT_TOP_Z
    out["rack"] = {"pos": _r(middle), "yaw_deg": round(yaw, 2)}
    # over the slot's middle, high, the hand as it holds the laptop
    quat = _quat(api, arm)
    now = _tcp(api, arm)
    carry = {"carry": True}
    log.append(carry)
    hover_z = top_z + HOVER_TCP_M
    high_z = hover_z + CROSS_LIFT_M  # carried and levelled over the walls (levelling swings the bottom edge across), read at the hover
    carry["up"] = _go(api, arm, [now[0], now[1], max(float(now[2]), high_z)], quat, "closed", SPEED_CARRY)
    xy = _over(api, arm, middle, yaw, 0.0)
    carry["over"] = _go(api, arm, [xy[0], xy[1], max(float(_tcp(api, arm)[2]), high_z)], quat, "closed", SPEED_CARRY, tolerance_m=0.002)
    _settle(api, arm)
    if float(api._state()["eef"][arm]["gripper_opening"]) <= HELD_OPENING:
        raise _Stop("slipped_in_carry")
    out["grip"] = _tighten(api, arm)
    if float(api._state()["eef"][arm]["gripper_opening"]) <= TIGHT_SLIPPED_OPENING:
        raise _Stop("slipped_in_grip")
    out["levels"] = []
    out["tilt_deg"] = [round(_level(api, arm, out["levels"]), 2)]
    # the fingers' line (the plate's normal within 2 degrees, round 7 truth) turned across the slot as the head camera read it: a plate 12
    # degrees off showed the wrist only its lid from every place (std g2 l5, rounds 5-7); the wrist reading turns the rest
    pre = _fold_deg(yaw + 90.0 - _heading(api, arm))
    out["pre_turn"] = []
    if YAW_TOL_DEG < abs(pre) <= TURN_MAX_DEG:
        _turn(api, arm, pre, out["pre_turn"])
    quat = _quat(api, arm)  # levelled: the moves to read from beside keep it
    now = _tcp(api, arm)
    carry["down"] = _go(api, arm, [now[0], now[1], hover_z], quat, "closed", SPEED_FINE, tolerance_m=0.002)
    reading = None
    for k, aside in enumerate(READ_ASIDE_M):  # the laptop may hide the rack from over its middle: read from beside it
        if k:
            quat = _quat(api, arm)  # as levelled, or as turned to the heading
            xy = _over(api, arm, middle, yaw, aside)
            carry[f"aside_{k}"] = _across(api, arm, xy, hover_z, quat, PLACE_SPEED)  # over the walls: at the hover a turned plate's corner
            # caught a wall's face (round 6 had put it down to the speed: slowed, it caught all the same)
        reading = _align(api, arm, middle, out)
        if reading is not None:
            out["read_aside_m"] = aside
            break
    if reading is None:
        raise _Stop("slot_not_seen")
    held = reading["store"]["held"]
    out["held"] = {k: held.get(k) for k in ("rel_yaw_deg", "plate_yaw_deg", "strip_px", "lines", "classified", "plate_spread_deg", "lid_px", "plate_rel_tilt_deg")}
    if abs(float(held["rel_yaw_deg"])) > YAW_LOOSE_DEG:
        raise _Stop("misaligned")
    yaw = float(reading["yaw"][0]["deg"])  # the slot's heading as the wrist read it
    _place(api, arm, middle, yaw, hover_z, out, lift=True)
    quat = _quat(api, arm)
    tries, deepest = [], None
    for k, across in enumerate(ACROSS_TRIES_M):
        if k and _left(api) is not None and _left(api) < RESERVE_ROWS:
            out["tries_cut"] = "rows kept for the release and the read"
            break
        now = _tcp(api, arm)
        start_z = top_z + START_TCP_M
        _go(api, arm, [now[0], now[1], max(float(now[2]), start_z)], quat, "closed", SPEED_FINE, tolerance_m=0.002)
        if k:  # level and the heading again before each further try: a stop on the walls may have turned the laptop in the fingers
            _settle(api, arm)
            out["tilt_deg"].append(round(_level(api, arm, out["levels"]), 2))
            again = _align(api, arm, middle, out, tries=1)
            quat = _quat(api, arm)
            if again is not None and abs(float(again["store"]["held"]["rel_yaw_deg"])) > YAW_LOOSE_DEG:
                tries.append({"across_m": across, "skipped": "misaligned"})
                continue
        else:
            _align(api, arm, middle, out, tries=0)  # the tilt in the grip again, the bottom edge 1-2 cm over the wall tops
        tilt = _place(api, arm, middle, yaw, start_z, out, across_m=across, tries=PLACE_TRIES_LOW)  # the bottom edge ``across`` from the middle
        if tilt is not None and abs(tilt) > DESCEND_TILT_MAX_DEG:  # held still, read again: lowered only if it hangs back within the walls' reach
            for _ in range(DESCEND_SETTLE_ROWS // 5):  # a hold is 1..5 rows (round 6 asked for 10 in one: refused)
                api._hold(5)
            _align(api, arm, middle, out, tries=0)
            tilt = _place(api, arm, middle, yaw, start_z, out, across_m=across, tries=0)
            if tilt is not None and abs(tilt) > DESCEND_TILT_MAX_DEG:
                raise _Stop("plate_tilt_too_far")
        xy = _tcp(api, arm)[:2]
        stop = _descend(api, arm, xy, quat, top_z)
        stop["across_m"] = across
        tries.append(stop)
        if deepest is None or stop["over_tops_m"] < deepest["over_tops_m"]:
            deepest = stop
        if stop["over_tops_m"] <= SEATED_MAX_M:
            break
    out["descents"] = tries
    if deepest is None:
        raise _Stop("misaligned")
    if deepest is not tries[-1]:  # back to the deepest try's place
        now = _tcp(api, arm)
        _go(api, arm, [now[0], now[1], top_z + START_TCP_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
        _go(api, arm, [deepest["tcp"][0], deepest["tcp"][1], top_z + START_TCP_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
        _descend(api, arm, deepest["tcp"][:2], quat, top_z)
    here = _tcp(api, arm)
    out["stop_over_tops_m"] = round(float(here[2]) - top_z, 4)
    seated = float(here[2]) - top_z <= SEATED_MAX_M
    _settle(api, arm)
    for _ in range(HOLDS):
        api._hold(5, gripper="open", arm=arm)
    out["opening_released"] = round(float(api._state()["eef"][arm]["gripper_opening"]), 4)
    here = _tcp(api, arm)
    _go(api, arm, [here[0], here[1], here[2] + 0.03], quat, "open", SPEED_FINE)
    _go(api, arm, [here[0], here[1], here[2] + RISE_M], quat, "open", SPEED_FREE)
    verdict = _laptop_verdict(_read(api, "laptop", None, log))
    out["verify"] = verdict
    if verdict["verdict"] == "standing":
        return "stored"
    if verdict["verdict"] == "unknown":
        return "released_unverified" if seated else "released_high_unverified"
    return "not_standing"


def _laptop_verdict(reading):
    """standing (read at the rack, the upright outline fits best), at_rack_not_upright, elsewhere (place), or unknown (no reading)."""
    if reading is None:
        return {"verdict": "unknown"}
    store = reading.get("store") or {}
    out = {"place": store.get("place"), "standing": store.get("standing"), "fit": store.get("fit"), "area_px": store.get("area_px"),
           "pos": reading.get("pos"), "confidence": reading.get("confidence")}
    if store.get("place") == "rack":
        out["verdict"] = "standing" if store.get("standing") else "at_rack_not_upright"
    else:
        out["verdict"] = "elsewhere"
    return out


def _check(api, out):
    log = out["log"]
    out["rack"] = _read(api, "rack", None, log)
    out["laptop"] = _laptop_verdict(_read(api, "laptop", None, log))
    return out["laptop"]["verdict"]


# -- the headphones ----------------------------------------------------------------------------------------------------
# headset_hang_obs (store round 2 on WallX, experiments/review-ladder/store/wallx-round1.md): WallX's left hand brings the headphones over
# the stand with the cups straddling the saddle, then lets go with the band's bridge 2.2-5.6 cm across the cradle toward the robot, and
# they slide off (9 of 11 releases; the 2 that stayed were within 4 mm). Moved by the truth to within 1.6 cm across, 10 of 10 stayed, the
# cups kept straddling (truth-fed probe v3/v5, a skill check; lifting them clear tilted them in the grip and they landed on the saddle, v4).
# Here, perception only: the cradle from the stand's post (api.locate("pole"), kept from before the hand-over), the bridge from the head
# camera's band top on a plane at a known height over the cradle (api.locate("headset_hang", near=[.., .., z])). First read at the
# hand-over (HANG_FIRST_M, WallX's hand-over height), moved across up HANG_LIFT_M, then lowered a step at a time until the band rests on
# the saddle: the hand went down and the band's top did not (the cups slide in the fingers, the arm does not stop: out-ht2). Read resting
# (HANG_CONTACT_M); let go within HANG_ACROSS_OK_M, else up, across by at most HANG_FIX_MAX_M, rest again (HANG_FIXES). Lowered 3.8-4.1 cm
# across without the first move, the band missed the saddle and slid down its front (out-ht1, 3 of 4).
HANG_ROWS = 380  # inside a program's 400 rows (takeover_program.budget_steps); out-ht6 took 203-318 with the side view
HANG_ARM = "left"
HANG_CONTACT_M = 0.022  # the bridge over the cradle with the band resting on the saddle near its middle (out-ht2, the truth offline: model A
# 1.7-2.6 cm, D 1.8-1.9; off the middle it rests higher, C 3.8-4.2 at 2 cm across, and the reading then overstates the across)
HANG_FIRST_M = 0.025  # the bridge over the cradle at WallX's hand-overs (1.2-3.5 cm over out-ht1's 7, the truth offline): the first read's plane
HANG_ACROSS_OK_M = 0.010
HANG_ACROSS_MAX_M = 0.08  # a reading this far across is not WallX's hand-over at the stand (2.2-5.6 cm): refused
HANG_LIFT_M = 0.015
# store round 9 (store/round9/README.md, class H12; the truth offline in out-ht16/16c/17): on standard g0 WallX hands the headphones over
# held by one end of the band, leaning 27-29 degrees in the grip (the free end low), the bridge 0.1-1.2 cm under the cradle's height. Moved
# straight across they drag on the stand or a cup lands on the saddle, however exactly placed (truth-fed probe: 0 of 3); with the lean
# turned out first 2 of 3 hung. The head read's hold_elev_deg (the band's top over the left tool point, perception.store_locate) tells
# such a hold: 26.5-26.9 degrees on those three hand-overs against 36.3-58.8 on twelve of the other five cases, which hang as they are. A
# hold HANG_LEAN_MIN_DEG or more under HANG_LEVEL_ELEV_DEG (the level holds' middle) goes HANG_LEAN_LIFT_M straight up, clear of the saddle,
# is turned by that difference about the horizontal across the band (the tool point kept), the free end up, and is read again from the
# side before it is carried across; the rest pass then starts higher (HANG_LEAN_LOWER_MAX_M), nothing is taken back along (the turn brings
# the bridge about 3 cm toward the hand) and the turn about the vertical of round 6 is not tried on it.
HANG_LEVEL_ELEV_DEG = 52.0
HANG_LEAN_MIN_DEG = 20.0
HANG_LEAN_MAX_DEG = 35.0
HANG_LEAN_LIFT_M = 0.055
HANG_LEAN_LOWER_MAX_M = 0.10
HANG_ON_LEVEL_PX = 60  # let go turned level the hand is stopped 7-9 cm over the cradle and the band drops onto the saddle: its top went
# down 33 and 42 px in out-ht18's two (hung by the truth, read "not_on_stand" under HANG_ON_PX); to the table from there it is 100 and more
HANG_LIFT_RETRY_M = 0.03  # round 4: the first move across held up (the arm's own reading), up this much more where it stopped and the move
# again, once (round 3 dev 6 std g0, out-ht9/ht10: the bridge 1.2 cm under the cradle top, 4.8 cm across; lifted 1.5 cm the 6.3 cm move was
# held up by the stand, every later pass stopped, "not_rested"). The side view's band top is no guide to it: on the standard layouts' tilted
# model A/B it reads 1.7-3.7 cm over the bridge (ht7-ht10, the truth offline), +2.6 cm on that hand-over. Moves not held up are as before
HANG_LOWER_MAX_M = 0.06  # the band still following the hand this far down: beside the saddle
HANG_REST_STEP_M = 0.01
HANG_REST_PX = 2.0  # the band's top moving less than this while the hand went down a step, HANG_REST_STEPS steps in a row: resting. The true
HANG_REST_STEPS = 2  # bridge projected (out-ht1/2, rest_check.py): following moved +3.0..+24.3 px standard, +3.2..+13.9 random, none under 2;
# resting -5.6..+5.1 / -3.7..+2.5, 2 of 10 / 1 of 9 over 2. SAM3's box jitter is not in that and the margin is 1 px, so two steps: a missed
# rest costs a cm more (the cups slide in the fingers), a false one lets go in the air
HANG_FIXES = 2  # moves after resting, each at most HANG_FIX_MAX_M: a reading off the middle overstates the across
HANG_FIX_MAX_M = 0.015
HANG_ON_M = 0.05  # after letting go, the band read near the cradle within this across and HANG_ON_PX of where it rested: on the stand (model C
HANG_ON_PX = 12  # stayed 2.3-3.3 cm short, v5; fallen to the table the band's top drops 6 px a cm, 11 cm and more)
HANG_RISE_M = 0.08
HANG_SETTLE_HOLDS = 6
HANG_VIEW_DISTANCE_M = 0.28  # the right wrist camera from the band, looking along -x
HANG_VIEW_DOWN_DEG = 30.0  # down, the gripper level (the mount's own tilt): a cm across is about 14 px, whatever the band's height
HANG_VIEW_UP_M = 0.10  # the right hand up first, clear of the table, both ways
HANG_VIEW_TOL_M = 0.02  # the view used within this of its pose (out-hv2: 3 of 7 stopped short by under 2 cm and read alike)
# the side view's poses in turn, (distance, down degrees, up first): the second higher and steeper when the first is not reached (out-ht7,
# round 2 dev 6's own hand-overs: on both standard layouts the right hand was held up 2.6 and 4.6 cm short of the first and the head camera
# read alone, B off by +3.1..+3.9 cm, and it fell). The side reading projects through the wrist camera's actual pose, so any pose reads.
# Round 4: a pose turned HANG_VIEW_YAW_DEG about the aim toward the right arm's base (-y) comes second (round 3 dev 6 std g1, and ht8: the
# view over a stand at y +0.05 is past the right arm's reach, the commanded pose not clipped, the hand stopped 2.5 / 4.6 cm short, the 45
# degree pose 11-12 cm short; at y -0.03 it was reached to 1.7 mm). Its camera sits 10 cm, its tool centre 7.5 cm, further toward -y (1.7 cm further along -x). The side reading meets the
# band's ray with the plane x = cradle x, so the turn adds about along * tan(yaw) to the across: +-0.7 cm for the +-1.5 cm along left.
HANG_VIEW_YAW_DEG = -25.0
HANG_VIEWS = ((HANG_VIEW_DISTANCE_M, HANG_VIEW_DOWN_DEG, HANG_VIEW_UP_M, 0.0), (HANG_VIEW_DISTANCE_M, HANG_VIEW_DOWN_DEG, HANG_VIEW_UP_M, HANG_VIEW_YAW_DEG),
              (0.28, 45.0, 0.18, 0.0))
HANG_BELOW_M = 0.02  # the side view's band top this far under the cradle at the hand-over: the headphones are off the saddle, not held over
# it (out-ht7 std g0: 5.0-5.2 cm under, turned -48 degrees before the skill moved, every later "rest" was the band not moving at all and it
# was let go three times; the five others read 1.6-4.7 cm over): kept held, handed back ("below_saddle")
HANG_ALONG_FROM_M = 0.025  # the head camera's along (world x) over this: the hand back by it, at most HANG_ALONG_FIX_MAX_M, once. WallX's
HANG_ALONG_FIX_MAX_M = 0.015  # hand-overs sat +0.8..+4.5 cm along; A at +3-4 cm slid off the saddle's end twice, at +1.9 it hung (out-ht3/4).
# The head's along reads 0.0 +- 0.6 cm on standard layouts but +1.1..+5.7 cm too far on random ones (stands turned 23 degrees), always
# overstated: so capped, a 1.5 cm move from a reading over 2.5 cm leaves a hand-over at +0.8 cm at worst -0.7
HANG_PROPPED_M = 0.045  # round 6 (failures H2/H10): the side view's band top this far over the cradle when the hand stops is a band propped up
# (a cup on the post), not resting on the saddle. Dev l0 rows of rounds 2-5 (experiments/review-ladder/store/round6/): random g0's four
# releases read 4.8-5.1 cm with the official headset check false at every one of them, two fell (rounds 3 and 5, off the saddle 60-110 rows
# after the release); the nine releases with the check true read 2.3-4.2. The side reads the band top within -0.7..+0.2 cm of the bridge on
# the random layouts' models; on the standard layouts' tilted A/B 1.7-3.7 cm high (round 5 standard g0 read 5.1 and hung): such a stop gets
# the turns below and, if none rests lower, is let go as before
HANG_PROPPED_HAND_M = 0.0  # and the wrist stopped at or over the post top. Round 5 dev, success vs failure at the last pass before the
# release (observed left wrist z minus the post top): random g0 (failed, C model) +1.2 cm, the descent held up 0.6 cm short of its target;
# the successes went on down as the cups slid in the fingers: random g2 -1.5, standard g0 -2.6 (its side read 5.1 cm, the A model read
# high, and it hung), standard g2 -3.9, standard g1 -4.9. So a high side reading with the wrist below the post top is not turned
HANG_TWISTS_DEG = (-20.0, 20.0)  # H10: the band turned on the saddle, a cup held up on the post. Truth beside the side reads of the random g0
# truth trials (out-ht6/ht7/ht11, offline): every pass that read 4.7-5.2 cm had the band +30.7..+35.2 degrees (counter-clockwise) off the
# stand and 3.5-4.0 cm over the cradle, the check false; let go so, it self-centred in 3 of 5 trials and fell in 2 (and in round 5's dev run;
# the C model read 3.1-3.6 cm at +33 degrees in r1c's hand-over and self-centred twice: under HANG_PROPPED_M, not turned). The
# check takes up to 30 degrees. So clockwise first (positive = counter-clockwise about the world vertical, _twisted), then the other way;
# each 1.5 cm up, turned, lowered as a rest pass
HANG_TWIST_ROWS = 160  # a turn's lift, rest pass and side read (about 70 rows) and the release, rise and right hand home after (about 90)


def _twisted(quat, deg):
    """``quat`` turned ``deg`` about the world vertical."""
    from .rescue_skills import quat_mul
    a = math.radians(deg)
    return _geom().unit(quat_mul((math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)), tuple(quat)))


def _untwist(api, arm, quat, cradle, look, log, out, rest):
    """The band propped up (HANG_PROPPED_M from the side) where the hand stopped: lift HANG_LIFT_M, turn the hand by each of HANG_TWISTS_DEG,
    back down to the lowest it stopped at and on down as a rest pass (the cups slide up the fingers each time it is held up, so a later turn
    starts from lower). A turn after which the band rests, the side reads it under HANG_PROPPED_M and within HANG_ACROSS_OK_M across is
    kept (let go there). None kept: back down to that lowest stop, turned back as it was, and let go there as before. Returns the rest to let
    go from."""
    low, tries = _tcp(api, arm), []
    out["twists"] = tries
    for deg in HANG_TWISTS_DEG:
        if _left(api) is not None and _left(api) < HANG_TWIST_ROWS:
            tries.append({"turn_deg": deg, "skipped": "rows kept for the release"})
            break
        turned = _twisted(quat, deg)
        _go(api, arm, low + [0.0, 0.0, HANG_LIFT_M], _quat(api, arm), "closed", SPEED_FINE, tolerance_m=0.002)
        turn = _go(api, arm, low + [0.0, 0.0, HANG_LIFT_M], turned, "closed", SPEED_FINE, tolerance_m=0.002, ang_tol=0.02)
        _go(api, arm, low, turned, "closed", SPEED_FINE, tolerance_m=0.002, ang_tol=0.02)
        entry = {"turn_deg": deg, "turned": turn["reached"], "residual_deg": turn["residual_deg"]}
        tries.append(entry)
        try:
            again = _rest(api, arm, turned, cradle, log, out)
        except _Stop as stop:  # no reading on the way down: not kept
            entry["stopped"] = str(stop)
            continue
        seen = {}
        side = _side(api, look, log, seen)
        here = _tcp(api, arm)
        entry.update(rested=again is not None and again["rested"], side_m=None if side is None else round(side, 4),
                     hand_lower_m=round(float(low[2] - here[2]), 4))
        if "band_z" in seen:
            entry["side_band_m"] = round(float(seen["band_z"]) - float(cradle[2]), 4)
        if (again is not None and again["rested"] and side is not None and abs(side) <= HANG_ACROSS_OK_M
                and entry.get("side_band_m") is not None and entry["side_band_m"] < HANG_PROPPED_M):
            entry["kept"] = True
            return again
        if again is not None:
            low = np.array([low[0], low[1], min(float(low[2]), float(here[2]))])
    if any("turned" in t for t in tries):  # back as it was: up, turned back, down to the lowest stop
        _go(api, arm, low + [0.0, 0.0, HANG_LIFT_M], _quat(api, arm), "closed", SPEED_FINE, tolerance_m=0.002)
        _go(api, arm, low + [0.0, 0.0, HANG_LIFT_M], quat, "closed", SPEED_FINE, tolerance_m=0.002, ang_tol=0.02)
        _go(api, arm, low, quat, "closed", SPEED_FINE, tolerance_m=0.003)
    return rest


def _rest(api, arm, quat, cradle, log, out, lower_max=None):
    """Down HANG_REST_STEP_M at a time, the band read after each step, until it rests on the saddle: the hand went down a step and the band's
    top in the head camera moved less than HANG_REST_PX (it follows the hand by about 6 px), HANG_REST_STEPS steps in a row, or the arm
    stalled right after such a step. The cups slide in the fingers once the band is on the saddle, so the arm alone does not stop (out-ht2:
    the hand went 3.5-6 cm further, the bridge stayed 1.7-4.2 cm over the cradle); stalled with no still step before it, nothing in the
    image says the band rests (out-ht3: those stalls let go 2.7-3.9 cm over the cradle, one A fell turned 25 degrees): "blocked", not
    rested. Returns {across_m, top_px, rested}, or None after HANG_LOWER_MAX_M with the band still following."""
    start = float(_tcp(api, arm)[2])
    entry = {"read_at": "rest", "steps": []}
    out["passes"].append(entry)
    before = _band(api, cradle, log)
    still = 0
    while True:
        now = _tcp(api, arm)
        if start - float(now[2]) >= (HANG_LOWER_MAX_M if lower_max is None else lower_max) - 1e-6:
            entry["stopped"] = "deepest"
            return None
        _go(api, arm, now - [0.0, 0.0, HANG_REST_STEP_M], quat, "closed", SPEED_FINE, tolerance_m=0.002, max_primitives=6)
        down = float(now[2]) - float(_tcp(api, arm)[2])
        reading = _band(api, cradle, log)
        moved_px = reading["top_px"][0] - before["top_px"][0]
        entry["steps"].append({"hand_down_m": round(down, 4), "band_down_px": moved_px, "across_m": reading["across_m"]})
        before = reading
        if down < STALL * HANG_REST_STEP_M:  # the arm stopped: resting only if the band had already stopped following the step before
            stopped = "arm" if still >= 1 else "blocked"
        else:
            still = still + 1 if moved_px < HANG_REST_PX else 0  # a step past STALL counts whatever its length: held to 0.3-0.5 cm a step
            # (the cups dragging in the fingers) it fell between the stall and a half step and never counted (out-ht7 rnd g1: resting from the
            # first step by the truth, 20 steps, out of rows, never let go)
            stopped = "band" if still >= HANG_REST_STEPS else None
        if stopped:
            entry.update(stopped=stopped, across_m=reading["across_m"], hand_down_m=round(start - float(_tcp(api, arm)[2]), 4))
            return {"across_m": reading["across_m"], "top_px": reading["top_px"], "rested": stopped != "blocked"}


def _band(api, cradle, log):
    """The head camera's band top on the resting plane: what tells resting from following (the across is not refused here: on the wrong plane
    a band 6 cm up read +9.7 cm, out-ht4)."""
    reading = _read(api, "headset_hang", [cradle[0], cradle[1], float(cradle[2]) + HANG_CONTACT_M], log)
    store = (reading or {}).get("store") or {}
    if "across_m" not in store or "top_px" not in store:
        raise _Stop("no_headset_reading")
    return {"across_m": float(store["across_m"]), "top_px": store["top_px"]}


_WRIST_MOUNT = np.array(((0.0, 0.5, -0.8660254, 0.084842), (-1.0, 0.0, 0.0, 0.0), (0.0, 0.8660254, 0.5, 0.05094)))  # perception.pose_geometry's
_TCP_OFFSET = np.array((0.15, 0.0, 0.0))  # (that module needs OpenCV, which the worker does not import; tests hold them equal)


def _view_pose(target, distance=HANG_VIEW_DISTANCE_M, down_deg=HANG_VIEW_DOWN_DEG, yaw_deg=0.0):
    """The right hand's tool centre and wxyz quaternion for its wrist camera to look at ``target`` from +x, ``distance`` away and
    ``down_deg`` down, image columns along world y, all turned ``yaw_deg`` about the vertical through ``target`` (negative: the camera
    toward -y) (as pose_geometry.wrist_looking, which gives the link)."""
    a, b = math.radians(down_deg), math.radians(yaw_deg)
    turn = np.array([[math.cos(b), -math.sin(b), 0.0], [math.sin(b), math.cos(b), 0.0], [0.0, 0.0, 1.0]])
    z_cam = turn @ np.array([math.cos(a), 0.0, math.sin(a)])
    y_cam = turn @ np.array([-math.sin(a), 0.0, math.cos(a)])
    rot_ee = np.stack([np.cross(y_cam, z_cam), y_cam, z_cam], 1) @ _WRIST_MOUNT[:, :3].T
    link = np.asarray(target, dtype=float) + distance * z_cam - rot_ee @ _WRIST_MOUNT[:, 3]
    w = math.sqrt(max(0.0, 1.0 + np.trace(rot_ee))) / 2
    if w > 1e-6:
        quat = np.array([w, (rot_ee[2, 1] - rot_ee[1, 2]) / (4 * w), (rot_ee[0, 2] - rot_ee[2, 0]) / (4 * w), (rot_ee[1, 0] - rot_ee[0, 1]) / (4 * w)])
    else:  # a half turn: the axis from the diagonal
        axis = np.sqrt(np.clip((np.diag(rot_ee) + 1.0) / 2, 0.0, None))
        i = int(np.argmax(axis))
        axis = np.array([rot_ee[i, j] + (1.0 if i == j else 0.0) for j in range(3)])
        quat = np.array([0.0, *(axis / np.linalg.norm(axis))])
    return link + rot_ee @ _TCP_OFFSET, quat


def _look(api, aim, out):
    """The free right hand up and to the side view of ``aim``, the band as the head camera reads it at the hand-over (perception.pose_geometry
    .wrist_looking): its wrist camera reads the band's offset across whatever its height. Aimed at the cradle instead, 4-6 cm farther
    from the robot, it stopped short by 2.3-5.1 cm in 4 of 7 (out-ht5; aimed at the band out-hv2 reached 5 of 7 within 2 mm). None, the
    hand back where it was, when that hand holds something or the view is not reached within HANG_VIEW_TOL_M (the head camera reads alone)."""
    eef = api._state()["eef"]["right"]
    if float(eef.get("gripper_opening", 1.0)) < 0.5:
        out["view"] = {"used": False, "why": "the right hand is closed"}
        return None
    start = {"tcp": _tcp(api, "right"), "quat": _quat(api, "right")}
    tries = []
    for k, (distance, down_deg, up_m, yaw_deg) in enumerate(HANG_VIEWS):
        if k:  # back up over where it started before the next pose: held up on the way, the hand may be beside what stopped it
            _go(api, "right", start["tcp"] + [0.0, 0.0, up_m], start["quat"], "open", SPEED_FREE, tolerance_m=0.01, ang_tol=0.1, max_primitives=60)
        else:
            _go(api, "right", start["tcp"] + [0.0, 0.0, up_m], start["quat"], "open", SPEED_FREE, tolerance_m=0.01, ang_tol=0.1)
        tcp, quat = _view_pose(aim, distance, down_deg, yaw_deg)
        got = _go(api, "right", tcp, quat, "open", SPEED_FREE, tolerance_m=0.005, ang_tol=0.03, max_primitives=60)
        tries.append({"pose": k, "residual_m": got["residual_m"], "blocked": got["blocked"]})
        if got["residual_m"] <= HANG_VIEW_TOL_M:
            break
    out["view"] = {"used": tries[-1]["residual_m"] <= HANG_VIEW_TOL_M, "residual_m": tries[-1]["residual_m"], "blocked": tries[-1]["blocked"],
                   "pose": tries[-1]["pose"], "tries": tries}
    if not out["view"]["used"]:
        _unlook(api, start, out)
        return None
    return start


def _unlook(api, start, out):
    """The right hand up and home from the side view (out-hv2: 48-55 rows there, 48-51 back)."""
    try:
        _go(api, "right", start["tcp"] + [0.0, 0.0, HANG_VIEW_UP_M], start["quat"], "open", SPEED_FREE, tolerance_m=0.01, ang_tol=0.1, max_primitives=60)
        out["right_home"] = _go(api, "right", start["tcp"], start["quat"], "open", SPEED_FREE, tolerance_m=0.005)["reached"]
    except Exception as exc:  # noqa: BLE001 - the left hand's outcome stands; said in the result
        out["right_home"] = f"{type(exc).__name__}: {exc}"[:200]


def _side(api, look, log, store_out=None):
    """The side view's across (world y against the kept cradle), or None without the view or the headphones in it. ``store_out`` (a dict)
    gets the reading's store (band_z)."""
    if look is None:
        return None
    reading = _read(api, "headset_side", None, log, cameras=["cam_right_wrist"])
    store = (reading or {}).get("store") or {}
    if store_out is not None:
        store_out.update(store)
    return float(store["across_m"]) if "across_m" in store else None


def _hang(api, out):
    log = out["log"]
    arm = _holding(api, HANG_ARM)
    out.update(arm=arm, passes=[])
    pole = _read(api, "pole", None, log)
    if pole is None:
        raise _Stop("no_stand_reading")
    cradle = np.asarray(pole["store"]["cradle"], dtype=float)
    reading = _read(api, "headset_hang", [cradle[0], cradle[1], float(cradle[2]) + HANG_FIRST_M], log)
    store = (reading or {}).get("store") or {}
    head = float(np.clip(float(store.get("across_m", 0.0)), -HANG_ACROSS_MAX_M, HANG_ACROSS_MAX_M))
    look = _look(api, cradle + [0.0, head, HANG_FIRST_M], out)
    try:
        return _hang_held(api, out, log, arm, cradle, look, store)
    finally:
        if look is not None:
            _unlook(api, look, out)


def _hang_level(api, arm, quat, store, out):
    """Round 9: the headphones held leaning by one end of the band (the head read's hold_elev_deg HANG_LEAN_MIN_DEG or more under
    HANG_LEVEL_ELEV_DEG) go HANG_LEAN_LIFT_M straight up and are turned level about the tool point: by that difference, at most
    HANG_LEAN_MAX_DEG, about the horizontal across the band (against the gripper's approach), which raises the free end. Returns the
    turned heading, or None when the hold is not such a one (nothing moved)."""
    from .rescue_skills import quat_from_rotvec, quat_mul
    elev = store.get("hold_elev_deg")
    if elev is None:
        return None
    lean = HANG_LEVEL_ELEV_DEG - float(elev)
    out["level"] = {"hold_elev_deg": float(elev), "lean_deg": round(lean, 1), "turned": False}
    if lean < HANG_LEAN_MIN_DEG:
        return None
    ax = _rot(quat)[:, 0]
    size = math.hypot(float(ax[0]), float(ax[1]))
    if size < 0.3:
        return None
    axis = np.array([-ax[0] / size, -ax[1] / size, 0.0])
    turn = min(lean, HANG_LEAN_MAX_DEG)
    up = _go(api, arm, _tcp(api, arm) + [0.0, 0.0, HANG_LEAN_LIFT_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
    level = _geom().unit(quat_mul(quat_from_rotvec(axis * math.radians(turn)), quat))
    turned = _go(api, arm, _tcp(api, arm), level, "closed", SPEED_FINE, tolerance_m=0.003)
    out["level"].update(turned=True, turn_deg=round(turn, 1), axis=[round(float(v), 3) for v in axis], up=up["reached"], up_short_m=up["residual_m"],
                        turn_left_deg=turned["residual_deg"])
    return level


def _hang_held(api, out, log, arm, cradle, look, store):
    quat = _quat(api, arm)
    seen = {}
    side = _side(api, look, log, seen)
    if side is None and "across_m" not in store:
        raise _Stop("no_headset_reading")
    if side is not None and "band_z" in seen and float(seen["band_z"]) < float(cradle[2]) - HANG_BELOW_M:
        out["below_saddle_m"] = round(float(cradle[2]) - float(seen["band_z"]), 4)
        raise _Stop("below_saddle")  # still held, nothing moved: the program decides (a regrasp from the stand)
    across = side if side is not None else float(store["across_m"])
    along = float(store.get("along_m", 0.0))
    fix_along = math.copysign(min(abs(along), HANG_ALONG_FIX_MAX_M), along) if abs(along) > HANG_ALONG_FROM_M else 0.0
    entry = {"read_at": "hand_over", "across_m": round(across, 4), "across_from": "side" if side is not None else "head",
             "along_m": round(along, 4)}
    out["passes"].append(entry)
    if abs(across) > HANG_ACROSS_MAX_M:
        raise _Stop("not_at_stand")
    rest = None
    levelled = _hang_level(api, arm, quat, store, out)  # round 9: a leaning hold up clear of the saddle and turned level first
    if levelled is not None:
        quat, fix_along = levelled, 0.0
        again = _side(api, look, log)
        if again is not None:
            across = again
        out["level"].update(across_m=round(across, 4), across_from="side" if again is not None else entry["across_from"])
    for k in range(1 + HANG_FIXES):
        blocked = rest is not None and not rest["rested"]
        if abs(across) > HANG_ACROSS_OK_M or blocked or (k == 0 and fix_along):  # over the cradle first, a little higher (out-ht1)
            step = 0.0 if blocked or abs(across) <= HANG_ACROSS_OK_M else across if k == 0 else math.copysign(min(abs(across), HANG_FIX_MAX_M), across)
            back = fix_along if k == 0 else 0.0
            now = _tcp(api, arm)
            lift = 0.0 if levelled is not None and k == 0 else HANG_LIFT_M  # already up after the turn
            up = _go(api, arm, now + [0.0, 0.0, lift], quat, "closed", SPEED_FINE, tolerance_m=0.002)
            over = _go(api, arm, now + [-back, -step, lift], quat, "closed", SPEED_FINE, tolerance_m=0.002)
            moved = {"by_m": round(-step, 4), "along_m": round(-back, 4), "up": up["reached"], "across": over["reached"], "blocked": over["blocked"],
                     "short_m": over["residual_m"]}
            if k == 0 and over["blocked"] and step:  # held up by the stand: higher where it stopped, the same goal higher, once
                _go(api, arm, _tcp(api, arm) + [0.0, 0.0, HANG_LIFT_RETRY_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
                over = _go(api, arm, now + [-back, -step, lift + HANG_LIFT_RETRY_M], quat, "closed", SPEED_FINE, tolerance_m=0.002)
                moved.update(retry_up_m=HANG_LIFT_RETRY_M, across=over["reached"], blocked=over["blocked"], retry_short_m=over["residual_m"])
            out["passes"][-1]["moved"] = moved
        began = _tcp(api, arm)
        try:
            rest = _rest(api, arm, quat, cradle, log, out, None if levelled is None else HANG_LEAN_LOWER_MAX_M)
        except _Stop:  # read off the stand on the way down: back up where it was, still held
            _go(api, arm, began, quat, "closed", SPEED_FINE, tolerance_m=0.003)
            raise
        if rest is None:  # the band followed the hand all the way down: beside the saddle; back up where it was, still held
            _go(api, arm, began, quat, "closed", SPEED_FINE, tolerance_m=0.003)
            raise _Stop("not_over_stand")
        seen = {}
        side = _side(api, look, log, seen)
        if "band_z" in seen:
            out["passes"][-1]["side_band_m"] = round(float(seen["band_z"]) - float(cradle[2]), 4)
        if not rest["rested"]:  # blocked: the head's reading is on an unknown plane and never moves the hand (out-ht4: +0.9 -> -2.9 -> -4.5 cm)
            if side is not None:  # the side's does not depend on the plane: kept, for letting go held up (below), never for a move
                out["passes"][-1]["side_m"] = round(side, 4)
                if levelled is not None and abs(side) <= HANG_ACROSS_OK_M:  # round 9: turned level and over the cradle from the side, the
                    break  # hand stopped: let go there (below) without the further passes (out-ht18: 336 of 380 rows with all three)
            continue
        across = side if side is not None else rest["across_m"]
        out["passes"][-1].update(across_m=round(across, 4), across_from="side" if side is not None else "head")
        if abs(across) <= HANG_ACROSS_OK_M:
            break
    if not rest["rested"]:
        side = out["passes"][-1].get("side_m")
        if side is None or abs(side) > HANG_ACROSS_OK_M:  # the arm stopped each time, the band never seen resting and not seen over the cradle
            _go(api, arm, began, quat, "closed", SPEED_FINE, tolerance_m=0.003)  # from the side: not let go in the air; back up, still held
            raise _Stop("not_rested")
        out["let_go_held_up"] = True  # held up each time, from the side within HANG_ACROSS_OK_M: on the saddle (out-ht5 D g1: the official
        # check already counted it hung, the hand still holding, truth +0.1 cm across, three passes stopped at the first step)
    band_m = out["passes"][-1].get("side_band_m")
    hand_m = round(float(api._state()["eef"][arm]["position"][2]) - float(cradle[2]), 4)  # the wrist (observed pose) over the post top
    out["passes"][-1]["hand_over_cradle_m"] = hand_m
    if levelled is None and band_m is not None and band_m >= HANG_PROPPED_M and hand_m >= HANG_PROPPED_HAND_M:  # propped up, not resting (H2/H10): turned
        rest = _untwist(api, arm, quat, cradle, look, log, out, rest)  # either way and lowered first
    now = api._state()["eef"][arm]
    api._eef(arm, np.asarray(now["position"], dtype=float), np.asarray(now["quaternion_wxyz"], dtype=float), "open", 5)  # let go in place
    for _ in range(HANG_SETTLE_HOLDS):
        api._hold(2)
    tcp = _tcp(api, arm)
    out["rise"] = _go(api, arm, tcp + [0.0, 0.0, HANG_RISE_M], _quat(api, arm), "open", SPEED_FINE, tolerance_m=0.005)
    band = _read(api, "headset_hang", [cradle[0], cradle[1], float(cradle[2]) + HANG_CONTACT_M], log)  # the band near the cradle first: the
    store = (band or {}).get("store") or {}  # whole-table read took something else on the table for them, 7 of 7 (out-ht3)
    if "across_m" in store and "top_px" in store:
        drop_px = store["top_px"][0] - rest["top_px"][0]
        out["after"] = {"place": "stand", "across_m": store["across_m"], "drop_px": drop_px}
        if abs(float(store["across_m"])) <= HANG_ON_M and abs(drop_px) <= (HANG_ON_PX if levelled is None else HANG_ON_LEVEL_PX):
            return "on_stand"
    after = _read(api, "headset", None, log)
    out["after"] = {**(out.get("after") or {}), "place": None if after is None else (after.get("store") or {}).get("place"),
                    "pos": None if after is None else after.get("pos")}
    if after is None:
        return "released_unread"
    return "on_stand" if out["after"]["place"] == "stand" else "not_on_stand"
