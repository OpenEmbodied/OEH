"""hang_mugs' interfaces for a program (experiments/review-ladder/hang/README.md): ``hang_mug_obs`` hangs one mug on one peg, ``restage_mug_obs``
sets one mug upright somewhere on the table for OpenWAM to try again.

Tools a program calls when it chooses to: they do not decide which mug, which peg or when, or whether the episode is won. They read ``api.locate``
(the mug and tree locate, oeh_policy.perception.hang_locate, one observation with the hands still) and the arms' own state, nothing else: no truth,
no task check. They return what they observed: ``status``, the readings, ``rows``.

What they do (all-tasks/hang_mugs.md; R08's grasps, experiments/review-ladder/hang/README.md):

- the mug read upright on the table (``place`` "table"): its body's axis, radius, height, handle heading and the handle's hole come from the outline
  the locate fitted (published mug meshes); a mug not read upright is refused (``not_upright``); before the pick the arm's wrist camera looks
  down on it and its reading of the handle's heading is used when it agrees on where the mug stands; a mug the head camera reads against the
  tree's foot that may be hanging on a peg (``maybe_hook``) is reached for only when the wrist camera sees it standing (else ``maybe_hanging``);
- a pinch on the wall opposite the handle, from straight above, the fingers across the wall (OpenWAM pinches a side wall, 2-5 cm over the table, 9 of 9
  held in standard), closed fully; held when the mug went with the hand: lifted clear and moved CHECK_SHIFT_M toward the hand's base, the head camera
  no longer reads a mug where it stood (the check on the images), and the opening reads above HELD_OPENING (an aid only: the public opening is each
  row's rate-limited command, so under a closed command it reads 0 on nothing and above 0.05 on something, but is no width; pack line 2b0ce9d8);
- ``hang_mug_obs``: the wrist turns on the way so the handle points across the peg, away from the robot (the hole's axis then lies along the peg),
  and the hand pitches PITCH_DEG forward about x as OpenWAM's does (the handle turns up over the body, the arm reaches); the hole is brought PRE_M
  outside the peg's tip on the peg's own line, slid in along it to the peg's support point, lowered SEAT_M so the handle's top bar rests on the
  peg, let go; the hand backs toward the robot, rises and goes home. Only the pegs along the tree's x axis are offered: the official check
  accepts no other (all-tasks/hang_mugs.md, trap 1). The arm on the peg's side that reaches it does it (the right arm the pegs pointing +x); when
  only the other arm reaches the mug it returns ``restage_first`` with where (``restage_to``) and how (``restage_handle_deg``) to set it down;
- ``restage_mug_obs``: set down upright at ``to`` (default: a free spot in front, on the arm's side) with the handle at ``handle_deg`` (default 90:
  away from the robot, as the task's layout starts them), let go, hand home;
- read again from the head camera with the hand away: ``after`` says where the mug is (``place``: "hook <k>", "table", "hand", "unknown").

Constants marked as this task's come from the published tree and mug assets (perception/hang_assets.json) and the task's layout; the rest are the
robot's and the table's.
"""
from __future__ import annotations

import math

import numpy as np

TABLE_Z = 0.765  # env_cfg/scene/default.yml
# --- this task's objects
WALL_IN_M = 0.004  # the pinch point this far inside the body's outer radius: the fingers straddle the wall
PINCH_DEPTH_M = 0.025  # tool centre this far below the rim (R08: OpenWAM's tool centre 2-5 cm over the table on 6.9-7.6 cm mugs)
PRE_M = 0.035  # the hole starts this far outside the peg's tip, along the peg
SEAT_M = 0.012  # lowered after sliding in: the handle's top bar onto the peg
CLEAR_OVER_PEG_M = 0.03
RESTAGE_Y = -0.15  # where the task's layout starts mugs: y in [-0.25, 0.02], heading 15-165 degrees
RESTAGE_X = {"left": (-0.38, -0.12), "right": (0.12, 0.38)}
FREE_M = 0.12
# --- the robot
# The sim moves an arm by cuRobo IK on X5A.urdf with self-collision on and sends no joint command when it fails: the arm stays (HangTrial's
# "blocked"). Of the 52 targets HangTrial v3 sent again because the arm did not get there, 51 solve only in self-collision (link3/link4 against
# link6) or not at all. The reach below is cuRobo's, recomputed on the CPU (experiments/review-ladder/hang/reach: ik_reach.py, reach_bound.py):
# how far link6 reaches from the arm's shoulder, horizontally, collision-free, per link height and direction, the tool pointing down or pitched.
SHOULDER = {"left": (-0.30, -0.43, 0.8655), "right": (0.30, -0.43, 0.8655)}  # link2's origin: base (+-0.3, -0.45, 0.765), turned +90 deg (dual_x5.yml)
REACH_Z = (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)  # link6 height
REACH_AZ_STEP = 15.0  # the columns: 0, 15 .. 180 degrees from +x for the left arm (0 toward the other arm, 90 forward, 180 outward); right mirrors
REACH_R = {
    "down": (
        (0.519, 0.524, 0.519, 0.516, 0.514, 0.511, 0.511, 0.511, 0.514, 0.516, 0.519, 0.524, 0.519),
        (0.519, 0.514, 0.509, 0.506, 0.501, 0.501, 0.499, 0.501, 0.501, 0.506, 0.509, 0.514, 0.519),
        (0.504, 0.499, 0.494, 0.488, 0.486, 0.483, 0.483, 0.483, 0.486, 0.488, 0.494, 0.499, 0.504),
        (0.481, 0.476, 0.471, 0.468, 0.466, 0.463, 0.463, 0.463, 0.466, 0.468, 0.471, 0.476, 0.443),
        (0.453, 0.448, 0.443, 0.438, 0.435, 0.435, 0.433, 0.435, 0.435, 0.438, 0.443, 0.438, 0.435),
        (0.415, 0.410, 0.407, 0.402, 0.400, 0.397, 0.397, 0.397, 0.400, 0.402, 0.407, 0.410, 0.415),
        (0.369, 0.364, 0.359, 0.354, 0.351, 0.349, 0.349, 0.349, 0.351, 0.354, 0.359, 0.364, 0.369),
        (0.303, 0.298, 0.293, 0.290, 0.288, 0.285, 0.285, 0.285, 0.288, 0.290, 0.293, 0.298, 0.303),
    ),
    "pitched": (
        (0.532, 0.567, 0.588, 0.595, 0.600, 0.603, 0.603, 0.603, 0.600, 0.595, 0.588, 0.567, 0.532),
        (0.499, 0.560, 0.580, 0.590, 0.595, 0.598, 0.598, 0.598, 0.595, 0.590, 0.580, 0.560, 0.450),
        (0.509, 0.547, 0.570, 0.580, 0.585, 0.588, 0.588, 0.588, 0.585, 0.580, 0.570, 0.547, 0.458),
        (0.488, 0.529, 0.552, 0.565, 0.570, 0.572, 0.572, 0.572, 0.570, 0.565, 0.552, 0.529, 0.372),
        (0.463, 0.504, 0.529, 0.542, 0.547, 0.552, 0.552, 0.552, 0.547, 0.542, 0.529, 0.504, 0.354),
        (0.430, 0.471, 0.499, 0.511, 0.519, 0.524, 0.524, 0.524, 0.519, 0.511, 0.499, 0.471, 0.430),
        (0.384, 0.430, 0.461, 0.476, 0.483, 0.488, 0.488, 0.488, 0.483, 0.476, 0.458, 0.428, 0.138),
        (0.326, 0.374, 0.410, 0.428, 0.438, 0.440, 0.443, 0.440, 0.438, 0.428, 0.407, 0.374, 0.273),
    ),
    "tilt20": (
        (0.521, 0.534, 0.537, 0.542, 0.542, 0.544, 0.544, 0.544, 0.542, 0.542, 0.537, 0.534, 0.532),
        (0.521, 0.524, 0.527, 0.532, 0.532, 0.534, 0.534, 0.534, 0.532, 0.532, 0.527, 0.524, 0.521),
        (0.504, 0.509, 0.511, 0.516, 0.516, 0.519, 0.519, 0.519, 0.516, 0.514, 0.511, 0.509, 0.504),
        (0.483, 0.486, 0.491, 0.494, 0.496, 0.499, 0.499, 0.499, 0.496, 0.494, 0.491, 0.486, 0.455),
        (0.455, 0.458, 0.463, 0.466, 0.468, 0.471, 0.471, 0.471, 0.468, 0.466, 0.463, 0.458, 0.455),
        (0.417, 0.422, 0.428, 0.430, 0.433, 0.435, 0.435, 0.435, 0.433, 0.430, 0.428, 0.422, 0.417),
        (0.372, 0.374, 0.379, 0.384, 0.387, 0.387, 0.389, 0.387, 0.387, 0.382, 0.379, 0.374, 0.372),
        (0.308, 0.313, 0.316, 0.321, 0.323, 0.326, 0.326, 0.326, 0.323, 0.321, 0.316, 0.313, 0.308),
    ),
    "tilt35": (
        (0.521, 0.542, 0.552, 0.560, 0.565, 0.567, 0.567, 0.567, 0.565, 0.560, 0.552, 0.542, 0.532),
        (0.521, 0.534, 0.542, 0.549, 0.554, 0.560, 0.560, 0.560, 0.554, 0.549, 0.542, 0.532, 0.521),
        (0.506, 0.519, 0.529, 0.537, 0.542, 0.544, 0.544, 0.544, 0.542, 0.537, 0.529, 0.519, 0.506),
        (0.486, 0.496, 0.509, 0.516, 0.521, 0.524, 0.527, 0.524, 0.521, 0.516, 0.506, 0.496, 0.458),
        (0.458, 0.468, 0.481, 0.488, 0.496, 0.499, 0.499, 0.499, 0.496, 0.488, 0.481, 0.468, 0.458),
        (0.422, 0.433, 0.445, 0.455, 0.461, 0.466, 0.466, 0.466, 0.461, 0.455, 0.445, 0.433, 0.420),
        (0.374, 0.387, 0.400, 0.410, 0.417, 0.422, 0.422, 0.422, 0.417, 0.410, 0.400, 0.387, 0.374),
        (0.313, 0.326, 0.339, 0.351, 0.359, 0.364, 0.367, 0.364, 0.359, 0.351, 0.339, 0.326, 0.313),
    ),
}
# (the bisection's 8 seeds left a few lone cells far under their neighbours: down z .85 at 0 and 180 degrees, tilt20/35 z .85 at 0 and z 1.0
# at 180; those cells hold the lower neighbour's reach instead; the fingers' line changes no cell by more than 1 mm)
REACH_MARGIN_M = 0.02
ACROSS_SAMPLES = 4  # a carry whose hand turns on the way (to over the peg, to over a set-down spot) is checked at this many points between:
#                    the tables are measured at fixed orientations (offline IK, random g0 l0: a turned tilted pick collided on the way)
PICK_TILTS = (0.0, 20.0, 35.0)  # the pick leans the tool this far forward (about world x) when pointing down does not reach: the tool centre
#                                comes 0.15 sin(tilt) ahead of the link and the link 0.15 (1 - cos(tilt)) lower (reach "tilt20", "tilt35")
REACH_BELOW_M = 0.08  # under the lowest row the lowest row's reach stands (reach grows lower down) this far
FINGERS_MID = {"right": -90.0, "left": 90.0}  # each arm's fingers' line, pointing down, with its wrist in the middle of its turn (the looks at
#               -90 and +90 reached; the right arm reached 45 and -72 but stalled at 105, 195 degrees from its middle: HangTrial v3)
PITCH_DEG = 65.0  # after the pick the hand pitches forward this much about the world's x axis, the tool from pointing down toward pointing +y:
#                   the hole's axis stays along x (along the x pegs), the handle turns up over the body, the link comes 13 cm down and toward the
#                   robot (R08 standard g0: OpenWAM's left arm hung two mugs on the -x pegs with its tool at 65-75 degrees from down, its right
#                   arm reached the +x peg the same way; pointing straight down the link stood 0.46-0.49 from the base and stalled, HangTrial v3)
RISE_M = 0.05
PITCH_SHIFT_STEP_M, PITCH_SHIFTS = 0.02, 8  # a mug lifted near the shoulder is carried forward (+y) up to 16 cm before the hand pitches: pitched
#                                              where it was lifted link6 would swing back into the arm (standard g0 l23, offline IK: link2-link6)
BACK_M = 0.05  # after letting go the hand backs this far toward the robot before it rises (it holds the rim under the hanging handle)
HANDOVER_Y = (-0.10, -0.14, -0.18)  # where a mug may be set down for the other arm: the task's mug area (y -0.25 .. 0.02), in front of the tree
HANDOVER_STEP_M = 0.02
HANDOVER_FROM_RACK_M = 0.12  # the set-down spot's axis at least this far from the tree's foot and FREE_M from the other mugs
HELD_OPENING = 0.01  # under a closed command: 0 on nothing or after a slip, above this on something (the rate-limited command, not a width);
#                      a pinch on a mug's wall reads 0.019-0.031 (HangTrial v2: three mugs lifted in the hand, all three under the 0.05 it was)
CHECK_SHIFT_M = 0.05
STAYED_M = 0.02  # a mug read within this of where it stood after the lift: it stayed
SPEED_FREE, SPEED_CARRY, SPEED_FINE = 0.016, 0.012, 0.006  # m a row; the chain's own limit is .016
LIFT_M = 0.06
HOVER_M = 0.05
SETTLE_M, SETTLE_RAD = 0.0005, 0.003
SETTLE_HOLDS = 3
HOLDS = 2  # holds of 5 rows, closing and opening
HOME_TRIES = 3
HOME_TOL_M = 0.02
STILL_M, STILL_RAD = 0.002, 0.01
BLOCKED_AFTER = 2
TURN_MAX_DEG = 150.0  # a turn of the held mug larger than this is not attempted: the other side of the peg is used, else refused
SKILL_ROWS = 400
LOOK_UP_M = 0.18  # the look before the pick: the tool centre this far over the rim, pointing down, the wrist camera on the mug
LOOK_SIDE_M = 0.11  # ... and this far to the camera's side of the axis (the camera sits 5 cm off the tool's line, tilted back): the mug in
#                     the image's middle (published wrist mount, perception/pose_geometry.WRIST_MOUNT; checked by projection)
LOOK_YAWS = (-90.0, 90.0, 0.0)
LOOK_AGREE_M = 0.03  # the wrist's reading stands for the head's when its axis is this near it
LOOK_SURE = 0.3
LOOK_HEADING_DEG = 40.0  # the wrist's handle heading stands only when it is told apart from its rival and lies this near one of the head's two
#                          (HangTrial v2: four wrist headings 35-120 degrees off, all with a rival as good; the head's top one was right in 3 of 4)


class _Stop(Exception):
    """The interface stops here; the text is the status."""


def _geom():
    from .rescue_skills import geom
    return geom


def _tool(yaw_deg):
    """Pointing straight down, the fingers' line ``yaw_deg`` from the world's x axis (rescue_arrange._tool)."""
    geom = _geom()
    home = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
    a = math.radians(-90.0)
    quat = geom.unit(geom.quat_mul((math.cos(a / 2), math.sin(a / 2), 0.0, 0.0), home))
    z = math.radians(yaw_deg)
    return geom.unit(geom.quat_mul((math.cos(z / 2), 0.0, 0.0, math.sin(z / 2)), quat))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _heading(v):
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def _unit2(deg):
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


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
    """Toward a tool centre target at ``speed`` m a row, each primitive from the measured pose: reached, residual, blocked (rescue_arrange._go)."""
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


def _opening(api, arm):
    return float(api._state()["eef"][arm]["gripper_opening"])


def _tcp_now(api, arm):
    return [float(v) for v in api._tcp(arm)]


def _home(api, arm, log):
    """Up where it is, then to where the episode began (``home_eef``), else where this program began."""
    state = api._state()
    start = (state.get("home_eef") or state["initial_eef"])[arm]
    tcp = _geom().tool_center({"pos": start["position"], "quat": start["quaternion_wxyz"]})
    now = api._tcp(arm)
    _go(api, arm, [now[0], now[1], max(now[2], tcp[2])], state["eef"][arm]["quaternion_wxyz"], "open", SPEED_FREE)
    out = None
    for _ in range(HOME_TRIES):
        out = _go(api, arm, tcp, start["quaternion_wxyz"], "open", SPEED_FREE, tolerance_m=HOME_TOL_M)
        if out["reached"]:
            break
    log.append({"home": arm, **out})


def _brief(reading):
    if reading is None:
        return None
    keep = ("pos", "place", "confidence", "note", "handle", "axis", "outline")
    out = {k: reading[k] for k in keep if k in reading}
    out["yaw"] = [(s or {}).get("deg") for s in reading.get("yaw") or []]
    return out


def _read(api, label, near, log, cameras=None):
    """One reading with every hand still."""
    for arm in SHOULDER:
        _settle(api, arm)
    reading = api.locate(label, cameras=cameras, near=None if near is None else [float(near[0]), float(near[1]), TABLE_Z])
    entry = {"read": label, "near": None if near is None else [round(float(v), 4) for v in near[:2]]}
    if cameras:
        entry["cameras"] = list(cameras)
    if reading is not None and "items" in reading:
        entry["items"] = [_brief(i) for i in reading["items"]]
    elif reading is not None:
        entry.update(_brief(reading))
    log.append(entry)
    return reading


def _mug_on_table(api, near, log):
    reading = _read(api, "mug", near, log)
    if reading is None or reading.get("pos") is None:
        raise _Stop("not_located")
    if near is not None and math.dist(reading["pos"][:2], near[:2]) > 0.08:
        raise _Stop("not_located")
    if reading.get("place") != "table" or not reading.get("yaw") or reading.get("axis") is None:
        raise _Stop("not_upright")
    return reading


def _look_closer(api, arm, mug, avoid, log):
    """The handle's heading again, from the arm's wrist camera held over the mug looking down: the head camera sees the mugs at 60 degrees and
    often does not tell the handle's heading (6 of 15 within 20 degrees on the development layouts' first frames); from above the handle shows
    whole. The look stands where the hand is farthest from ``avoid`` (the tree's foot) and within the arm's reach. The head's reading stays when
    the wrist's does not agree on the axis or is not sure; either way the log says which was used."""
    axis = np.asarray(mug["axis"], dtype=float)
    z = TABLE_Z + float(mug["height"]) + LOOK_UP_M
    options = []
    for yaw in LOOK_YAWS:
        side = _unit2(yaw + 90.0)  # the camera's side of the tool's line, turned with the fingers
        at = axis + LOOK_SIDE_M * side
        if _reaches(arm, [at[0], at[1], z], _tool(yaw), "down"):
            options.append((-(math.dist(at, avoid[:2]) if avoid is not None else 0.0), yaw, at))
    entry = {"look": arm}
    log.append(entry)
    if not options:
        entry["used"] = "head (no look within reach)"
        if mug.get("maybe_hook") is not None:
            raise _Stop("maybe_hanging")
        return mug
    _, yaw, at = min(options, key=lambda o: o[0])
    entry.update(at=[round(float(v), 4) for v in at], fingers_deg=yaw)
    entry["move"] = _go(api, arm, [at[0], at[1], z], _tool(yaw), "open", SPEED_FREE)
    seen = _read(api, "mug", axis, log, cameras=[f"cam_{arm}_wrist"])
    agree = seen is not None and seen.get("place") == "table" and seen.get("axis") is not None and seen.get("yaw") and \
        math.dist(seen["axis"][:2], axis[:2]) <= LOOK_AGREE_M and float(seen.get("confidence") or 0.0) >= LOOK_SURE
    entry.update(head_deg=round(float(mug["yaw"][0]["deg"]), 1), wrist_deg=None if not seen or not seen.get("yaw") else round(float(seen["yaw"][0]["deg"]), 1))
    if not agree:
        entry["used"] = "head"
        if mug.get("maybe_hook") is not None:
            _home(api, arm, log)
            raise _Stop("maybe_hanging")  # it may hang at that peg already: not reached for unless a wrist camera sees it standing
        return mug
    wrist_deg = float(seen["yaw"][0]["deg"])
    told = len(seen["yaw"]) < 2 or float(seen["yaw"][0].get("score") or 0.0) - float(seen["yaw"][1].get("score") or 0.0) >= 0.04
    head = [float(y["deg"]) for y in mug["yaw"][:2]]
    if not told or min(abs(_wrap(wrist_deg - h)) for h in head) > LOOK_HEADING_DEG:
        entry["used"] = "head (the wrist sees it standing; its heading " + ("is not told apart" if not told else "matches neither of the head's") + ")"
        return {**mug, "maybe_hook": None}
    entry["used"] = "wrist"
    return seen


def _pick_tilt(arm, xy, mug):
    """The least of PICK_TILTS at which the arm reaches the pick's poses over a mug standing at ``xy`` (any wall), else None."""
    return next((t for t in PICK_TILTS if _pick_reached(arm, xy, mug, t)), None)


def _pick_reached(arm, xy, mug, tilt=None):
    """The arm reaches the pick's poses (_pick_poses) over a mug standing at ``xy``, for each wall, at ``tilt`` (None: at any of PICK_TILTS)."""
    if tilt is None:
        return _pick_tilt(arm, xy, mug) is not None
    quat = _tilted(_tool(FINGERS_MID[arm]), tilt)
    kind = "down" if tilt == 0.0 else f"tilt{tilt:.0f}"
    for heading in range(0, 360, 45):
        pinch = np.asarray(xy, dtype=float) - _unit2(heading) * (float(mug["r_body"]) - WALL_IN_M)
        if not all(_reaches(arm, p, quat, kind) for p in _pick_poses(pinch, mug, quat)):
            return False
    return True


def _pick_poses(pinch, mug, quat):
    """The tool centre's places for a pinch at ``pinch`` [x, y] held at ``quat``: over it back along the tool, down at it, lifted."""
    rim = TABLE_Z + float(mug["height"])
    down = np.array([float(pinch[0]), float(pinch[1]), rim - PINCH_DEPTH_M])
    along = _geom().rot(quat) @ np.array([1.0, 0.0, 0.0])  # the tool's pointing direction (the tool centre lies 0.15 along it from the link)
    return [down - along * (HOVER_M + PINCH_DEPTH_M), down, down + np.array([0.0, 0.0, LIFT_M])]


def _tilted(quat, deg):
    return quat if deg == 0.0 else _pitched(quat, deg)


def _turned(quat, deg):
    """``quat`` turned ``deg`` about the world's z axis (the held mug turns about the vertical with it)."""
    a = math.radians(deg)
    return _geom().unit(_geom().quat_mul((math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)), quat))


def _link_reached(arm, link, kind):
    """``link`` (link6's position) within REACH_R[kind] of the arm's shoulder, less REACH_MARGIN_M."""
    s = SHOULDER[arm]
    dx, dy, z = float(link[0]) - s[0], float(link[1]) - s[1], float(link[2])
    if arm == "right":
        dx = -dx
    az = math.degrees(math.atan2(dy, dx))
    if not 0.0 <= az <= 180.0 or not REACH_Z[0] - REACH_BELOW_M <= z <= REACH_Z[-1]:
        return False
    rows = REACH_R[kind]
    zi = min(max((z - REACH_Z[0]) / (REACH_Z[1] - REACH_Z[0]), 0.0), len(REACH_Z) - 1.0)
    ai = az / REACH_AZ_STEP
    z0, a0 = min(int(zi), len(REACH_Z) - 2), min(int(ai), len(rows[0]) - 2)
    fz, fa = zi - z0, ai - a0
    r = ((1 - fz) * ((1 - fa) * rows[z0][a0] + fa * rows[z0][a0 + 1]) + fz * ((1 - fa) * rows[z0 + 1][a0] + fa * rows[z0 + 1][a0 + 1]))
    return math.hypot(dx, dy) <= r - REACH_MARGIN_M


def _pick(api, arm, mug, fingers_yaw, log, tilt=0.0):
    """The pinch opposite the handle, from above (the tool leaned ``tilt`` forward), fingers across the wall at ``fingers_yaw``; lifted, moved
    toward the robot, checked."""
    axis = np.asarray(mug["axis"], dtype=float)
    handle = _unit2(float(mug["yaw"][0]["deg"]))
    pinch = axis - handle * (float(mug["r_body"]) - WALL_IN_M)
    quat = _tilted(_tool(fingers_yaw), tilt)
    over, down, up = _pick_poses(pinch, mug, quat)
    hover = float(over[2])
    entry = {"pick": [round(float(v), 4) for v in pinch], "arm": arm, "fingers_deg": round(fingers_yaw, 1), "tilt_deg": tilt}
    log.append(entry)
    entry["approach"] = _go(api, arm, over, quat, "open", SPEED_FREE)
    entry["down"] = _go(api, arm, down, quat, "open", SPEED_FINE, tolerance_m=0.002)
    if entry["down"]["blocked"]:
        _go(api, arm, over, quat, "open", SPEED_FREE)
        raise _Stop("blocked_on_the_way_down")
    for _ in range(HOLDS):
        api._hold(5, gripper="closed", arm=arm)
    closed = _opening(api, arm)
    lifted = float(up[2])
    _go(api, arm, [pinch[0], pinch[1], lifted], quat, "closed", SPEED_FINE)
    toward = np.array([0.0, -1.0])  # toward the robot: off the other mugs and the tree, into the head camera's near field
    aside = pinch + CHECK_SHIFT_M * toward
    _go(api, arm, [aside[0], aside[1], lifted], quat, "closed", SPEED_FINE)
    opening = _opening(api, arm)
    behind = _read(api, "mug", axis, log)
    stayed = behind is not None and behind.get("place") == "table" and behind.get("pos") is not None and \
        math.dist(behind["pos"][:2], mug["pos"][:2]) <= STAYED_M
    in_hand = behind is not None and behind.get("place") == "hand"
    # held is judged by co-motion first: lifted and moved aside, the head camera reads the mug at the gripper (it went with the hand), or
    # where it stood (it did not); only when it is read in neither place does the opening decide, as an aid (0 closed on nothing)
    held = in_hand or (not stayed and opening > HELD_OPENING)
    entry.update(opening_closed=round(closed, 4), opening_aside=round(opening, 4), stayed=stayed, seen_in_hand=in_hand,
                 held_by="co-motion" if in_hand or stayed else "opening")
    if not held:
        here = _tcp_now(api, arm)
        _go(api, arm, [here[0], here[1], max(here[2], hover)], quat, "closed", SPEED_FREE)
        for _ in range(HOLDS):
            api._hold(5, gripper="open", arm=arm)
        _home(api, arm, log)
        raise _Stop("grip_miss" if stayed else "slipped_after_lift")
    return {"pinch_offset": pinch - axis, "opening": opening, "lifted_z": lifted, "quat": quat, "tilt": tilt}


def _fingers_for(handle_deg, turn_deg, arm):
    """The fingers' line across the wall (along the handle's heading, either way round), chosen so the wrist stays nearest its middle
    (FINGERS_MID) before and after turning the mug by ``turn_deg``."""
    mid = FINGERS_MID[arm]
    options = [_wrap(handle_deg), _wrap(handle_deg + 180.0)]
    return min(options, key=lambda f: max(abs(_wrap(f - mid)), abs(_wrap(f + turn_deg - mid))))


def _pitched(quat, deg=PITCH_DEG, about=(1.0, 0.0, 0.0)):
    """``quat`` turned ``deg`` about the horizontal axis ``about`` (default the world's x: the tool from pointing down toward pointing +y)."""
    a, u = math.radians(deg), np.asarray(about, dtype=float) / float(np.linalg.norm(about))
    return _geom().unit(_geom().quat_mul((math.cos(a / 2), *(math.sin(a / 2) * u)), quat))


def _rot(about, deg):
    """The rotation ``deg`` about the unit axis ``about`` (Rodrigues)."""
    u = np.asarray(about, dtype=float) / float(np.linalg.norm(about))
    a = math.radians(deg)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def _peg_axis(d):
    """The horizontal axis the held mug pitches about for a peg pointing ``d`` [x, y]: along the peg, toward +x (pitching about it turns
    the tool from down toward the far side, the handle up over the body, and keeps the hole's axis along the peg whatever the tree's turn)."""
    d = np.asarray(d[:2], dtype=float) / float(np.linalg.norm(d[:2]))
    return (float(d[0]), float(d[1]), 0.0) if d[0] >= 0 else (float(-d[0]), float(-d[1]), 0.0)


def _hand_from_hole(mug, want_deg, tilt=0.0, about=(1.0, 0.0, 0.0)):
    """Where the hand's tool centre stands from the handle's hole, the mug held at its wall opposite the handle with the handle pointing
    ``want_deg``, after the mug pitched PITCH_DEG - tilt about ``about`` (a pick leaned ``tilt``): upright the hand is (r_body - WALL_IN_M + hole_radial)
    behind the hole and (height/2 - PINCH_DEPTH_M - hole_z) above it."""
    back = -_unit2(want_deg) * (float(mug["r_body"]) - WALL_IN_M + float(mug["hole_radial"]))
    return _rot(about, PITCH_DEG - tilt) @ np.array([back[0], back[1], float(mug["height"]) / 2 - PINCH_DEPTH_M - float(mug["hole_z"])])


def _reaches(arm, tcp, quat, kind):
    """The sim's IK moves the arm's tool centre to ``tcp`` under ``quat`` (``kind``: "down" or "pitched"), collision-free: _link_reached."""
    return _link_reached(arm, _geom().link_for_tcp(tcp, quat), kind)


def _hang_hand(arm, peg, mug, tilt=0.0):
    """The hand for hanging ``mug`` (as read, standing) on ``peg``: the handle's wanted heading (across the peg, away from the robot), the turn,
    the fingers' line, the pick's orientation (leaned ``tilt`` about the world's x) and the hang's (that turned about z, then pitched
    PITCH_DEG - tilt about the peg's line). A turn over TURN_MAX_DEG is taken as after the set-down turn_too_far asks for (the handle 90 deg on).
    The pick's lean turns with the mug: the hang's tool is pitched PITCH_DEG forward only when the turn is small."""
    d = np.asarray(peg["dir"][:2], dtype=float)
    across = np.array([-d[1], d[0]])
    if across[1] < 0:
        across = -across  # away from the robot: pitched forward the handle turns up over the body (pointing toward the robot it would turn under)
    want = _heading(across)
    handle = float(mug["yaw"][0]["deg"])
    turn = _wrap(want - handle)
    if abs(turn) > TURN_MAX_DEG:
        handle = _wrap(handle + math.copysign(90.0, turn))
        turn = _wrap(want - handle)
    fingers = _fingers_for(handle, turn, arm)
    held = _tilted(_tool(fingers), tilt)
    pitch, about = PITCH_DEG - tilt, _peg_axis(d)
    return {"want": want, "handle": handle, "turn": turn, "fingers": fingers, "held": held, "pitch": pitch, "about": about,
            "quat": _pitched(_turned(held, turn), pitch, about)}


def _pitch_point(arm, lifted, hh, tilt, mug=None, others=()):
    """Where the lifted hand pitches (``hh``: _hang_hand): where it was lifted when the arm reaches it pitched there, else the nearest point
    PITCH_SHIFT_STEP_M steps forward (+y) that it reaches both holding the pick's lean and pitched, the way there clear of ``others`` (mug
    axes). None when there is none."""
    kind = "down" if tilt == 0.0 else f"tilt{tilt:.0f}"
    pitched = _pitched(hh["held"], hh["pitch"], hh["about"])
    lifted = np.asarray(lifted, dtype=float)
    clear = 2 * float(mug["r_body"]) + 0.01 if mug is not None else 0.0
    for k in range(PITCH_SHIFTS + 1):
        p = lifted + np.array([0.0, k * PITCH_SHIFT_STEP_M, 0.0])
        if k and any(abs(float(o[0]) - p[0]) < clear and lifted[1] - clear < float(o[1]) < p[1] + clear for o in others):
            return None
        if (k == 0 or _reaches(arm, p, hh["held"], kind)) and _reaches(arm, p, pitched, "pitched"):
            return p
    return None


def _peg_reached(arm, peg, mug, tilt=0.0, picked_here=True):
    """The arm, holding ``mug`` as _hang_hand has it, reaches: (``picked_here``) the point it pitches at over the pick where the mug stands and
    that point raised to carry height (pitched), and along this peg over the tip's outside, outside it, at the support point, seated, and backed off and up after letting go."""
    hh = _hang_hand(arm, peg, mug, tilt)
    axis3 = np.asarray(peg["axis"], dtype=float)
    if axis3[:2] @ np.asarray(peg["dir"][:2], dtype=float) < 0:
        axis3 = -axis3
    offset = _hand_from_hole(mug, hh["want"], tilt, hh["about"])
    pre = np.asarray(peg["tip"], dtype=float) + axis3 * PRE_M
    support = np.asarray(peg["point"], dtype=float)
    seat = support - np.array([0.0, 0.0, SEAT_M])
    back = seat + np.array([0.0, -BACK_M, 0.0])
    points = [pre + np.array([0.0, 0.0, CLEAR_OVER_PEG_M]), pre, support, seat, back, back + np.array([0.0, 0.0, RISE_M])]
    if not all(_reaches(arm, p + offset, hh["quat"], "pitched") for p in points):
        return False
    if not picked_here:
        return True
    pinch = np.asarray(mug["axis"][:2], dtype=float) - _unit2(hh["handle"]) * (float(mug["r_body"]) - WALL_IN_M)
    at = _pitch_point(arm, _pick_poses(pinch, mug, hh["held"])[2], hh, tilt)
    if at is None:
        return False
    first = points[0] + offset
    raised = np.array([at[0], at[1], max(float(at[2]), float(first[2]))])
    q0, q1 = np.asarray(_pitched(hh["held"], hh["pitch"], hh["about"]), dtype=float), np.asarray(hh["quat"], dtype=float)
    if q0 @ q1 < 0:
        q1 = -q1
    over = np.array([first[0], first[1], raised[2]])
    for k in range(ACROSS_SAMPLES + 2):  # the carry: raised, along the way (the hand turning: nlerp), over the peg
        f = k / (ACROSS_SAMPLES + 1)
        if not _reaches(arm, raised + f * (over - raised), _geom().unit((1 - f) * q0 + f * q1), "pitched"):
            return False
    return True


def _handover(arm, other, mug, peg, rack, others):
    """Where ``other`` (which picks the mug) sets it down for ``arm`` to hang it on ``peg``: ``other`` reaches the whole set-down there
    (_set_down_reached, the handle as _hang_hand wants it) and ``arm`` the whole hang from there (_peg_reached); in front of the tree, FREE_M from
    the other mugs; the one nearest the mug. (spot, handle heading) or None when there is none."""
    want = _hang_hand(arm, peg, mug)["want"]
    tilt = _pick_tilt(other, mug["axis"][:2], mug)
    spots = []
    for y in HANDOVER_Y:
        for x in np.arange(-0.30, 0.30 + 1e-9, HANDOVER_STEP_M):
            xy = (float(x), float(y))
            if math.dist(xy, rack[:2]) < HANDOVER_FROM_RACK_M or any(math.dist(xy, o) < FREE_M for o in others):
                continue
            there = dict(mug, axis=list(xy), yaw=[{"deg": want, "score": 1.0}])
            t = _pick_tilt(arm, xy, there)
            if t is not None and _set_down_reached(other, mug, xy, want, tilt) and _peg_reached(arm, peg, there, t):
                spots.append(xy)
    spot = min(spots, key=lambda xy: math.dist(xy, mug["axis"][:2]), default=None)
    return None if spot is None else (spot, want)


def _set_down(arm, mug, to, handle_deg, tilt):
    """The set-down's turn and poses for ``arm`` picking ``mug`` (as read, leaned ``tilt``) and setting it upright at ``to``, the handle at
    ``handle_deg`` (a turn over TURN_MAX_DEG is cut to 90 deg toward it): the pick's and the turned orientation, lifted, over the spot, down."""
    handle = float(mug["yaw"][0]["deg"])
    turn = _wrap(float(handle_deg) - handle)
    if abs(turn) > TURN_MAX_DEG:
        turn = math.copysign(90.0, turn)
    fingers = _fingers_for(handle, turn, arm)
    held = _tilted(_tool(fingers), tilt)
    pinch = np.asarray(mug["axis"][:2], dtype=float) - _unit2(handle) * (float(mug["r_body"]) - WALL_IN_M)
    lifted = np.asarray(_pick_poses(pinch, mug, held)[2], dtype=float)
    rot = np.array([[math.cos(math.radians(turn)), -math.sin(math.radians(turn))], [math.sin(math.radians(turn)), math.cos(math.radians(turn))]])
    hand_xy = np.asarray(to[:2], dtype=float) + rot @ (pinch - np.asarray(mug["axis"][:2], dtype=float))
    down = np.array([hand_xy[0], hand_xy[1], TABLE_Z + float(mug["height"]) - PINCH_DEPTH_M + 0.003])
    return {"turn": turn, "fingers": fingers, "held": held, "quat": _turned(held, turn), "lifted": lifted,
            "over": np.array([hand_xy[0], hand_xy[1], lifted[2]]), "down": down}


def _set_down_reached(arm, mug, to, handle_deg, tilt):
    """The arm reaches the set-down's carry (the hand turning on the way: nlerp, ACROSS_SAMPLES between), the spot and the rise after."""
    sd = _set_down(arm, mug, to, handle_deg, tilt)
    kind = "down" if tilt == 0.0 else f"tilt{tilt:.0f}"
    q0, q1 = np.asarray(sd["held"], dtype=float), np.asarray(sd["quat"], dtype=float)
    if q0 @ q1 < 0:
        q1 = -q1
    for k in range(ACROSS_SAMPLES + 2):
        f = k / (ACROSS_SAMPLES + 1)
        if not _reaches(arm, sd["lifted"] + f * (sd["over"] - sd["lifted"]), _geom().unit((1 - f) * q0 + f * q1), kind):
            return False
    rise = sd["down"] + np.array([0.0, 0.0, PINCH_DEPTH_M + HOVER_M])
    return _reaches(arm, sd["down"], sd["quat"], kind) and _reaches(arm, rise, sd["quat"], kind)


def _pegs(api, arm, log):
    rack = _read(api, "rack", None, log)
    if rack is None or not rack.get("hooks"):
        raise _Stop("no_rack_reading")
    sign = 1.0 if arm == "right" else -1.0
    pegs = [h for h in rack["hooks"] if h.get("scoring") and h["dir"][0] * sign > 0.5]
    return rack, pegs


def hang_mug_obs(api, near, peg=None, budget=SKILL_ROWS):
    """Hang the mug standing near ``near`` [x, y] on peg ``peg`` (a k from api.locate('rack')['hooks']; default: the lowest free scoring peg on the
    side of the arm that reaches the mug)."""
    return _run(api, "hang_mug_obs", budget, lambda out: _hang(api, near, peg, out))


def restage_mug_obs(api, near, to=None, handle_deg=90.0, budget=SKILL_ROWS):
    """Pick the mug standing near ``near`` and set it upright at ``to`` [x, y] (default: a free spot in front on the arm's side), handle at ``handle_deg``."""
    return _run(api, "restage_mug_obs", budget, lambda out: _restage(api, near, to, handle_deg, out))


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


def _hang(api, near, peg, out):
    log = out["log"]
    near = None if near is None else [float(v) for v in near[:2]]
    mug = _mug_on_table(api, near, log)
    out["before"] = _brief(mug)
    axis_xy = [float(v) for v in mug["axis"][:2]]
    # the peg's side decides the arm (pegs pointing +x are the right arm's), and the arm must reach the peg (pitched); one that also reaches the
    # mug (pointing down) comes first, then a free peg, then the lower
    choices, offered = [], False
    for arm in ("right", "left"):
        rack, pegs = _pegs(api, arm, log)
        for p in pegs:
            if peg is not None and p["k"] != int(peg):
                continue
            offered = True
            tilt = _pick_tilt(arm, axis_xy, mug)
            if _peg_reached(arm, p, mug, tilt or 0.0, picked_here=tilt is not None):
                choices.append((tilt is None, bool(p.get("occupied")), p["level"], arm, rack, p))
    if not choices:
        raise _Stop("peg_not_offered" if peg is not None and not offered else "out_of_reach")
    far, _, _, arm, rack, chosen = min(choices, key=lambda c: c[:3])
    out.update(arm=arm, peg=chosen["k"], peg_tip=chosen["tip"], rack=_brief(rack))
    if far:
        # the arm that reaches this peg does not reach the mug: the other arm sets it down where both reach, the handle as the hang wants it
        other = "left" if arm == "right" else "right"
        if not _pick_reached(other, axis_xy, mug):
            raise _Stop("out_of_reach")
        everything = _read(api, "mugs", None, log)
        others = [i["pos"][:2] for i in (everything or {}).get("items", []) if i.get("pos") is not None and math.dist(i["pos"][:2], axis_xy) > 0.03]
        found = _handover(arm, other, mug, chosen, np.asarray(rack["pos"], dtype=float), others)
        if found is None:
            raise _Stop("no_handover_spot")
        spot, want = found
        out.update(restage_to=[round(v, 3) for v in spot], restage_arm=other, restage_handle_deg=round(want, 1))
        raise _Stop("restage_first")
    mug = _look_closer(api, arm, mug, np.asarray(rack["pos"], dtype=float), log)
    if chosen.get("occupied"):
        out["peg_occupied_before"] = True
    handle_now = float(mug["yaw"][0]["deg"])
    tilt = _pick_tilt(arm, [float(v) for v in mug["axis"][:2]], mug) or 0.0
    hh = _hang_hand(arm, chosen, mug, tilt)
    if hh["handle"] != handle_now:
        out.update(restage_handle_deg=round(hh["handle"], 1))
        raise _Stop("turn_too_far")  # restage_mug_obs(near, handle_deg=restage_handle_deg) first: the turn left is then about 90 degrees
    want, turn, fingers = hh["want"], hh["turn"], hh["fingers"]
    out.update(handle_deg=round(handle_now, 1), handle_wanted_deg=round(want, 1), turn_deg=round(turn, 1), pick_tilt_deg=tilt)
    held = _pick(api, arm, mug, fingers, log, tilt)
    out["opening_held"] = round(held["opening"], 4)
    # where the hand must be for the hole to lie at a point p on the peg's line: upright, hole = axis + hole_radial along the handle (at the
    # hole's height) and hand = axis + the pinch offset (turned with the mug); pitched, that offset turns with the hand
    rot = np.array([[math.cos(math.radians(turn)), -math.sin(math.radians(turn))], [math.sin(math.radians(turn)), math.cos(math.radians(turn))]])
    pinch_rel = rot @ held["pinch_offset"]
    hole_rel = _unit2(want) * float(mug["hole_radial"])
    # heights: the hand's tool centre is (rim - PINCH_DEPTH_M) when the mug stands; the hole is at bottom + height/2 + hole_z
    hand_over_hole = (float(mug["height"]) - PINCH_DEPTH_M) - (float(mug["height"]) / 2 + float(mug["hole_z"]))
    # the mug turns ``turn`` about z (the hole then lies along the peg) and pitches PITCH_DEG - tilt about the peg's line (it stays along it):
    # the hand turns with it from the pick
    pitch, about, d = hh["pitch"], hh["about"], np.asarray(chosen["dir"][:2], dtype=float)
    offset = _rot(about, pitch) @ np.array([*(pinch_rel - hole_rel), hand_over_hole])
    tip = np.asarray(chosen["tip"], dtype=float)
    support = np.asarray(chosen["point"], dtype=float)
    axis3 = np.asarray(chosen["axis"], dtype=float)
    if axis3[:2] @ d < 0:
        axis3 = -axis3
    pre = tip + axis3 * PRE_M
    hand = lambda p: [float(v) for v in np.asarray(p, dtype=float) + offset]
    quat = _pitched(_turned(held["quat"], turn), pitch, about)
    start = api._tcp(arm)
    step = {}
    log.append(step)
    # pitched where it was lifted (pointing down and raised the link would stand 9 cm higher, where the sim's IK finds only self-collision);
    # lifted near the shoulder, carried forward first (_pitch_point), the way clear of the other mugs, else pitched where it is
    at = _pitch_point(arm, start, hh, tilt)
    if at is not None and at[1] > start[1] + 1e-6:
        everything = _read(api, "mugs", None, log)
        others = [i["pos"][:2] for i in (everything or {}).get("items", []) if i.get("pos") is not None and i.get("place") == "table"
                  and math.dist(i["pos"][:2], axis_xy) > 0.03 and math.dist(i["pos"][:2], start[:2]) > 0.06]  # not the one in the hand
        at = _pitch_point(arm, start, hh, tilt, mug, others)
        if at is None:
            step["forward_blocked"] = True
        else:
            step["forward"] = _go(api, arm, at, held["quat"], "closed", SPEED_CARRY)
            start = [float(v) for v in at]
    carry_z = max(start[2], hand(pre)[2] + CLEAR_OVER_PEG_M)
    step["carry_z"] = round(carry_z, 3)
    step["pitch"] = _go(api, arm, start, _pitched(held["quat"], pitch, about), "closed", SPEED_FINE)
    step["up"] = _go(api, arm, [start[0], start[1], carry_z], _pitched(held["quat"], pitch, about), "closed", SPEED_CARRY)
    above = hand(pre)
    step["across"] = _go(api, arm, [above[0], above[1], carry_z], quat, "closed", SPEED_CARRY)
    step["to_pre"] = _go(api, arm, above, quat, "closed", SPEED_FINE, tolerance_m=0.002)
    _settle(api, arm)
    step["opening_pre"] = round(_opening(api, arm), 4)
    if step["opening_pre"] <= HELD_OPENING:  # the fingers closed on nothing (0): the pick's co-motion check passed, so it slipped on the way
        for _ in range(HOLDS):
            api._hold(5, gripper="open", arm=arm)
        _home(api, arm, log)
        out["after"] = _brief(_read(api, "mug", None, log))
        return "slipped_in_carry"
    step["slide"] = _go(api, arm, hand(support), quat, "closed", SPEED_FINE, tolerance_m=0.002)
    seat = hand(support - np.array([0.0, 0.0, SEAT_M]))
    step["seat"] = _go(api, arm, seat, quat, "closed", SPEED_FINE, tolerance_m=0.002)
    _settle(api, arm)
    for _ in range(HOLDS):
        api._hold(5, gripper="open", arm=arm)
    step["opening_released"] = round(_opening(api, arm), 4)
    here = _tcp_now(api, arm)
    step["back"] = _go(api, arm, [here[0], here[1] - BACK_M, here[2]], quat, "open", SPEED_FINE)
    step["rise"] = _go(api, arm, [here[0], here[1] - BACK_M, here[2] + RISE_M], quat, "open", SPEED_FINE)
    # back the way it came (up, across turning back, where it pitched), then home: straight home from a peg across the body the turning
    # hand passed through self-collision (offline IK, random g1 l0)
    now = _tcp_now(api, arm)
    step["leave_up"] = _go(api, arm, [now[0], now[1], max(now[2], carry_z)], quat, "open", SPEED_FREE)
    step["leave_across"] = _go(api, arm, [start[0], start[1], carry_z], _pitched(held["quat"], pitch, about), "open", SPEED_FREE)
    _home(api, arm, log)
    after = _read(api, "mug", tip, log)
    out["after"] = _brief(after)
    if after is not None and after.get("place") == f"hook {chosen['k']}" and math.dist(after["pos"][:2], tip[:2]) < 0.05:
        return "hung"
    everything = _read(api, "mugs", None, log)
    hung = [i for i in (everything or {}).get("items", []) if i.get("place") == f"hook {chosen['k']}"]
    if hung:
        return "hung"
    return "not_on_peg"


def _restage(api, near, to, handle_deg, out):
    log = out["log"]
    near = None if near is None else [float(v) for v in near[:2]]
    mug = _mug_on_table(api, near, log)
    out["before"] = _brief(mug)
    axis_xy = [float(v) for v in mug["axis"][:2]]
    tilts = {a: _pick_tilt(a, axis_xy, mug) for a in ("right", "left")}  # the set-down holds the pick's tilt
    arms = [a for a in ("right", "left") if tilts[a] is not None
            and (to is None or (_pick_reached(a, to[:2], mug, tilts[a]) and _set_down_reached(a, mug, to[:2], handle_deg, tilts[a])))]
    arm = min(arms, key=lambda a: math.dist(axis_xy, SHOULDER[a][:2]), default=None)  # the nearer shoulder of those that reach both
    if arm is None:
        raise _Stop("out_of_reach")
    if to is None:
        everything = _read(api, "mugs", None, log)
        others = [i["pos"][:2] for i in (everything or {}).get("items", []) if i.get("pos") is not None and math.dist(i["pos"][:2], mug["pos"][:2]) > 0.03]
        lo, hi = RESTAGE_X[arm]
        spots = [(x, RESTAGE_Y) for x in np.linspace(lo, hi, 6)] + [(x, RESTAGE_Y - 0.06) for x in np.linspace(lo, hi, 6)]
        spots = [s for s in spots if all(math.dist(s, o) >= FREE_M for o in others) and _pick_reached(arm, s, mug, tilts[arm])
                 and _set_down_reached(arm, mug, s, handle_deg, tilts[arm])]
        if not spots:
            raise _Stop("no_free_spot")
        to = min(spots, key=lambda s: math.dist(s, mug["pos"][:2]))
    to = [float(v) for v in to[:2]]
    if not _pick_reached(arm, to, mug, tilts[arm]):
        raise _Stop("out_of_reach")
    mug = _look_closer(api, arm, mug, None, log)
    handle_now = float(mug["yaw"][0]["deg"])
    turn = _wrap(float(handle_deg) - handle_now)
    if abs(turn) > TURN_MAX_DEG:  # turned 90 deg toward it: the hang turns the rest (under 90 deg)
        out["handle_short_of_deg"] = round(float(handle_deg), 1)
        turn = math.copysign(90.0, turn)
    fingers = _fingers_for(handle_now, turn, arm)
    out.update(arm=arm, to=[round(v, 4) for v in to], turn_deg=round(turn, 1))
    tilt = tilts[arm]
    out["pick_tilt_deg"] = tilt
    held = _pick(api, arm, mug, fingers, log, tilt)
    out["opening_held"] = round(held["opening"], 4)
    rot = np.array([[math.cos(math.radians(turn)), -math.sin(math.radians(turn))], [math.sin(math.radians(turn)), math.cos(math.radians(turn))]])
    hand_xy = np.asarray(to) + rot @ held["pinch_offset"]  # the wrist turns about the tool centre: the axis keeps its offset, turned
    down_z = TABLE_Z + float(mug["height"]) - PINCH_DEPTH_M + 0.003
    quat = _turned(held["quat"], turn)  # turned about the vertical only: the mug is set down upright
    start = api._tcp(arm)
    step = {}
    log.append(step)
    step["up"] = _go(api, arm, [start[0], start[1], held["lifted_z"]], held["quat"], "closed", SPEED_CARRY)
    step["across"] = _go(api, arm, [hand_xy[0], hand_xy[1], held["lifted_z"]], quat, "closed", SPEED_CARRY)
    step["down"] = _go(api, arm, [hand_xy[0], hand_xy[1], down_z], quat, "closed", SPEED_FINE, tolerance_m=0.003)
    _settle(api, arm)
    for _ in range(HOLDS):
        api._hold(5, gripper="open", arm=arm)
    here = _tcp_now(api, arm)
    step["rise"] = _go(api, arm, [here[0], here[1], here[2] + PINCH_DEPTH_M + HOVER_M], quat, "open", SPEED_FINE)
    _home(api, arm, log)
    after = _read(api, "mug", to, log)
    out["after"] = _brief(after)
    if after is None or after.get("pos") is None:
        return "not_seen_after"
    off = math.dist(after.get("axis") or after["pos"][:2], to)
    out["off_m"] = round(off, 4)
    if after.get("place") != "table":
        return "not_upright_after"
    return "restaged" if off <= 0.04 else "restaged_off"
