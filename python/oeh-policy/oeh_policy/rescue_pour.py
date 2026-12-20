"""Interfaces for pouring from a held bottle (experiments/review-ladder/pour/README.md): ``bottle_acquire`` and ``pour_into``, and their observed versions
``bottle_acquire_obs`` and ``pour_into_obs``.

Tools a program calls when it chooses to: neither decides when it runs, what comes next, or whether the pour counted. Each returns what it observed: ``status``, the readings, ``rows``.
They read ``api.locate`` (one observation between actions) and the arm's own state: no truth and no task check. Where the liquid went is not observable to a
program (it sees no images); the next packet's images are.

``pour_into`` moves the bottle's mouth through a table of (tilt, offset behind the cup's mouth centre along the pour heading, height above the rim, rows held there). The default
table is the one episode that poured into a mug in the record (R08 standard g1, development estimate from its arm poses, about +-1 cm), smoothed: the mouth stays 3 to 5 cm behind the
centre and 4 to 6 cm above the rim while the stream runs, which also keeps the neck off the rim; the two lost standard episodes had the mouth 6 cm behind (stream short of the near
rim) and at rim height (the neck knocked a goblet over). Where the mouth is comes from the arm's pose and one reading of the bottle; where the cup's mouth is, from one reading of
the cup and its kind (mug or goblet: the program's caller tells them apart from the images).

The observed versions read nothing a program could not see while it runs (the rule since 2026-11-02: execution is perception only, in development too). ``locate``
fits a standing object on the table, so it says nothing about a held bottle's height: the mouth in the hand comes from the reading of the bottle while it still stood
(the mouth is then BOTTLE_LENGTH_M above the table) and the arm's pose at that moment; that the bottle came with the hand is checked by moving it sideways and reading where
it went; the residual each stage corrects is the arm's own measured pose against its target. ``pour_into`` (the first version) also read the held bottle through locate,
which only the development stand-in answered.

Numbers that belong to this bottle and these cups (one mesh for all four bottles; five mugs and one goblet) are the constants below, marked; the rest are the robot's and the table's.
"""
from __future__ import annotations

import math

import numpy as np

TABLE_Z = 0.765  # env_cfg/scene/default.yml
# --- this task's objects (asset metadata and layout files; pour_liquid_into_cup.md section 1)
MOUTH_ALONG_M = 0.158  # the bottle's origin to its mouth along its axis: origin z 0.825 standing, mouth z 0.983
BOTTLE_LENGTH_M = 0.218  # also the mouth's height above the table while the bottle stands
BODY_RADIUS_M = 0.041
CUPS = {  # rim height above the table, the mouth centre from the cup's origin along the cup's own x (the handle is on its +x), the inner radius, and how much
    # nearer the centre than POUR's "behind" the mouth goes: a mug's lower rim had the first drops fall outside at 4.4 cm behind (std g1, three perception runs
    # failed with 7-20% outside); 1.5 cm nearer passed twice (experiments/review-ladder/pour/README.md, the mug spill). That spill came with the sideways swing the
    # heading from the grip removes (HEADING_FROM_GRIP); without it, 1.5 cm nearer sent the full stream at 127 deg over a mug's far rim (round 3 E-class debug, std g0:
    # 600 particles outside), and 0.5 cm nearer and 1 cm lower ("lower_m") kept them in (std g0 33 outside); a goblet with 1.5 cm farther back fell short (std g2)
    "mug": {"rim_m": 0.077, "mouth_dx_m": -0.012, "radius_m": 0.034, "nearer_m": 0.005, "lower_m": 0.010},
    "goblet": {"rim_m": 0.100, "mouth_dx_m": 0.0, "radius_m": 0.0356, "nearer_m": 0.0, "lower_m": 0.0},
}
# --- OpenWAM's body grasp of this bottle (12 grasps, R08 and OpenWAM alone, left arm): world up in the arm-link frame at closing, spread about 0.03 per axis
AXIS_IN_LINK = (-0.21, 0.04, 0.98)
HOLDING_MIN = 0.05  # the arm's gripper reading under a closed command: above this something is between the fingers, about 0 is empty. It is the
# rate-limited target (the command held within 0.2 of the measured opening, a row behind; pack line 2b0ce9d8), a threshold aid and not a width:
# whether the bottle came along is the reading's movement with the hand
# --- the pour (tilt deg, behind m, above rim m, rows held): R08 standard g1 smoothed (see above). The episode's check fires on the step the bottle comes back under 30 degrees.
POUR = ((50.0, 0.070, 0.130, 0), (66.0, 0.056, 0.100, 0), (82.0, 0.046, 0.058, 0), (98.0, 0.044, 0.050, 10), (113.0, 0.036, 0.045, 15),
        (129.0, 0.030, 0.048, 20), (144.0, 0.022, 0.050, 40))
# ends at 144 deg: in the perception runs the bottle held 2.5-4% at 144 (the limit is 15%), and the 160 deg stage twice let it slide out mouth first (std g2)
BACK = ((120.0, 0.030, 0.070, 0), (70.0, 0.060, 0.120, 0), (40.0, 0.080, 0.140, 20), (10.0, 0.110, 0.165, 5))
START = (0.0, 0.120, 0.170)  # upright beside the cup before tilting: the body clears a mug's handle by about 1.5 cm
HEADING_DEG = {"left": 0.0, "right": 180.0}  # the pour heading by arm: from the arm's side toward the middle (OpenWAM's left arm tipped toward +x, -10..0 deg)
# heading_deg None: the pour tips along the fingers' closing line (the hand turns about its approach), the sign nearest HEADING_DEG. The fingers hold the bottle
# like a hinge on that line; tipped about any other axis, gravity turns it about the hinge in proportion to the angle between them (pour round 3, E-class debug:
# a grasp from 74 deg tipped toward +x, 16 deg off, swung the bottle 13-15 deg sideways and its mouth 4.5 cm toward the robot, the stream outside a mug)
HEADING_FROM_GRIP = True
# --- motion
SPEED_FREE, SPEED_FINE = 0.019, 0.008  # m a row
MOUTH_TOL_M = 0.005
CORRECTIONS = 2  # re-aims at a stage from the measured residual
SETTLE_M, SETTLE_RAD = 0.0005, 0.003
SETTLE_HOLDS = 3
STILL_M, STILL_RAD = 0.002, 0.01
BLOCKED_AFTER = 2
HOLDS_CLOSE, HOLDS_OPEN = 2, 3  # holds of 5 rows
# --- bottle_acquire
GRASP_TCP_Z = 0.862  # OpenWAM closed at tool centre z 0.853..0.877
GRASP_SHORT_M = 0.0  # the tool centre short of the bottle's axis at closing. OpenWAM's were 0.022 (the one pour that counted) to 0.056; at 0.022 the first two perception
# runs (2026-11-02, standard g1 and g2) tipped the bottle 19 deg in the hand on the lift and dropped it on the way to the cup: off the axis, its weight swings under the fingers
APPROACH_BACK_M = 0.10
HOVER_ABOVE_M = 0.08
APPROACH_PITCH_DEG = 12.0  # OpenWAM's tool x points this far below the horizon at its grasps (world up reads -0.21 along tool x)
ARM_BASE = {"left": (-0.3, -0.45), "right": (0.3, -0.45)}  # env_cfg/robot/dual_x5.yml
LIFT_M = 0.05
FOLLOW_MIN = 0.6  # of the hand's lift, the bottle's rise must be at least this to count as held
SHIFT_M = 0.04  # bottle_acquire_obs: after the lift the hand draws back this far, level; a held bottle's reading moves with it, one left standing does not
STAYED_MAX = 0.3  # of that shift: a reading that moved less than this stayed where it stood
# --- the way back
RESERVE_ROWS = 70  # kept from a pour's budget for bringing the bottle upright again (the BACK stages take about 60)
STANDING_TILT_DEG = 15.0  # pour_into_obs reads the bottle's mouth from a reading only while the held bottle is this close to upright
GRIP_ON_BODY_M = (0.02, 0.20)  # ... and the tool centre this high above the table (on the bottle's body): otherwise the bottle may have been lifted
READ_MIN = 0.6  # a reading below this confidence is not used (R08's frames: right after OpenWAM's closure the bottle reads 0.12 to 0.66, wrong by up to 6 cm when under 0.4)
BOTTLE_REST_Z = 0.825  # the bottle's origin standing on the table (the asset), where a lifted reading is asked for when no standing reading gave it
LOOK_LIFT_M = 0.04  # standing_mouth: a bottle read too poorly in the hand is lifted this far and read again
LIFT_AGREE_M = 0.015  # a lifted reading at least the hand's rise less this came along with the hand
STAGE_ROWS = 45  # a pour stage takes up to this many rows (a move, two corrections, its hold): with fewer left the tilt ends there (std g2 perception run ran out at 144 deg)
STREAM_DEG = 95.0  # from this tilt the stream runs (about 98 deg in the runs so far)
CUP_FOLLOW_MAX_M = 0.05  # pour: a cup re-read during the stream this close to the last reading is where the stream is aimed next (R08 std g1 perception run: it slid 2.2 cm)


class _Stop(Exception):
    """The skill ends here; the text is its status."""


def _geom():
    from .rescue_skills import angle_between, geom, quat_from_rotvec, quat_mul, rotvec_between
    return geom, angle_between, quat_from_rotvec, quat_mul, rotvec_between


def _matrix_quat(m):
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-12, 1.0 + m[i, i] - m[j, j] - m[k, k])) * 2.0
        q = [0.0, 0.0, 0.0, 0.0]
        q[0], q[i + 1], q[j + 1], q[k + 1] = (m[k, j] - m[j, k]) / s, 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def _rot_axis(axis, angle):
    a = np.asarray(axis, dtype=float) / max(1e-12, float(np.linalg.norm(axis)))
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _min_rot(a, b):
    """The smallest rotation taking unit vector ``a`` to ``b``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    c = float(np.clip(a @ b, -1.0, 1.0))
    axis = np.cross(a, b)
    if float(np.linalg.norm(axis)) < 1e-9:
        return np.eye(3) if c > 0 else _rot_axis([1.0, 0.0, 0.0], math.pi)
    return _rot_axis(axis, math.acos(c))


def _settle(api, arm):
    _, angle_between, *_ = _geom()
    for _ in range(SETTLE_HOLDS):
        was, used = api._state()["eef"][arm], api._skill_used
        api._hold(2)
        if api._skill_used == used:
            raise _Stop("host_ended")
        now = api._state()["eef"][arm]
        if math.dist(was["position"], now["position"]) < SETTLE_M and angle_between(was["quaternion_wxyz"], now["quaternion_wxyz"]) < SETTLE_RAD:
            return


def _go_link(api, arm, goal, quat, gripper, speed, tolerance_m=0.004, max_primitives=40):
    """Toward a link-frame target at ``speed`` m a row, each primitive from the measured pose. The outcome, with the residual and whether the arm stopped moving."""
    geom, angle_between, quat_from_rotvec, quat_mul, rotvec_between = _geom()
    goal = np.asarray(goal, dtype=float)
    limits = api.limits
    lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
    still, before, dist, ang = 0, None, float("inf"), float("inf")
    for _ in range(max_primitives):
        now = api._state()["eef"][arm]
        p, q = np.asarray(now["position"], dtype=float), np.asarray(now["quaternion_wxyz"], dtype=float)
        if before is not None:
            still = still + 1 if float(np.linalg.norm(p - before[0])) < STILL_M and angle_between(before[1], q) < STILL_RAD else 0
        before = (p, q)
        dp = goal - p
        dist = float(np.linalg.norm(dp))
        rv = rotvec_between(q, quat)
        ang = float(np.linalg.norm(rv))
        if dist <= tolerance_m and ang <= 0.03:
            return {"reached": True, "residual_m": round(dist, 4), "residual_rad": round(ang, 3), "blocked": False}
        if still >= BLOCKED_AFTER:
            return {"reached": False, "residual_m": round(dist, 4), "residual_rad": round(ang, 3), "blocked": True}
        frac = min(1.0, min(lim_t, speed * 5) / max(dist, 1e-9), lim_r / max(ang, 1e-9))
        q_next = geom.unit(quat_mul(quat_from_rotvec(rv * frac), q))
        steps = max(1, min(5, math.ceil(max(dist * frac / speed, ang * frac / limits["row_max_rotation_rad"]) + 1e-9)))
        used = api._skill_used
        api._eef(arm, p + dp * frac, q_next, gripper, steps)
        if api._skill_used == used:
            raise _Stop("host_ended")
    return {"reached": False, "residual_m": round(dist, 4), "residual_rad": round(ang, 3), "blocked": False}


def _go_tcp(api, arm, tcp, quat, gripper, speed, tolerance_m=0.004, max_primitives=40):
    geom = _geom()[0]
    return _go_link(api, arm, geom.link_for_tcp(tcp, quat), quat, gripper, speed, tolerance_m, max_primitives)


def _opening(api, arm):
    return float(api._state()["eef"][arm]["gripper_opening"])


def _pose(api, arm):
    now = api._state()["eef"][arm]
    return np.asarray(now["position"], dtype=float), _geom()[0].rot(now["quaternion_wxyz"]), now["quaternion_wxyz"]


def _tilt_deg(axis_world):
    return math.degrees(math.acos(float(np.clip(axis_world[2] / max(1e-9, float(np.linalg.norm(axis_world))), -1.0, 1.0))))


def _usable(reading):
    return bool(reading) and reading.get("pos") is not None


COMOVE_RISE_M = 0.03  # _still_held: the hand rises this far before the bottle is read where the remembered grasp puts it
COMOVE_CONF = 0.3  # ... a reading this sure is enough to place the mouth to a few cm (in-hand readings: 0.36..0.62, 8..62 mm)
COMOVE_M = 0.03  # ... and its mouth this close to where the grasp says it is counts as moving with the hand
HELD_MAX = 0.9  # a gripper reading under this and above HOLDING_MIN is a closed hand with something in it (the bottle: 0.66..0.71); an open hand reads its command, 1.0
MEMO_KEY = "pour_grasp"  # bottle_acquire_obs's arm, axis_in_link, mouth_in_link and opening_closed (main node 2026-11-02, after round 1)
CUP_MEMO = "pour_cup"  # the episode's last cup reading at or over READ_MIN (round 2, random g0: one 0.46 reading 16 mm from the other near-best cup kept the pour from starting)
CUP_AGREE_M = 0.015  # ... a weaker reading whose origin lies this close to it (xy) is that cup where it was, and the clear one is used: rounds 1-2, clear readings
# of one cup repeat within 2 mm, 7 of 9 weaker ones (0.19..0.58, the hand and bottle near it) lie within 13 mm of the clear one, one 22 mm. Offline against the
# layout (round 1, cups unmoved): the 21 clear readings lie within 3.0 mm of the cup, the weaker ones 0.9..22.7 mm; a mug's inner radius is 34 mm
CUP_CLEAR_M = 0.10  # ... and only while the cup cannot have been touched since: the clear reading came in this same program (no OpenWAM rows in between: the
# host stamps each memo with its program) and now neither hand's tool centre is within this of it (a mug's outer radius 4.5 cm, the bottle's body 4.1 cm, 1.4 cm)
CUP_KEEP = ("pos", "top", "instance", "kind", "yaw", "confidence")
CUP_PAIR_MIN = 0.4  # with no clear reading to lean on, two weaker readings at or over this, CUP_AGREE_M apart, the hands CUP_CLEAR_M away at both, give their mean;
# the second taken by the skill itself after the holding hand rises CUP_LOOK_RISE_M (another view past the hand). Offline (replayed to those rows, the cup's true place;
# 2 episodes only): round 2 random g0, the cup pushed 13 cm by OpenWAM, readings 0.46 and 0.52 lay 7.9 and 7.3 mm from it; round 1 random g1, 0.50 and 0.41, 9.6 and 9.8 mm
CUP_LOOK_RISE_M = 0.04


def _measured(api, name, arm, body, budget):
    """``body`` under its own row budget; every outcome comes back as a value."""
    from .rescue_skills import BudgetExhausted, SkillRefused
    out = {"skill": name, "arm": arm, "status": None, "rows": 0, "error": None}
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    api._skill_budget, api._skill_used, api._skill_primitives = (budget if remaining is None else min(budget, remaining)), 0, 0
    try:
        try:
            out["status"] = body(out) or "done"
        except _Stop as stop:
            out["status"] = str(stop)
        except BudgetExhausted as exc:
            out.update(status="budget_exhausted", error=str(exc))
        except SkillRefused as exc:
            out.update(status="refused", error=str(exc)[:400])
    finally:
        out["rows"] = api._skill_used
        out["remaining_rows"] = api._state().get("remaining_rows")
        api._skill_budget = None
        api._skill_used += used
        api._skill_primitives += primitives
    return out


# ---------------------------------------------------------------------------------------------- the held bottle and the cup

def held_geometry(api, arm, bottle, axis_in_link=None):
    """Where the held bottle's axis and mouth are in the arm-link frame: the axis from the grasp (``axis_in_link``, else OpenWAM's), the mouth from one reading of
    the bottle along that axis. Returns (axis_in_link, mouth_in_link, reading summary)."""
    p, r, _ = _pose(api, arm)
    axis = np.asarray(axis_in_link if axis_in_link is not None else AXIS_IN_LINK, dtype=float)
    axis = axis / float(np.linalg.norm(axis))
    reading = api.locate(bottle)
    note = {"read": _usable(reading), "confidence": (reading or {}).get("confidence"), "note": (reading or {}).get("note")}
    if _usable(reading):
        mouth = np.asarray(reading["pos"], dtype=float) + MOUTH_ALONG_M * (r @ axis)
        mouth_in_link = r.T @ (mouth - p)
    else:  # no reading: the mouth where OpenWAM's grasps put it, 0.12 m above the tool centre along the axis
        from .rescue_skills import TCP_OFFSET
        mouth_in_link = np.asarray(TCP_OFFSET, dtype=float) + 0.12 * axis
    return axis, mouth_in_link, note


def _hands_to(api, xy):
    geom = _geom()[0]
    return {arm: round(float(np.hypot(*np.subtract(geom.tool_center({"pos": list(p), "quat": q})[:2], xy[:2]))), 4)
            for arm in ("left", "right") for p, _, q in [_pose(api, arm)]}


def _cup_read(api, cup, min_confidence, look=None):
    """One reading of the cup. With ``min_confidence``: a reading that clears it is kept in the episode's memo (CUP_MEMO); one under it whose origin lies within
    CUP_AGREE_M of the kept one is taken as that cup unmoved, and the kept reading comes back instead (the second item says so); otherwise the reading as it came.
    With ``look`` (it moves the hand for another view) and nothing to lean on, a weaker reading gets a second one and the two may stand together (_cup_pair)."""
    reading, agree = _cup_kept(api, cup, min_confidence)
    if look is None or not _usable(reading) or (agree or {}).get("used") == "last_clear" or float(reading.get("confidence") or 0.0) >= min_confidence:
        return reading, agree
    return _cup_pair(api, cup, reading, agree, look, min_confidence)


def _cup_pair(api, cup, first, agree, look, min_confidence):
    """Two weaker readings of an untouched cup: each at or over CUP_PAIR_MIN, CUP_AGREE_M apart, both hands CUP_CLEAR_M from it at both; their mean, else the first."""
    pair = {"first_confidence": first.get("confidence"), "hand_to_cup_m": [_hands_to(api, first["pos"])]}
    agree = dict(agree or {}, pair=pair)
    if float(first.get("confidence") or 0.0) < CUP_PAIR_MIN or min(pair["hand_to_cup_m"][0].values()) < CUP_CLEAR_M:
        return first, dict(agree, used="none")
    look()
    second = api.locate(cup)
    pair["second_confidence"] = (second or {}).get("confidence")
    if not _usable(second):
        return first, dict(agree, used="none")
    if float(second.get("confidence") or 0.0) >= min_confidence:  # clear from the new view: that reading, kept as any clear one
        _memo(api, CUP_MEMO, {k: _plain(second[k]) for k in CUP_KEEP if second.get(k) is not None})
        return second, dict(agree, used="second_clear")
    pair["hand_to_cup_m"].append(_hands_to(api, second["pos"]))
    off = float(np.hypot(*np.subtract(second["pos"][:2], first["pos"][:2])))
    pair["off_m"] = round(off, 4)
    if float(second.get("confidence") or 0.0) < CUP_PAIR_MIN or off > CUP_AGREE_M or min(pair["hand_to_cup_m"][1].values()) < CUP_CLEAR_M:
        return first, dict(agree, used="none")
    mean = dict(first, pos=[(float(a) + float(b)) / 2.0 for a, b in zip(first["pos"], second["pos"])], confidence=min(first["confidence"], second["confidence"]))
    if first.get("top") is not None and second.get("top") is not None:
        mean["top"] = [(float(a) + float(b)) / 2.0 for a, b in zip(first["top"], second["top"])]
    return mean, dict(agree, used="pair")


def _cup_kept(api, cup, min_confidence):
    reading = api.locate(cup)
    if not min_confidence or not _usable(reading):
        return reading, None
    if float(reading.get("confidence") or 0.0) >= min_confidence:
        _memo(api, CUP_MEMO, {k: _plain(reading[k]) for k in CUP_KEEP if reading.get(k) is not None})
        return reading, None
    last, program = _memo(api, CUP_MEMO, program=True)
    if not last or last.get("pos") is None:
        return reading, None
    off = float(np.hypot(*np.subtract(reading["pos"][:2], last["pos"][:2])))
    hands = _hands_to(api, last["pos"])
    agree = {"weak_confidence": reading.get("confidence"), "weak_note": reading.get("note"), "off_m": round(off, 4), "same_program": last.get("cell_id") == program,
             "hand_to_cup_m": hands}
    untouched = agree["same_program"] and program is not None and min(hands.values()) >= CUP_CLEAR_M
    return (last, dict(agree, used="last_clear")) if untouched and off <= CUP_AGREE_M else (reading, dict(agree, used="none"))


def _plain(value):
    return value.tolist() if isinstance(value, np.ndarray) else ([_plain(v) for v in value] if isinstance(value, (list, tuple)) else value)


def cup_mouth(api, cup, cup_kind, min_confidence=0.0, look=None):
    """The cup's mouth centre (x, y), rim z and inner radius from one reading of the cup: the reading's ``top`` (the fitted template's rim centre) when it has one, else
    its origin and the kind's constants. ``cup_kind`` None takes the kind from the reading's instance. None without a usable reading. A reading under
    ``min_confidence`` that agrees with the episode's last clear one stands for it (_cup_read; ``agree`` in the note)."""
    reading, agree = _cup_read(api, cup, min_confidence, look)
    if agree is not None and agree["used"] == "none":
        return None, {"read": True, "confidence": reading.get("confidence"), "note": reading.get("note"), "agree": agree}
    if not _usable(reading) or (agree is None and float(reading.get("confidence") or 0.0) < min_confidence):
        return None, {"read": _usable(reading), "confidence": (reading or {}).get("confidence"), "note": (reading or {}).get("note")}
    instance = reading.get("instance") or ""
    seen_kind = reading.get("kind") if reading.get("kind") in CUPS else ("goblet" if instance.startswith("goblet") else ("mug" if instance.startswith("mug") else None))
    kind_name = cup_kind or seen_kind or "mug"
    kind = CUPS[kind_name]
    pos = reading["pos"]
    note = {"read": True, "confidence": reading.get("confidence"), "note": reading.get("note"), "pos": [round(float(v), 4) for v in pos], "instance": instance or None,
            "kind": kind_name, "kind_seen": seen_kind}
    if agree is not None:
        note["agree"] = agree
    if reading.get("top") is not None:
        top = reading["top"]
        note["from"] = "top"
        return {"xy": [float(top[0]), float(top[1])], "rim_z": float(top[2]), "radius_m": kind["radius_m"], "nearer_m": kind["nearer_m"], "lower_m": kind["lower_m"]}, note
    yaws = [y for y in (reading.get("yaw") or []) if y.get("deg") is not None]
    yaw = math.radians(float(max(yaws, key=lambda y: y.get("score") or 0.0)["deg"])) if yaws else 0.0  # the handle's side, as the reading has it
    dx = kind["mouth_dx_m"]
    note.update(yaw_deg=round(math.degrees(yaw), 1), **{"from": "kind"})
    return {"xy": [float(pos[0]) + dx * math.cos(yaw), float(pos[1]) + dx * math.sin(yaw)], "rim_z": TABLE_Z + kind["rim_m"], "radius_m": kind["radius_m"],
            "nearer_m": kind["nearer_m"], "lower_m": kind["lower_m"]}, note


def _mouth_of(reading):
    """The bottle's mouth in the world from a reading of it upright: the fitted template's top (its lip), else BOTTLE_LENGTH_M above its base."""
    if reading.get("top") is not None:
        return np.asarray(reading["top"], dtype=float)
    return np.array([float(reading["pos"][0]), float(reading["pos"][1]), TABLE_Z + float(reading.get("lifted_m") or 0.0) + BOTTLE_LENGTH_M])


def standing_mouth(api, arm, bottle, axis_in_link=None):
    """pour_into_obs: the mouth in the arm-link frame from one reading of the bottle while it still stands on the table (upright in the hand, the tool centre on its body):
    the mouth is then above the reading's x, y at BOTTLE_LENGTH_M over the table. Otherwise OpenWAM's grasp (0.12 m above the tool centre along the axis), marked as such.
    Returns (axis_in_link, mouth_in_link, note)."""
    from .rescue_skills import TCP_OFFSET
    geom = _geom()[0]
    p, r, quat = _pose(api, arm)
    axis = np.asarray(axis_in_link if axis_in_link is not None else AXIS_IN_LINK, dtype=float)
    axis = axis / float(np.linalg.norm(axis))
    tcp_above = float(geom.tool_center({"pos": list(p), "quat": quat})[2]) - TABLE_Z
    note = {"tilt_deg": round(_tilt_deg(r @ axis), 1), "tcp_above_table_m": round(tcp_above, 4)}
    if note["tilt_deg"] <= STANDING_TILT_DEG and GRIP_ON_BODY_M[0] <= tcp_above <= GRIP_ON_BODY_M[1]:
        tcp = np.asarray(geom.tool_center({"pos": list(p), "quat": quat}), dtype=float)
        level = r[:, 0] * np.array([1.0, 1.0, 0.0])
        level = level / max(1e-9, float(np.linalg.norm(level)))
        hint = tcp[:2] + GRASP_SHORT_M * level[:2]
        # the hand may already have lifted it (OpenWAM does, 2.6 cm in R08 std g1): standing, or lifted round LOOK_LIFT_M, as locate finds it
        reading = api.locate(bottle, near=[float(hint[0]), float(hint[1]), BOTTLE_REST_Z + LOOK_LIFT_M])
        note.update(read=_usable(reading), confidence=(reading or {}).get("confidence"), lifted_m=(reading or {}).get("lifted_m"), note=(reading or {}).get("note"))
        if _usable(reading) and float(reading.get("confidence") or 0.0) >= READ_MIN:
            note["mouth_from"] = "reading_standing" if not reading.get("lifted_m") else "reading_held"
            return axis, r.T @ (_mouth_of(reading) - p), note
        # too poor a look with the hand on it: lift it a little, still upright, and look again
        if _usable(reading):
            hint = np.asarray(reading["pos"][:2], dtype=float)
        before = float(reading.get("lifted_m") or 0.0) if _usable(reading) else 0.0
        _go_tcp(api, arm, tcp + [0.0, 0.0, LOOK_LIFT_M], quat, "closed", SPEED_FINE, tolerance_m=0.004)
        _settle(api, arm)
        p, r, quat = _pose(api, arm)
        rise = float(geom.tool_center({"pos": list(p), "quat": quat})[2]) - float(tcp[2])
        second = api.locate(bottle, near=[float(hint[0]), float(hint[1]), BOTTLE_REST_Z + before + rise])
        look = note["look"] = {"rise_m": round(rise, 4), "read": _usable(second), "confidence": (second or {}).get("confidence"), "lifted_m": (second or {}).get("lifted_m"),
                               "heights": (second or {}).get("heights"), "note": (second or {}).get("note")}
        if (_usable(second) and float(second.get("confidence") or 0.0) >= READ_MIN and second.get("lifted_m") is not None
                and float(second["lifted_m"]) >= rise - LIFT_AGREE_M):
            look["came_along"] = True  # seen upright, off the table at least as high as the hand rose: in the hand
            note["mouth_from"] = "reading_lifted"
            return axis, r.T @ (_mouth_of(second) - p), note
        look["came_along"] = False if _usable(second) and second.get("lifted_m") == 0.0 and float(second.get("confidence") or 0.0) >= READ_MIN else None
        note["low_confidence"] = True
    note["mouth_from"] = "grasp_prior"
    return axis, np.asarray(TCP_OFFSET, dtype=float) + 0.12 * axis, note


# ---------------------------------------------------------------------------------------------- pour_into

def pour_into(api, arm, cup_kind="mug", cup="cup", bottle="bottle", heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0,
              cycles=1, axis_in_link=None, budget=300):
    """Pour from the bottle ``arm`` holds into ``cup``: bring it upright beside the cup, tilt it through the table with the mouth placed against the cup's mouth, hold
    at the steep stages, bring it back through 40 degrees (held while drops settle) to upright. ``cycles`` 2 does the tilt and the return twice. The shifts move every
    mouth target: behind (positive, away from the cup's centre against the heading), to the side (positive, left of the heading) and up. Returns the bottle's tilt and
    the mouth's residual at every stage, the most tilt reached, the rows above 100 degrees, whether the cup's reading moved, and the opening before and after.
    Whatever stops it part way, a tipped bottle is brought back upright before it returns (``stopped`` says what stopped it)."""
    held = lambda: held_geometry(api, arm, bottle, axis_in_link)  # noqa: E731
    return _measured(api, "pour_into", arm, _pour_body(api, arm, held, cup_kind, cup, heading_deg, behind_shift_m, side_shift_m, height_shift_m, cycles), budget)


def pour_into_obs(api, arm, cup_kind=None, cup="cup", bottle="bottle", heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0,
                  cycles=1, axis_in_link=None, mouth_in_link=None, budget=300):
    """pour_into on what a program can observe: the mouth in the hand is ``mouth_in_link`` (from bottle_acquire_obs) or, without it, read from the bottle while it still
    stands in the hand (standing_mouth); the cup from one reading before and one after. ``mouth_from`` in the result says which; ``grasp_prior`` is OpenWAM's typical grasp,
    good to about 2 cm. ``cup_kind`` None takes it from the cup's reading; a cup or bottle reading under READ_MIN is not used."""
    last = None
    if mouth_in_link is None:  # a later program that did not pass them: the grasp this episode's last bottle_acquire_obs made on this arm
        last = _memo(api, MEMO_KEY)
        last = last if last and last.get("arm") == arm and last.get("mouth_in_link") else None
    if mouth_in_link is not None:
        axis = np.asarray(axis_in_link if axis_in_link is not None else AXIS_IN_LINK, dtype=float)
        held = lambda: (axis / float(np.linalg.norm(axis)), np.asarray(mouth_in_link, dtype=float), {"mouth_from": "acquire"})  # noqa: E731
    elif last is not None:
        def held():
            ok, check = _still_held(api, arm, bottle, last)
            if ok:
                axis = np.asarray(axis_in_link if axis_in_link is not None else last["axis_in_link"], dtype=float)
                return axis / float(np.linalg.norm(axis)), np.asarray(last["mouth_in_link"], dtype=float), {"mouth_from": "last_acquire", "still_held": check}
            axis, mouth, note = standing_mouth(api, arm, bottle, axis_in_link)
            note["still_held"] = check
            return axis, mouth, note
    else:
        held = lambda: standing_mouth(api, arm, bottle, axis_in_link)  # noqa: E731
    return _measured(api, "pour_into_obs", arm, _pour_body(api, arm, held, cup_kind, cup, heading_deg, behind_shift_m, side_shift_m, height_shift_m, cycles, READ_MIN),
                     budget)


def _pour_body(api, arm, held, cup_kind, cup, heading_deg, behind_shift_m, side_shift_m, height_shift_m, cycles, min_confidence=0.0):
    def body(out):
        geom, angle_between, *_ = _geom()
        if cup_kind is not None and cup_kind not in CUPS:
            out["why"] = f"cup_kind is one of {sorted(CUPS)}"
            return "refused_kind"
        api._hold(5, gripper="closed", arm=arm)  # a closing still settling (OpenWAM closes at rows 27..32) reads its grip after this; a held grip stays held
        opening = _opening(api, arm)
        out["opening_before"] = round(opening, 4)
        if opening <= HOLDING_MIN:
            return "not_held"
        _settle(api, arm)
        axis, mouth_in_link, bottle_note = held()
        out["bottle_reading"] = bottle_note
        if "mouth_from" in bottle_note:
            out["mouth_from"] = bottle_note["mouth_from"]
        out["mouth_in_link"] = [round(float(v), 4) for v in mouth_in_link]
        p, r, quat_now = _pose(api, arm)
        tilt0 = _tilt_deg(r @ axis)
        out["tilt_at_start_deg"] = round(tilt0, 1)
        def look():  # the holding hand rises a little, the bottle still upright: another view of the cup past it
            q_tcp = geom.tool_center({"pos": list(p), "quat": quat_now})
            _go_tcp(api, arm, np.asarray(q_tcp, dtype=float) + [0.0, 0.0, CUP_LOOK_RISE_M], quat_now, "closed", SPEED_FINE, tolerance_m=0.004)
        target, cup_note = cup_mouth(api, cup, cup_kind, min_confidence, look)
        out["cup_reading"] = cup_note
        if target is None:
            return "no_cup_reading"
        out["cup_mouth"] = {"xy": [round(v, 4) for v in target["xy"]], "rim_z": round(target["rim_z"], 4), "nearer_m": target["nearer_m"], "lower_m": target["lower_m"]}
        heading = math.radians(_heading(arm, r, heading_deg))
        out["heading_deg"] = round(math.degrees(heading), 1)
        h_dir = np.array([math.cos(heading), math.sin(heading), 0.0])
        side = np.array([-h_dir[1], h_dir[0], 0.0])
        n = np.cross([0.0, 0.0, 1.0], h_dir)
        # level: the smallest turn of the present hand that stands the bottle up; every stage is that, tipped about n toward the heading
        r_level = _min_rot(r @ axis, [0.0, 0.0, 1.0]) @ r
        centre = np.array([target["xy"][0], target["xy"][1], target["rim_z"]])

        def aim(theta, behind, above):
            rot = _rot_axis(n, math.radians(theta)) @ r_level
            mouth = centre - (behind - target["nearer_m"] + behind_shift_m) * h_dir + side_shift_m * side + np.array([0.0, 0.0, above - target["lower_m"] + height_shift_m])
            return mouth, rot

        stages = out["stages"] = []

        def stage(name, theta, behind, above, rows_held, speed, tol=MOUTH_TOL_M, gripper="closed"):
            mouth, rot = aim(theta, behind, above)
            quat = _matrix_quat(rot)
            goal = mouth - rot @ mouth_in_link
            entry = {"name": name, "tilt_target": theta}
            moves = []
            for _ in range(1 + CORRECTIONS):
                moves.append(_go_link(api, arm, goal, quat, gripper, speed, tolerance_m=0.003))
                if moves[-1]["blocked"]:
                    break
                _settle(api, arm)
                pn, rn, _ = _pose(api, arm)
                err = mouth - (pn + rn @ mouth_in_link)
                if float(np.linalg.norm(err)) <= tol:
                    break
                goal = goal + err  # the controller's steady offset: aim past it
            pn, rn, _ = _pose(api, arm)
            err = mouth - (pn + rn @ mouth_in_link)
            entry.update(tilt=round(_tilt_deg(rn @ axis), 1), mouth_err_mm=round(1000 * float(np.linalg.norm(err)), 1), blocked=moves[-1]["blocked"],
                         moves=len(moves))
            for _ in range(int(rows_held) // 5):
                api._hold(5, gripper=gripper, arm=arm)
            if int(rows_held) % 5:
                api._hold(int(rows_held) % 5, gripper=gripper, arm=arm)
            entry["opening"] = round(_opening(api, arm), 4)
            stages.append(entry)
            if entry["opening"] <= HOLDING_MIN:  # the fast sign: a hand that closed on nothing
                raise _Stop("dropped")
            if moves[-1]["blocked"]:
                raise _Stop("blocked")
            return entry

        from .rescue_skills import BudgetExhausted, SkillRefused
        tilt_rows = {"above_100": 0}
        held_from = api._skill_used
        reserve = min(RESERVE_ROWS, max(0, api._skill_budget - api._skill_used - 60)) if api._skill_budget is not None else 0
        if api._skill_budget is not None:
            api._skill_budget -= reserve  # the tilt runs out of rows before the way back does
        try:
            if tilt0 < 60.0:
                # up first, then over, then standing upright beside the cup
                mouth_now = p + r @ mouth_in_link
                up_z = max(mouth_now[2], centre[2] + START[2] + height_shift_m)
                _go_link(api, arm, np.array([mouth_now[0], mouth_now[1], up_z]) - r @ mouth_in_link, quat_now, "closed", SPEED_FINE, tolerance_m=0.01)
                stage("start", *START, 0, SPEED_FREE, tol=0.01)
                pour = POUR
            else:  # already tipped past the stream's start: straight to the nearest stage at or above it
                pour = tuple(s for s in POUR if s[0] >= tilt0 - 5.0) or POUR[-1:]
                out["joined_at_deg"] = pour[0][0]
            track = out["cup_track"] = []
            for cycle in range(int(cycles)):
                for theta, behind, above, rows_held in pour:
                    before = api._skill_used
                    if stages and stages[-1]["tilt"] >= STREAM_DEG:  # the stream may push the cup: look where it is now, aim there
                        seen, seen_note = cup_mouth(api, cup, cup_kind, min_confidence)
                        moved = None if seen is None else math.dist(seen["xy"], centre[:2])
                        track.append({"before_deg": theta, "read": seen is not None, "confidence": seen_note.get("confidence"),
                                      "moved_m": None if moved is None else round(moved, 4)})
                        if moved is not None and moved <= CUP_FOLLOW_MAX_M:
                            centre[:2] = seen["xy"]
                    if api._skill_budget is not None and api._skill_budget - api._skill_used < STAGE_ROWS:
                        out["cut_at_deg"] = theta  # too few rows for another stage: straight to the way back, not a stop part way
                        break
                    stage(f"pour{cycle}", theta, behind, above, rows_held, SPEED_FINE)
                    if theta >= 100.0:
                        tilt_rows["above_100"] += api._skill_used - before
                if api._skill_budget is not None:
                    api._skill_budget += reserve
                    reserve = 0
                # a tilt cut short comes back from where it got to: a way-back stage above it would tip the bottle further, fast (round 3 E validation,
                # r2 random g2: cut after 66 deg, the 120 deg stage swung the bottle and knocked the mug over)
                got_to = stages[-1]["tilt"] if stages else tilt0
                for theta, behind, above, rows_held in BACK:
                    if theta >= got_to - 5.0 and theta != BACK[-1][0]:
                        continue
                    stage(f"back{cycle}", theta, behind, above, rows_held, SPEED_FINE, tol=0.01)
                pour = POUR
                if api._skill_budget is not None and cycle + 1 < int(cycles):
                    reserve = min(RESERVE_ROWS, max(0, api._skill_budget - api._skill_used - 60))
                    api._skill_budget -= reserve
        except (_Stop, SkillRefused, BudgetExhausted) as exc:
            if api._skill_budget is not None:
                api._skill_budget += reserve
            if str(exc) == "host_ended":
                raise
            out["stopped"] = (type(exc).__name__ + ": " + str(exc))[:300]
            out["way_back"] = None if str(exc) == "dropped" else _upright(api, arm, axis, aim, mouth_in_link)  # nothing in the hand to bring back
            out["max_tilt_deg"] = max([s["tilt"] for s in stages] or [tilt0])
            _, rn, _ = _pose(api, arm)
            out["tilt_at_end_deg"] = round(_tilt_deg(rn @ axis), 1)
            raise
        out["rows_pouring"] = api._skill_used - held_from
        out["rows_above_100"] = tilt_rows["above_100"]
        out["max_tilt_deg"] = max(s["tilt"] for s in stages)
        _, rn, _ = _pose(api, arm)
        out["tilt_at_end_deg"] = round(_tilt_deg(rn @ axis), 1)
        out["opening_after"] = round(_opening(api, arm), 4)
        after, after_note = cup_mouth(api, cup, cup_kind, min_confidence)
        out["cup_reading_after"] = after_note
        if after is not None:
            out["cup_moved_m"] = round(math.dist(after["xy"], target["xy"]), 4)
        if out["opening_after"] <= HOLDING_MIN:
            return "dropped"
        return "poured"

    return body


def _heading(arm, r, heading_deg):
    """The pour heading in degrees: ``heading_deg`` when given; else along the hand's closing line (its y axis, level), the way nearer HEADING_DEG[arm]."""
    if heading_deg is not None:
        return float(heading_deg)
    default = HEADING_DEG[arm]
    if not HEADING_FROM_GRIP or math.hypot(r[0, 1], r[1, 1]) < 0.5:
        return default
    line = math.degrees(math.atan2(r[1, 1], r[0, 1]))
    best = min((line, line + 180.0), key=lambda h: abs((h - default + 180.0) % 360.0 - 180.0))
    return (best + 180.0) % 360.0 - 180.0


def _upright(api, arm, axis, aim, mouth_in_link):
    """After a stop part way: the BACK stages below the present tilt, each tried once, a refusal or a block going on to the next. Returns the tilts reached."""
    from .rescue_skills import BudgetExhausted, SkillRefused
    _, rn, _ = _pose(api, arm)
    tilt = _tilt_deg(rn @ axis)
    reached = []
    if tilt <= 30.0:
        return {"from_deg": round(tilt, 1), "stages": reached}
    for theta, behind, above, rows_held in BACK:
        if theta >= tilt - 5.0:
            continue
        mouth, rot = aim(theta, behind, above)
        try:
            move = _go_link(api, arm, mouth - rot @ mouth_in_link, _matrix_quat(rot), "closed", SPEED_FINE, tolerance_m=0.01)
            for _ in range(int(rows_held) // 5):
                api._hold(5, gripper="closed", arm=arm)
        except (_Stop, SkillRefused, BudgetExhausted) as exc:
            reached.append({"tilt_target": theta, "error": str(exc)[:120]})
            if str(exc) == "host_ended":
                break
            continue
        _, rn, _ = _pose(api, arm)
        reached.append({"tilt_target": theta, "tilt": round(_tilt_deg(rn @ axis), 1), "blocked": move["blocked"]})
    return {"from_deg": round(tilt, 1), "stages": reached}


# ---------------------------------------------------------------------------------------------- bottle_acquire

def _grasp_quat(arm, bottle_xy):
    """The tool pointing from the arm's base toward the bottle, APPROACH_PITCH_DEG below the horizon, fingers closing level (OpenWAM's grasp, about its axis)."""
    bx, by = ARM_BASE[arm]
    h = math.atan2(bottle_xy[1] - by, bottle_xy[0] - bx)
    pitch = math.radians(APPROACH_PITCH_DEG)
    x = np.array([math.cos(pitch) * math.cos(h), math.cos(pitch) * math.sin(h), -math.sin(pitch)])
    y = np.array([-math.sin(h), math.cos(h), 0.0])
    return _matrix_quat(np.column_stack([x, y, np.cross(x, y)])), x


def bottle_acquire(api, arm=None, bottle="bottle", budget=120):
    """Grasp the standing bottle round its body from the side and lift it: reads the bottle, picks the arm on its side (or ``arm``), comes in level from behind at the
    body's height, closes, lifts 5 cm and reads the bottle again. Returns the opening after closing and after the lift, how far the bottle rose against the hand, and the
    bottle's axis in the arm-link frame (pass it to pour_into)."""
    return _measured(api, "bottle_acquire", arm, _acquire_body(api, arm, bottle, observed=False), budget)


def bottle_acquire_obs(api, arm=None, bottle="bottle", budget=130):
    """bottle_acquire on what a program can observe. After the lift (straight up) the hand draws back SHIFT_M level and the bottle is read again, asked both ways:
    standing where it was, or lifted by the hand's rise (locate's ``near`` z). ``follows`` is True when it is seen clearly, lifted and moved with the hand (status ``held``);
    False when it is seen standing where it was (``not_following``); None otherwise (``held_unverified``: tipped in the hand, or hidden). Also returns ``mouth_in_link``, the mouth in the hand from the reading while the bottle stood (pass it and ``axis_in_link`` to
    pour_into_obs)."""
    cup_first, _ = _cup_read(api, "cup", READ_MIN)  # the cup while the hand is still away from it: kept for pour_into_obs when the hand and bottle are near it later
    out = _measured(api, "bottle_acquire_obs", arm, _acquire_body(api, arm, bottle, observed=True), budget)
    out["cup_seen"] = {"read": _usable(cup_first), "confidence": (cup_first or {}).get("confidence"), "kept": _usable(cup_first) and float(cup_first.get("confidence") or 0.0) >= READ_MIN}
    if out["status"] in ("held", "held_unverified") and out.get("mouth_in_link"):  # what the skill measured, for a later pour_into_obs that is not given it
        _memo(api, MEMO_KEY, {key: out.get(key) for key in ("arm", "axis_in_link", "mouth_in_link", "opening_closed", "follows")})
    return out


SET_DOWN_TCP_Z = TABLE_Z + 0.080  # bottle_regrasp_obs lowers the tool centre toward this: under every closure OpenWAM made (tool centre 0.088..0.112 above the
# table), so the bottle's base meets the table on the way and the arm stops there, or the bottle slides up between the fingers, standing either way
SPEED_SET = 0.004  # m a row while lowering onto the table
SET_DOWN_CUP_M = 0.12  # the bottle is set down at least this far (xy) from the cup's reading: its body 4.1 cm, a mug 4.5 cm, the fingers and the way back in
SET_DOWN_ROWS = 80


def bottle_regrasp_obs(api, arm, bottle="bottle", budget=210):
    """For a bottle another hand closed on (OpenWAM's grasp: where the mouth sits in it is not known): stand it back on the table and grasp it again with
    bottle_acquire_obs, which measures the mouth in the hand. The set-down levels the bottle as OpenWAM's grasp holds it (AXIS_IN_LINK), keeps it SET_DOWN_CUP_M
    from the cup's reading, lowers it until the table stops it, opens, draws back and up, and reads the bottle standing. Returns bottle_acquire_obs's result with
    ``set_down``; without a bottle in the hand, or when the set-down is stopped, the set-down's own result."""
    down = _measured(api, "bottle_set_down_obs", arm, _set_down_body(api, arm, bottle), min(SET_DOWN_ROWS, budget))
    if down["status"] not in ("set_down", "set_down_unseen"):
        return dict(down, skill="bottle_regrasp_obs", set_down=dict(down))
    got = bottle_acquire_obs(api, arm=arm, bottle=bottle, budget=max(1, budget - down["rows"]))
    got.update(skill="bottle_regrasp_obs", set_down=down, rows=got["rows"] + down["rows"])
    return got


def _set_down_body(api, arm, bottle):
    def body(out):
        geom = _geom()[0]
        opening = _opening(api, arm)
        out["opening_before"] = round(opening, 4)
        if not HOLDING_MIN < opening < HELD_MAX:  # open, or closed on nothing
            return "not_held"
        p, r, quat = _pose(api, arm)
        axis = np.asarray(AXIS_IN_LINK, dtype=float) / float(np.linalg.norm(AXIS_IN_LINK))
        out["tilt_before_deg"] = round(_tilt_deg(r @ axis), 1)
        r_level = _min_rot(r @ axis, [0.0, 0.0, 1.0]) @ r
        q_level = _matrix_quat(r_level)
        tcp = np.asarray(geom.tool_center({"pos": list(p), "quat": quat}), dtype=float)
        legs = out["legs"] = {}
        spot = tcp[:2].copy()
        cup, _ = _cup_read(api, "cup", READ_MIN)  # a clear one is kept for the pour after the grasp, as bottle_acquire_obs's own is
        if _usable(cup) and float(cup.get("confidence") or 0.0) >= READ_MIN:
            away = spot - np.asarray(cup["pos"][:2], dtype=float)
            gap = float(np.linalg.norm(away))
            out["cup_gap_m"] = round(gap, 4)
            if gap < SET_DOWN_CUP_M:
                spot = np.asarray(cup["pos"][:2], dtype=float) + SET_DOWN_CUP_M * (away / gap if gap > 1e-6 else np.array([0.0, -1.0]))
        lift_z = max(float(tcp[2]), SET_DOWN_TCP_Z + 0.03)
        legs["level"] = _go_tcp(api, arm, [float(tcp[0]), float(tcp[1]), lift_z], q_level, "closed", SPEED_FINE, tolerance_m=0.006)
        if float(np.linalg.norm(spot - tcp[:2])) > 0.005:
            legs["over"] = _go_tcp(api, arm, [float(spot[0]), float(spot[1]), lift_z], q_level, "closed", SPEED_FINE, tolerance_m=0.006)
        legs["down"] = _go_tcp(api, arm, [float(spot[0]), float(spot[1]), SET_DOWN_TCP_Z], q_level, "closed", SPEED_SET, tolerance_m=0.003)
        p, r, quat = _pose(api, arm)
        here = np.asarray(geom.tool_center({"pos": list(p), "quat": quat}), dtype=float)
        out["tcp_down_above_table_m"] = round(float(here[2]) - TABLE_Z, 4)
        out["tilt_down_deg"] = round(_tilt_deg(r @ axis), 1)
        for _ in range(HOLDS_OPEN):
            api._hold(5, gripper="open", arm=arm)
        out["opening_released"] = round(_opening(api, arm), 4)
        level = r[:, 0] * np.array([1.0, 1.0, 0.0])
        level = level / max(1e-9, float(np.linalg.norm(level)))
        legs["back"] = _go_tcp(api, arm, here - APPROACH_BACK_M * level, quat, "open", SPEED_FINE, tolerance_m=0.01)
        legs["up"] = _go_tcp(api, arm, here - APPROACH_BACK_M * level + [0.0, 0.0, HOVER_ABOVE_M], quat, "open", SPEED_FREE, tolerance_m=0.01)
        reading = api.locate(bottle)
        out["reading_after"] = {"read": _usable(reading), "confidence": (reading or {}).get("confidence"), "lifted_m": (reading or {}).get("lifted_m"),
                                "pos": None if not _usable(reading) else [round(float(v), 4) for v in reading["pos"]], "note": (reading or {}).get("note")}
        seen = _usable(reading) and float(reading.get("confidence") or 0.0) >= READ_MIN
        return "set_down" if seen else "set_down_unseen"

    return body


def _still_held(api, arm, bottle, last):
    """Whether the hand still holds the bottle ``last``'s grasp measured. Co-motion is the evidence, the opening only an aid (main node 2026-11-02): the acquire
    saw the bottle move with the hand (follows True), or now the hand rises COMOVE_RISE_M and the bottle is read where that grasp puts its mouth, off the table.
    Returns (held, what was checked)."""
    geom = _geom()[0]
    opening = _opening(api, arm)
    check = {"opening": round(opening, 4)}
    if not HOLDING_MIN < opening < HELD_MAX:  # open, or closed on nothing
        check["held"] = False
        return False, check
    if last.get("follows") is True:
        check.update(held=True, by="acquire_comotion")
        return True, check
    p, r, quat = _pose(api, arm)
    tcp = np.asarray(geom.tool_center({"pos": list(p), "quat": quat}), dtype=float)
    _go_tcp(api, arm, tcp + [0.0, 0.0, COMOVE_RISE_M], quat, "closed", SPEED_FINE, tolerance_m=0.004)
    _settle(api, arm)
    p, r, quat = _pose(api, arm)
    axis = r @ np.asarray(last["axis_in_link"], dtype=float)
    mouth = p + r @ np.asarray(last["mouth_in_link"], dtype=float)
    origin = mouth - MOUTH_ALONG_M * axis / float(np.linalg.norm(axis))
    reading = api.locate(bottle, near=[float(v) for v in origin])
    seen = _usable(reading) and float(reading.get("confidence") or 0.0) >= COMOVE_CONF and reading.get("top") is not None
    off = float(np.linalg.norm(np.asarray(reading["top"], dtype=float) - mouth)) if seen else None
    check.update(by="comotion_now", rise_m=COMOVE_RISE_M, read=_usable(reading), confidence=(reading or {}).get("confidence"),
                 lifted_m=(reading or {}).get("lifted_m"), mouth_off_m=None if off is None else round(off, 4))
    check["held"] = bool(seen and off <= COMOVE_M and float(reading.get("lifted_m") or 0.0) > 0.0)  # where the hand carries it, and off the table
    return check["held"], check


def _memo(api, key, value=None, program=False):
    """The episode's skill memo on the host (review_rescue_cell, method skill_memo): with ``value`` it is stored, either way the stored value comes back
    (the host adds the program, ``cell_id``, and row it was stored in). Only what a skill measured itself, never the simulator's state. None when the host
    keeps no memo (a scripted driver). ``program`` True also returns the program now running."""
    try:
        reply = api._call("skill_memo", {"key": key} if value is None else {"key": key, "value": value})
    except Exception:  # noqa: BLE001 - no memo is a memo with nothing in it
        reply = None
    reply = reply if isinstance(reply, dict) else {}
    return (reply.get("value"), reply.get("cell_id")) if program else reply.get("value")


def _acquire_body(api, arm, bottle, observed):
    def body(out):
        geom = _geom()[0]
        reading = api.locate(bottle)
        if not _usable(reading):
            return "no_reading"
        out["reading_confidence"] = reading.get("confidence")
        if observed and float(reading.get("confidence") or 0.0) < READ_MIN:
            out["note"] = reading.get("note")
            return "low_confidence"
        xy = [float(reading["pos"][0]), float(reading["pos"][1])]
        out["seen_at"] = [round(v, 4) for v in xy]
        chosen = arm or ("left" if xy[0] < 0.0 else "right")
        out["arm"] = chosen
        quat, x = _grasp_quat(chosen, xy)
        level = np.array([x[0], x[1], 0.0]) / max(1e-9, math.hypot(x[0], x[1]))
        grasp = np.array([xy[0], xy[1], GRASP_TCP_Z]) - GRASP_SHORT_M * level
        back = grasp - APPROACH_BACK_M * level
        legs = out["legs"] = {}
        legs["hover"] = _go_tcp(api, chosen, back + [0.0, 0.0, HOVER_ABOVE_M], quat, "open", SPEED_FREE, tolerance_m=0.01)
        legs["down"] = _go_tcp(api, chosen, back, quat, "open", SPEED_FINE, tolerance_m=0.006)
        legs["in"] = _go_tcp(api, chosen, grasp, quat, "open", SPEED_FINE, tolerance_m=0.004)
        if legs["in"]["blocked"] and legs["in"]["residual_m"] > 0.02:
            _go_tcp(api, chosen, back + [0.0, 0.0, HOVER_ABOVE_M], quat, "open", SPEED_FREE, tolerance_m=0.01)
            return "blocked"
        for _ in range(HOLDS_CLOSE):
            api._hold(5, gripper="closed", arm=chosen)
        closed = _opening(api, chosen)
        out["opening_closed"] = round(closed, 4)
        p, r, _ = _pose(api, chosen)
        out["axis_in_link"] = [round(float(v), 4) for v in r.T @ np.array([0.0, 0.0, 1.0])]  # the bottle stood: world up is its axis
        if observed:  # it still stands: the mouth is above where it was read
            out["mouth_in_link"] = [round(float(v), 4) for v in r.T @ (np.array([xy[0], xy[1], TABLE_Z + BOTTLE_LENGTH_M]) - p)]
        if closed <= HOLDING_MIN:
            for _ in range(HOLDS_OPEN):
                api._hold(5, gripper="open", arm=chosen)
            _go_tcp(api, chosen, back + [0.0, 0.0, HOVER_ABOVE_M], quat, "open", SPEED_FREE, tolerance_m=0.01)
            return "grip_miss"
        hand_before = geom.tool_center({"pos": list(p), "quat": api._state()["eef"][chosen]["quaternion_wxyz"]})
        legs["lift"] = _go_tcp(api, chosen, grasp + [0.0, 0.0, LIFT_M], quat, "closed", SPEED_FINE, tolerance_m=0.004)  # straight up first: drawn back on the table it pivots
        if observed:
            legs["back"] = _go_tcp(api, chosen, grasp + [0.0, 0.0, LIFT_M] - SHIFT_M * level, quat, "closed", SPEED_FINE, tolerance_m=0.004)
        _settle(api, chosen)
        out["opening_lifted"] = round(_opening(api, chosen), 4)
        now = api._state()["eef"][chosen]
        hand_after = geom.tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]})
        rise_hand = float(hand_after[2] - hand_before[2])
        if observed:  # asked both ways: standing where it was, or lifted with the hand; looked for between the two places
            expected = np.asarray(xy) + (np.asarray(hand_after[:2]) - np.asarray(hand_before[:2]))
            middle = 0.5 * (np.asarray(xy) + expected)
            after = api.locate(bottle, near=[float(middle[0]), float(middle[1]), float(reading["pos"][2]) + rise_hand])
        else:
            after = api.locate(bottle)
        if not _usable(after):
            out["follows"] = None
        elif observed:
            moved = math.dist([float(after["pos"][0]), float(after["pos"][1])], xy)
            hand_moved = math.dist(hand_after[:2], hand_before[:2])
            confident = float(after.get("confidence") or 0.0) >= READ_MIN
            lifted = after.get("lifted_m")
            out.update(moved_m=round(moved, 4), hand_moved_m=round(float(hand_moved), 4), hand_rise_m=round(rise_hand, 4), lifted_reading_m=lifted,
                       reading_after_confidence=after.get("confidence"), heights=after.get("heights"))
            # the head camera does not tell lifted from standing a little further off (the two heights scored alike in both perception runs, 0.574/0.573 and
            # 0.673/0.666): whether the reading moved with the hand is the evidence, the height only a note
            if confident and moved >= FOLLOW_MIN * hand_moved:
                out["follows"] = True
            elif confident and moved < STAYED_MAX * hand_moved:
                out["follows"] = False
            else:
                out["follows"] = None  # not seen well enough: tipped in the hand, or hidden
        else:
            rise = float(after["pos"][2]) - float(reading["pos"][2])
            out["bottle_rise_m"], out["hand_rise_m"] = round(rise, 4), round(float(hand_after[2] - hand_before[2]), 4)
            out["follows"] = rise >= FOLLOW_MIN * (hand_after[2] - hand_before[2])
        if out["opening_lifted"] <= HOLDING_MIN or out["follows"] is False:
            return "not_following"
        return "held" if out["follows"] or not observed else "held_unverified"

    return body
