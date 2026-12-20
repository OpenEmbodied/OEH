"""arrange_largest_number's interface for a program (experiments/review-ladder/arrange/README.md): ``place_digit_obs`` carries one digit onto one pad.

A tool a program calls when it chooses to: it does not decide which digit goes where (the caller read the digits from the images and ranked them), when it
runs, or whether the episode is won. It reads ``api.locate`` (the digit and pad locate, oeh_policy.perception.arrange_locate, one observation with the hands
still) and the arms' own state, nothing else: no truth, no task check. It returns what it observed: ``status``, the readings, ``rows``.

What it does, from skillsurface's firm_carry (carry_tall_upright generalised; sortdolls E2 12/12) with what the digits taught (all-tasks/arrange_largest_number.md):

- readings of the digit face up (``digit <v> up``: every digit starts face up, and the outline alone tells the face apart only about 7 times in
  10), the heading taken the half turn nearer what is expected (the start is within 45 degrees of level, by the task's layout rule, and a carry
  levels it): with the value known, the outline gets the position within 2 cm 99.6% of the time and, with the half turn so taken, the heading within
  45 degrees 96.5% (development layouts, SAM3's colours, experiments/review-ladder/arrange/README.md); the half turn alone is wrong 1 time in 5;
- a grip at the digit's mid-height, from straight above, closed fully: across its x axis (its waist) first, across y (its two ends) first for 2 and 8
  and for any digit whose outline the 18 mm pads would touch too little of across x (``_turns``, from the published outline), the hand at the middle
  of the width the pads touch
  (truth-located trial T2: 18 of 18 held on lifting; at 1.7 cm over the bottom, T1, the tool centre was above the digit's top and 11 of 31 held);
  held when the digit went with the hand: lifted clear and moved CHECK_SHIFT_M aside, the head camera no longer reads it where it lay (the check
  on the images), and the opening reads above HELD_OPENING (an aid only: the public opening is each row's rate-limited command, within 0.2 of the
  measured one, so under a closed command it reads 0 on nothing and above 0.05 on something, but is no width; pack line 2b0ce9d8);
- the wrist turns on the way by what brings the digit's x axis to the world's (the check: y within 45 degrees of world y, x of world x but for 0 and 8);
- set down on the pad's top, let go, risen straight up; the arm back where the episode began (``home_eef``) or where the program began;
- read again from the head camera with the arm away: off the pad's centre, heading and face; a second carry from where it lies when it is off by more than
  REPLACE_M, or turned past REPLACE_DEG when the carry itself stopped short at TURN_MAX_DEG (the head's heading read of a digit on its pad alone
  sends no arm: it is not trusted there), once;
- a digit already read on its pad within REPLACE_M and REPLACE_DEG is left alone (``already_placed``) once the nearer hand's wrist camera agrees it is
  level (all but 0 and 8: the head's half turn nearer level reads a digit set down upside down as level; WallX stage 1 set three so); one on its pad
  but turned further (round 1: set down by OpenWAM or eef steps on the right pad, turned past 45 degrees) is picked up there and set down levelled like
  any other.

A digit beyond one arm's reach goes by the handover spot in the middle: one arm sets it down there, the other picks it up.

``set_aside_digit_obs`` carries one digit off the pads onto free table on its own arm's side (ASIDE_SPOTS), so a pad another digit belongs on is free:
a swap is set aside, place, place (WallX stage 1 standard g1: the 3 on the 4's pad).
Constants marked as this task's are the digits' published geometry and the pads' layout rule; the rest are the robot's and the table's.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

TABLE_Z = 0.765  # env_cfg/scene/default.yml
# --- this task's objects (published assets: perception/arrange_glyphs.json, extracted from Rigid/number and Geometry/cube_cushion/1)
GLYPHS = Path(__file__).with_name("perception") / "arrange_glyphs.json"
PAD_TOP_M = 0.005
FACE_SYMMETRIC = (0, 1, 8)  # the locate cannot tell their face from the outline
GRIP_ABOVE_M = 0.0075  # tool centre over the digit's bottom at closing, about mid-height (digits 14.9-16.6 mm; T2 18/18 held, T1 at 0.017 11/31)
SHALLOW_BLOCK_M = 0.007  # a grasp descent stopped no more than this over its target, straight above it, closes there: a finger rests on a pad
SHALLOW_XY_M = 0.006  # and no farther than this beside it (3 mm until round 8: the right hand over a 1 at the hand-over spot stopped 3 mm high and
# 3.2 mm beside, the grip along the 1's length was given up, and the grip across its width let the 1 tip over at the release: precheck 6)
                         # (5 mm; open, the fingers reach about 6 cm from the hand's centre). Round 6 debug point b: the 2 lay 3 cm in front of its pad,
                         # and the y grip toward the pad stopped 4.3-4.4 mm high in 10 of 10 trials (277 other descents: none blocked); a finger on
                         # a digit's top stops 8 mm or more higher
GRIP_TURNS = (0.0, 90.0)  # fingers' line from the digit's x axis: across x first, then across y
Y_FIRST = (2, 8)  # across y first for these (T2: held across y; 8 slipped out of an x grip in T1)
PAD_HALF_M = 0.0092  # the fingertip pads are 18.4 mm across (X5A link7.STL, inner-most face z -10.4..8.0 mm); they touch the outline only within this of
                     # the hand's centre, across the line they close along
CONTACT_TOL_M = 0.0005
CONTACT_MIN_MM = 2.0  # a pad touching less of the outline than this (both sides, and the two sides overlapping across) touches a slanted stroke at the
                      # pad's edge: the digit turns in the closing fingers until a face lies flat (debug and verify points: 7 across x turned 28 degrees
                      # median, 19 of 24 over 15, and was pushed 6 mm median along the fingers' line as they opened; 1 and 3 across x tipped and swung);
                      # such a digit is gripped across y first
# --- the robot
REACH_X = {"left": (-0.60, 0.03), "right": (-0.03, 0.60)}  # carried across at the carry height (debug and verify points, 5 commits): the right hand
                                                         # reached x -0.037 and was blocked from -0.041, the left reached 0.009 and was blocked from
                                                         # 0.036; a blocked hand then failed to rise or park, and one release flung the digit 1.3 m
HANDOVER_XY = (0.0, -0.19)
HANDOVER_SHIFTS_M = ((0.0, 0.0), (0.0, -0.04), (0.04, -0.04), (-0.04, -0.04), (0.0, -0.08))
HELD_OPENING = 0.05  # under a closed command: 0 on nothing or after a slip, above this on something (the rate-limited command, not a width)
CHECK_SHIFT_M = 0.06  # the hand moves this far aside, lifted clear, before the head camera looks where the digit lay
STAYED_M = 0.015  # read within this of where it lay: it stayed
RECHECK_UP_M = 0.06  # read as stayed while the opening reads something held: lifted this much higher and read once more. Round 4 random g2: the 5
                     # lifted 5 cm and moved 6 cm aside (opening 0.66) was read 0.8 cm from where it lay; the hand let go and dropped it 5 cm off its pad
FIND_M = 0.10  # a caller's near judged from an image: digit shapes this far from it are tried, nearest first
SPEED_FREE, SPEED_CARRY, SPEED_FINE = 0.016, 0.016, 0.008  # m a row; the chain's own limit is .016
LIFT_M = 0.03
CLEAR_M = 0.05  # the digit's bottom over the table in the carry: over the other digits (at most 1.7 cm) and the pads
HOVER_M = 0.04
TOUCH_M = 0.002
TOP_Z = 1.01
SETTLE_M, SETTLE_RAD = 0.0005, 0.003
SETTLE_HOLDS = 3
HOLDS = 2  # holds of 5 rows, closing
HOLDS_OPEN = 1  # holds of 5 rows, letting go (round 2: grip holds were 450 of 4410 program rows)
HOME_TRIES = 3
HOME_TOL_M = 0.02
STILL_M, STILL_RAD = 0.002, 0.01
BLOCKED_AFTER = 2
TWIST_DEG = 15.0  # read in the fingers turned further than this from the reading before the grip: levelled by the in-hand reading (debug points: 7 turned
                  # 10-37 degrees in the fingers, and the turn after set-down followed it within 11 degrees; other digits 0-13, read noise about 6)
WRIST_UP_M = 0.06  # over the hover, the hand's wrist camera reads the digit's half turn: round-5 calibration (156 frames, colour from the head's
                   # first look) right 66/66 for 1-7 and 9 from here, 64/65 at the hover itself (the fingers hide part of it); the head
                   # camera's fit was half a turn wrong 12 times in 93 and cannot see a digit OpenWAM turned over (round-5 debug point b: 0/5)
WRIST_NEAR_M = 0.02  # the wrist read's place is used when within this of the head read's
LINE_DIFFER_DEG = 40.0  # the wrist's heading this far from the head's as lines (not a half turn): the surer of the two is taken. In 320 first picks of
# the scripted rounds the two differed so twice, the head the unsure one (0.07, 0.08 against 0.65) and the wrist right; round-8 precheck random g2
# row 179, a 6 lying on a pad: the wrist 112 degrees at 0.23, the head 27 at 0.83, truly 9
WRIST_YAW_CONF = 0.2  # a wrist read under this confidence keeps its heading but takes the half turn nearer the head's (round-5 no-row-limit batch,
                      # offline against the truth: of 87 first-grip wrist reads one was half a turn wrong, a 1 read at 0.002 (set down at -158);
                      # the rest read 0.331 or more and right; on the pads both half-turn misses read 0.009 and 0.041)
HALF_SYMMETRIC = (0, 8)  # the same either way round: the check does not score their heading, and the wrist reads cannot tell (margin about 0)
FIT_HEADING_DEG = (60.0, 120.0)  # the fit's own heading this far from the expected one: kept, not the half turn nearer it (rounds 3-4, 93 readings
                                 # against the replayed truth: near 0 is half a turn wrong 3 times, all one 5 read at -93 (true -89); this band 0)
TURN_MAX_DEG = 120.0  # the wrist turns a carried digit at most this far (it would go round too far): one turned further is set down turned by
                     # this much, and the after-check's second carry levels the rest (a 2 OpenWAM left at -165 lands at -45, then level)
# --- the check after placing
REPLACE_M = 0.012  # the check allows 2 cm; the second carry starts here
REPLACE_DEG = 40.0  # the check allows 45 degrees; read heading error p90 10, and of 68 reads of digits truly within 20 degrees 7 read over 30
                    # and 4 over 40 (rounds 3-4): each such read sent a level digit round a second carry (round 4 random g2: then dropped)
REPLACES = 1
# a digit read on its pad within REPLACE_M but turned past REPLACE_DEG is carried again only when its carry stopped short at TURN_MAX_DEG: round-5
# rows 0-3000, offline against the truth: 185 head reads of digits on their pads, 18 read over 40 degrees, all of digits truly within 6 (fits
# 0.55-0.70); none truly over 20. Each sent a level digit round a second carry (random g2: the 5 set down at 52.7). A wrist look first (f719668c3)
# read nothing 4 times in 5, and once, over the middle pad, the left arm turned over on its way home and stayed 0.3 m off (random g2, row 712)
SKILL_ROWS = 700  # rows per call with no episode row limit (guard cap 3000). At 400 (340 usable) round-5 rows 0-3000, 30 trials: the 93
                  # placing calls used at most 335; 7 ran out at 339-399, all handovers across the middle (a blocked grip, a regrasp,
                  # a wrist read at the handover point), and 2 lost the trial (B' regression: standard g2's 2, random g1's 1)
CELL_ROWS = 400  # a model cell's default per call: review.rescue_cell_rows is at most 400, and the episode's remaining rows cap it anyway
FACE_CONF = 0.6  # a wrist face read under this is looked at once more, centred on where that read put the digit; still under it: face_unknown
                 # (11-05 probe and rerun: right 9/9; eight read 0.67-1.0, one 0.37 with a weak outline fit, at random g0 row 428)
LOOK_ALIKE = {1: 7, 7: 1, 6: 9, 9: 6}  # values a reader confuses in the head image (round 5: GPT read random g2's 1 as 7 in 4 fresh reads of 4)
OUTLINE_APART = (1, 7)  # their outlines differ (face-up overlap 0.71 at best); 6 and 9 are one outline turned half round (0.96): no fit tells them
HEAD_MARGIN = 0.06  # check_values_obs, head image: the look-alike fitting this much better (IoU) than the value read, or fitting where it fits
                    # nothing, makes a 6 or 9 pending. 11-05 row-0 calibration, five dev layouts (21 digits): at true 6s and 9s the look-alike
                    # fitted -0.011 to +0.002 against the true value; at true 7s the 1 fitted 0.05 and 0.053 better, at true 1s the 7 fitted
                    # nothing, so the head image does not tell 1 from 7 and every 1 or 7 read gets the wrist look
WRIST_MARGIN = 0.05  # the wrist look: one outline fitting this much better settles a 1 or 7. Same calibration, the hand still over each digit:
                     # the true value fitted 0.056 and 0.118 better than the 1 at true 7s, 0.217 and 0.263 better than the 7 at true 1s;
                     # random g2's 1 (validation only): 1 fitted 0.581, 7 nothing
MISSING_M = 0.04  # check_values_obs: a digit shape in the head image farther than this from every read is one the reads missed
VALUE_ROWS = 300  # check_values_obs: a wrist look over each pending 1 or 7 (about 40 rows there and still) and the hand home after (about 40)
CLEAR_X_M = 0.45  # clear_view_obs: each hand's wrist goes this far out in x (home 0.30), at its height and heading. At home the fingers stand
# about 15 cm over the table between the head camera and the near corners of the digits' area: round-6 hold-out standard g2 l26 read a 6
# half behind the right fingers as a 0, random g0 l3 a 4 under the right fingertip not at all; from 0.45 out the hand's shadow on the table
# (seen from the head camera) starts beyond x = 0.46, outside every digit seen in 21 layouts (|x| <= 0.40)
CLEAR_ROWS = 160  # clear_view_obs: about 10 cm each hand at 1.6 cm a row, plus settling
FACE_ROWS = 180  # read_face_obs: over the digit, a still look and parked beside (22-54 rows in the 11-05 probe), plus a hiding hand sent home
                 # first (41-56 rows) and HOME_RESERVE_ROWS held back
PARK_SIDE_M = 0.12  # home=False: the arm waits this far outward of the pad (toward its own side), at its home height, out of the way
PARK_BACK_M = 0.04  # and this far nearer the robot; a return home and the way back out cost about 40 rows a digit (round 2: 145 a digit)
HOME_RESERVE_ROWS = 60  # held back so the arms go home when the rest run out (round 1 random g2: rows ran out mid re-grip and the arm stayed low
                        # and turned; neither OpenWAM nor home brought it back)
LEVEL_SEEN_M = 0.005  # a digit the wrist found level is not looked at again while read within this of where it was (the hands still since)
# --- set_aside_digit_obs
HAND_OPEN = 0.9  # a gripper command under this is not open: the hand may hold a digit (the robot policy carries at about 0.3; an open hand reads 0.98-1.0)
ALL_TRIES = 2  # arrange_all_obs: a digit its first call did not place gets one more call after the others
ALL_ASIDE_M = 0.055  # arrange_all_obs: another digit read this near a pad's centre lies where the carried one is to land: set aside first
OFF_PAD_M = 0.015  # arrange_all_obs, the last look: a digit read farther than this from its pad's centre is carried again (the check allows 2 cm)
VERIFY_ROWS = 160  # arrange_all_obs, the last look: the hands clear and one still reading per pad
PAD_READ_TRIES = 3  # arrange_all_obs asks for the pad row up to this many times before it gives up
LOOK_CONF = 0.4  # the last look: a read's confidence under this does not send a digit round again for its place
LOOK_TURN_DEG, LOOK_TURN_CONF = 50.0, 0.6  # nor one under this for its heading, read turned more than LOOK_TURN_DEG (not 0 or 8)
LOOK_M, LOOK_OTHER_M = 0.06, 0.03  # the last look: a digit shape this far from its pad's centre is still read as that pad's (round 6: a 7 knocked 5.4 cm),
# unless it lies this near another pad's centre (the pads are 8.5 cm apart: that is the neighbour's digit)
ASIDE_SPOTS = tuple((x, y) for y in (-0.20, -0.26) for x in (-0.34, -0.26, -0.18, -0.10, 0.10, 0.18, 0.26, 0.34))  # the table in front of the pads'
                                                                                                                # row, where digits start
ASIDE_PAD_M = 0.07  # from every pad's centre: off the pad (8 cm across) by more than the check's 2 cm
ASIDE_DIGIT_M = 0.06  # from every other digit read: room for the open fingers on either side


class _Stop(Exception):
    """The interface stops here; the text is the status."""


def _halves():
    data = json.loads(GLYPHS.read_text(encoding="utf-8"))
    return {int(v): 0.5 * (e["z"][1] - e["z"][0]) for v, e in data["digits"].items()}


HALF = _halves()


def _centroids():
    data = json.loads(GLYPHS.read_text(encoding="utf-8"))
    return {int(v): tuple(float(c) for c in e["centroid"]) for v, e in data["digits"].items()}


CENTROID = _centroids()  # the glyph's area centre in the digit's frame (x, y) (debug points: 1, centred 2.8 mm off its origin, tipped over sideways
                         # as the first finger touched; 7, 4.4 mm off, turned in the fingers)


def _outline(e, step=0.0002):
    pts = []
    for part in e["parts"]:
        poly = np.asarray(part["outer"], dtype=float)
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            n = max(1, int(np.linalg.norm(b - a) / step))
            pts += [a + (b - a) * k / n for k in range(n)]
    return np.asarray(pts)


def _grip(points, centre, turn):
    """Two flat pads closing along ``turn`` (degrees from the digit's x axis), the hand across at the area centre: how much outline each pad
    touches (mm; the less of the two sides, and their overlap across), and the hand's point in the digit's frame, along the closing line at the
    middle of the width the pads touch, so both pads reach the digit together."""
    a = math.radians(turn)
    u, w = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    across = float(centre @ w)
    pu, pv = points @ u, points @ w
    band = np.abs(pv - across) <= PAD_HALF_M
    pu, pv = pu[band], pv[band]
    hi, lo = pv[pu >= pu.max() - CONTACT_TOL_M], pv[pu <= pu.min() + CONTACT_TOL_M]
    contact = min(hi.max() - hi.min(), lo.max() - lo.min(), min(hi.max(), lo.max()) - max(hi.min(), lo.min()))
    point = u * 0.5 * (pu.max() + pu.min()) + w * across
    return round(float(contact) * 1000, 1), (float(point[0]), float(point[1]))


def _grips():
    data = json.loads(GLYPHS.read_text(encoding="utf-8"))
    out = {}
    for v, e in data["digits"].items():
        points, centre = _outline(e), np.asarray(e["centroid"], dtype=float)
        out[int(v)] = {turn: _grip(points, centre, turn) for turn in GRIP_TURNS}
    return out


GRIPS = _grips()  # {value: {turn: (contact mm, hand point in the digit's frame)}}


def _turns(value):
    """Across x first, unless the pads would touch too little of the outline that way (or the digit is one of Y_FIRST)."""
    grips = GRIPS.get(value)
    if value in Y_FIRST or (grips is not None and grips[GRIP_TURNS[0]][0] < CONTACT_MIN_MM <= grips[GRIP_TURNS[1]][0]):
        return GRIP_TURNS[::-1]
    return GRIP_TURNS


def _centre(value, xy, yaw_deg, turn=0.0):
    """Where the hand closes (grip ``turn``) on a digit whose origin is at ``xy``, turned ``yaw_deg``."""
    grip = (GRIPS.get(value) or {}).get(turn)
    cx, cy = grip[1] if grip is not None else CENTROID.get(value, (0.0, 0.0))
    a = math.radians(yaw_deg)
    return float(xy[0]) + cx * math.cos(a) - cy * math.sin(a), float(xy[1]) + cx * math.sin(a) + cy * math.cos(a)


def _geom():
    from .rescue_skills import geom
    return geom


def _tool(yaw_deg):
    """Pointing straight down, the fingers' line ``yaw_deg`` from the world's x axis."""
    geom = _geom()
    home = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
    a = math.radians(-90.0)
    quat = geom.unit(geom.quat_mul((math.cos(a / 2), math.sin(a / 2), 0.0, 0.0), home))
    z = math.radians(yaw_deg)
    return geom.unit(geom.quat_mul((math.cos(z / 2), 0.0, 0.0, math.sin(z / 2)), quat))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _line(deg):
    """The angle between two undirected lines whose headings differ by ``deg``: 0 to 90."""
    turn = abs(_wrap(deg))
    return min(turn, 180.0 - turn)


def _fold(deg):
    """The fingers' line is the same every half turn: the same line within a quarter turn of straight."""
    deg = _wrap(deg)
    return deg - 180.0 if deg > 90.0 else deg + 180.0 if deg <= -90.0 else deg


def _settle(api, arm):
    from .rescue_skills import SkillBlocked
    still = getattr(api, "_arrange_still", None)
    if still is None:
        still = api._arrange_still = {}
    now = api._state()["eef"][arm]
    last = still.get(arm)
    if last is not None and math.dist(last["position"], now["position"]) < SETTLE_M and _angle(last["quaternion_wxyz"], now["quaternion_wxyz"]) < SETTLE_RAD:
        return  # not moved since it last stood still (round 2: settling both arms at every reading took 606 of 4410 program rows)
    for _ in range(SETTLE_HOLDS):
        was, used = api._state()["eef"][arm], api._skill_used
        api._hold(2)
        if api._skill_used == used:
            raise SkillBlocked("a hold ran no rows")
        now = api._state()["eef"][arm]
        if math.dist(was["position"], now["position"]) < SETTLE_M and _angle(was["quaternion_wxyz"], now["quaternion_wxyz"]) < SETTLE_RAD:
            still[arm] = {"position": list(now["position"]), "quaternion_wxyz": list(now["quaternion_wxyz"])}
            return


def _angle(a, b):
    from .rescue_skills import angle_between
    return angle_between(a, b)


def _go(api, arm, tcp, quat, gripper, speed, tolerance_m=0.003, max_primitives=40):
    """Toward a tool centre target at ``speed`` m a row, each primitive from the measured pose: reached, residual, blocked."""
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


def _home(api, arm, log):
    """Up where it is, then to where the episode began (``home_eef``), else where this program began. Rounds 3-4: a typical home
    took 41-56 rows; turning and travelling at once overshot it in random g2 round 4 (the left arm swung 12 cm past home to the far-left edge, its wrist jumped 45-49 degrees
    between two primitives and then crawled back at under 1 degree a row: 209 rows).
    review.rescue_skills.arrange_home_wrist false (the state says so): the tool centre goes there with the wrist still pointing down,
    and only if that is not reached does the wrist turn back as well (the task counts the digits and open grippers, not the arms' pose;
    WallX, which takes over after most programs, has not been seen starting from that pose)."""
    state = api._state()
    start = (state.get("home_eef") or state["initial_eef"])[arm]
    tcp = _geom().tool_center({"pos": start["position"], "quat": start["quaternion_wxyz"]})
    now = api._tcp(arm)
    held = state["eef"][arm]["quaternion_wxyz"]
    up = [now[0], now[1], max(now[2], tcp[2])]
    _go(api, arm, up, held, "open", SPEED_FREE)
    out = None
    if state.get("arrange_home_wrist", True) is False:
        out = _go(api, arm, tcp, held, "open", SPEED_FREE, tolerance_m=HOME_TOL_M)
        if out["reached"]:
            log.append({"home": arm, "wrist": "kept", **out})
            return
    for _ in range(HOME_TRIES):
        out = _go(api, arm, tcp, start["quaternion_wxyz"], "open", SPEED_FREE, tolerance_m=HOME_TOL_M)
        if out["reached"]:
            break
    log.append({"home": arm, **out})


def _still_read(api, label, near, log):
    """One reading with every hand still."""
    for arm in REACH_X:
        _settle(api, arm)
    reading = api.locate(label, near=None if near is None else [float(near[0]), float(near[1]), TABLE_Z])
    entry = {"read": label, "near": None if near is None else [round(float(v), 4) for v in near[:2]]}
    if reading is not None:
        entry.update(pos=[round(float(v), 4) for v in reading["pos"]], yaw=[(s or {}).get("deg") for s in reading.get("yaw") or []],
                     confidence=reading.get("confidence"), face_up=reading.get("face_up"), note=reading.get("note"))
    log.append(entry)
    return reading


def _away(api, arm):
    """How far the arm's tool centre is from where the episode began."""
    state = api._state()
    start = (state.get("home_eef") or state["initial_eef"])[arm]
    tcp = _geom().tool_center({"pos": start["position"], "quat": start["quaternion_wxyz"]})
    return math.dist([float(v) for v in api._tcp(arm)], [float(v) for v in tcp])


def _clear_read(api, label, near, log):
    """_still_read; when it reads nothing while an arm waits away from home (parked beside a pad), that arm is sent home and it reads once more.
    A parked hand is about 25 cm below and 30 cm in front of the head camera, so it hides a patch of the table about 9 cm across: round 3's
    observation-only pass lost a digit still to carry (random g1) and two just set on their pads (random g2) that way; truth readings never saw it."""
    reading = _still_read(api, label, near, log)
    if reading is not None:
        return reading
    parked = [arm for arm in REACH_X if _away(api, arm) > 2 * HOME_TOL_M]
    if near is not None:  # the hand nearer the place first, the other only if the place is still not read (round 4's observation-only
        # random g0: both went home before each of two digits, about 40 rows each, and the last digit ran out of rows)
        parked.sort(key=lambda arm: math.dist([float(v) for v in api._tcp(arm)[:2]], [float(v) for v in near[:2]]))
    for arm in parked:
        _home(api, arm, log)
        log.append({"cleared": [arm]})
        reading = _still_read(api, label, near, log)
        if reading is not None:
            return reading
    return None


def _find(api, value, near, log):
    """The digit read at ``near``; else, since a place judged from an image was 5 cm off in round 1 (random g0), each digit shape
    api.locate('digits') reads within FIND_M of ``near``, nearest first, read again at its own place."""
    reading = _clear_read(api, f"digit {value} up", near, log)
    if reading is not None or near is None:
        return reading
    shapes = (api.locate("digits") or {}).get("items") or []
    places = sorted((i["pos"][:2] for i in shapes if i.get("pos") and math.dist(i["pos"][:2], near[:2]) <= FIND_M),
                    key=lambda xy: math.dist(xy, near[:2]))
    log.append({"read": "digits", "near": [round(float(v), 4) for v in near[:2]], "shapes_within": len(places)})
    for xy in places:
        reading = _still_read(api, f"digit {value} up", xy, log)
        if reading is not None:
            return reading
    return None


def _score(reading):
    return max((float(e.get("score") or 0.0) for e in (reading or {}).get("yaw") or []), default=0.0)


def _yaw(reading, expect=0.0):
    """The heading of the reading's two (a half turn apart) nearer ``expect``: the outline of a 20-pixel digit often fits the other way round.
    The fit's own when it lies about square to ``expect`` (FIT_HEADING_DEG): there nearness says nothing and the fit is the better guess."""
    yaw = [float(s["deg"]) for s in reading.get("yaw") or [] if s and s.get("deg") is not None]
    if not yaw:
        return None
    fit = _wrap(yaw[0])
    if FIT_HEADING_DEG[0] <= abs(_wrap(fit - expect)) <= FIT_HEADING_DEG[1]:
        return fit
    return min((fit, _wrap(fit + 180.0)), key=lambda d: abs(_wrap(d - expect)))


def _wrist_read(api, arm, value, xy, log, face=False, expect=None):
    """The digit under ``arm`` read by that hand's wrist camera (the hand still, WRIST_UP_M over the hover): its own heading (the fit's, not
    the half turn nearer 0) and place, or None when nothing is read there. ``face``: both faces are fitted first, and a digit read face down
    at FACE_CONF or more stops the skill before the grip, the hand parked beside (status face_down: the program flips it, then places it).
    The wrist look costs no extra travel here: the hand is over the digit for the grip anyway (a separate read_face_obs: 55-95 rows).
    ``expect``: the head's heading; a read under WRIST_YAW_CONF takes the half turn nearer it (``weak``)."""
    _settle(api, arm)
    if face and value not in FACE_SYMMETRIC:
        both = api.locate(f"digit {value}", cameras=[f"cam_{arm}_wrist"], near=[float(xy[0]), float(xy[1]), TABLE_Z])
        if both is not None:
            confidence = float(both.get("confidence") or 0.0)
            log.append({"wrist_face": value, "arm": arm, "face_up": both.get("face_up"), "confidence": both.get("confidence"), "note": both.get("note")})
            if both.get("face_up") is False and confidence >= FACE_CONF:
                _park(api, arm, xy, log)
                raise _Stop("face_down")
    reading = api.locate(f"digit {value} up", cameras=[f"cam_{arm}_wrist"], near=[float(xy[0]), float(xy[1]), TABLE_Z])
    yaw = [float(s["deg"]) for s in (reading or {}).get("yaw") or [] if s and s.get("deg") is not None]
    entry = {"wrist_read": value, "arm": arm}
    if reading is None or not yaw:
        log.append(entry)
        return None
    pos = [float(v) for v in reading["pos"][:2]]
    confidence = float(reading.get("confidence") or 0.0)
    fit = _wrap(yaw[0])
    weak = expect is not None and confidence < WRIST_YAW_CONF
    if weak:
        fit = min((fit, _wrap(fit + 180.0)), key=lambda d: abs(_wrap(d - expect)))
    out = {"yaw": fit, "xy": pos, "off_m": math.dist(pos, [float(v) for v in xy[:2]]), "confidence": confidence, "weak": weak}
    entry.update(yaw=round(out["yaw"], 1), pos=[round(v, 4) for v in pos], off_m=round(out["off_m"], 4), confidence=reading.get("confidence"),
                 note=reading.get("note"), **({"weak_kept_half_turn_of": round(_wrap(yaw[0]), 1)} if weak and abs(_wrap(fit - yaw[0])) > 90 else {}))
    log.append(entry)
    return out


def _wrist_turn(api, value, reading, log, face=False):
    """How far from level the nearer hand's wrist camera reads a digit the head reads level on its pad (the hand WRIST_UP_M over the hover), or None when
    that camera reads nothing there, and the hand that looked. The hand goes home and settles unless the digit is turned: then it stays over it for the carry (rows: two carries and
    this look fit one call only so). One found level is not looked at again while read within LEVEL_SEEN_M of that place."""
    x, y, z = (float(v) for v in reading["pos"][:3])
    seen = getattr(api, "_arrange_level_seen", {})
    if value in seen and math.dist(seen[value], (x, y)) <= LEVEL_SEEN_M:
        return 0.0, None
    arm = min((a for a in REACH_X if REACH_X[a][0] <= x <= REACH_X[a][1]), key=lambda a: abs(x - (0.3 if a == "right" else -0.3)), default=None)
    if arm is None:
        return None, None
    _go(api, arm, [x, y, z + HALF[value] + HOVER_M + WRIST_UP_M], _tool(0.0), "open", SPEED_FREE)
    close = _wrist_read(api, arm, value, (x, y), log, face=face)
    turn = None if close is None else abs(_wrap(close["yaw"]))
    if turn is None or turn <= REPLACE_DEG:
        _home(api, arm, log)
        _settle(api, arm)
    if turn is not None and turn <= REPLACE_DEG:
        api._arrange_level_seen = {**seen, value: (x, y)}
    return turn, arm


def _arms_for(start_x, goal_x):
    """The arm that reaches both, the nearer base first; else the one for the start and the one for the goal, by way of the handover."""
    reach = lambda arm, x: REACH_X[arm][0] <= x <= REACH_X[arm][1]
    both = [arm for arm in ("right", "left") if reach(arm, start_x) and reach(arm, goal_x)]
    if both:
        return [min(both, key=lambda arm: abs(start_x - (0.3 if arm == "right" else -0.3)))]
    first = next((arm for arm in ("right", "left") if reach(arm, start_x)), None)
    second = next((arm for arm in ("right", "left") if reach(arm, goal_x)), None)
    return None if first is None or second is None else [first, second]


def _pick(api, arm, value, near, toward, log, reading=None, face=False, level_known=False):
    """Hand above the digit, down, closed, lifted clear and moved aside toward ``toward``; across x first (y first for Y_FIRST). Held when the head camera no
    longer reads the digit where it lay and the opening reads something in the fingers. What held, and where the digit was read. ``reading``: the
    first grip's, when this hand is over the digit already and hides it from the head camera (_wrist_turn)."""
    for turn in _turns(value):
        reading = reading or _find(api, value, near, log)
        if reading is None:
            raise _Stop("not_located")
        x, y, z = (float(v) for v in reading["pos"][:3])
        near = (x, y)
        bottom = z - HALF[value]
        object_yaw = _yaw(reading) or 0.0
        fingers = _fold(object_yaw + turn)
        quat = _tool(fingers)
        hover = bottom + 2 * HALF[value] + HOVER_M
        down = bottom + GRIP_ABOVE_M
        gx, gy = _centre(value, (x, y), object_yaw, turn)
        close = None
        if value not in HALF_SYMMETRIC:
            _go(api, arm, [gx, gy, hover + WRIST_UP_M], quat, "open", SPEED_FREE)
            close = _wrist_read(api, arm, value, (x, y), log, face=face, expect=object_yaw)
            if close is not None and _line(close["yaw"] - object_yaw) > LINE_DIFFER_DEG and close["confidence"] < float(reading.get("confidence") or 0.0):
                # the wrist's line and the head's far apart, and the wrist the less sure: the head's reading stands (a 6 WallX had set on a pad:
                # head 27 degrees at 0.83, truly 9; wrist 112 at 0.23, and the digit was set down 103 degrees round)
                log.append({"wrist_line_not_taken": value, "wrist": round(close["yaw"], 1), "head": round(object_yaw, 1),
                            "confidence": [round(close["confidence"], 3), reading.get("confidence")]})
                close = None
            if close is not None:
                object_yaw = close["yaw"]
                if close["off_m"] <= WRIST_NEAR_M:
                    x, y = close["xy"]
                    near = (x, y)
                fingers = _fold(object_yaw + turn)
                quat = _tool(fingers)
                gx, gy = _centre(value, (x, y), object_yaw, turn)
        if level_known and close is None and abs(object_yaw) > 1e-6:
            # set level by this call's carry just before and not read by the wrist now: level it is. The head's heading of a digit on a pad
            # is often far off (round-8 precheck 3, random g2 row 179: a 3 truly at -1 read at 105, confidence 0.2, and set down 114 round)
            log.append({"level_known": value, "head_heading_not_taken": round(object_yaw, 1)})
            object_yaw = 0.0
            fingers = _fold(object_yaw + turn)
            quat = _tool(fingers)
            gx, gy = _centre(value, (x, y), object_yaw, turn)
        approach = _go(api, arm, [gx, gy, hover], quat, "open", SPEED_FREE)
        lower = _go(api, arm, [gx, gy, down], quat, "open", SPEED_FINE, tolerance_m=0.002)
        entry = {"pick": value, "arm": arm, "turn": turn, "fingers_deg": round(fingers, 1), "grip_xy": [round(gx, 4), round(gy, 4)], "approach": approach,
                 "down": lower}
        log.append(entry)
        grip_above = GRIP_ABOVE_M
        if lower["blocked"]:
            here = _tcp_now(api, arm)
            high = here[2] - down
            if not (0.0 <= high <= SHALLOW_BLOCK_M and math.dist(here[:2], (gx, gy)) <= SHALLOW_XY_M):
                _go(api, arm, [gx, gy, hover], quat, "open", SPEED_FREE)
                continue
            grip_above += high
            entry["closed_high_m"] = round(high, 4)
        for _ in range(HOLDS):
            api._hold(5, gripper="closed", arm=arm)
        closed = _opening(api, arm)
        _go(api, arm, [gx, gy, down + LIFT_M], quat, "closed", SPEED_FINE)
        lifted = down + max(LIFT_M, CLEAR_M)
        _go(api, arm, [gx, gy, lifted], quat, "closed", SPEED_FINE)
        aside = np.asarray(toward[:2], dtype=float) - (x, y)
        aside = aside / np.linalg.norm(aside) if np.linalg.norm(aside) > 1e-6 else np.array([0.0, 1.0])
        _go(api, arm, [gx + CHECK_SHIFT_M * aside[0], gy + CHECK_SHIFT_M * aside[1], lifted], quat, "closed", SPEED_FINE)
        opening = _opening(api, arm)
        left_behind = _still_read(api, f"digit {value} up", (x, y), log)
        stayed = left_behind is not None and math.dist([float(v) for v in left_behind["pos"][:2]], (x, y)) <= STAYED_M
        if stayed and opening > HELD_OPENING:  # the two disagree: the head camera may be reading the digit in the fingers (RECHECK_UP_M)
            higher = min(TOP_Z, lifted + RECHECK_UP_M)
            _go(api, arm, [gx + CHECK_SHIFT_M * aside[0], gy + CHECK_SHIFT_M * aside[1], higher], quat, "closed", SPEED_FINE)
            opening = _opening(api, arm)
            left_behind = _still_read(api, f"digit {value} up", (x, y), log)
            stayed = left_behind is not None and math.dist([float(v) for v in left_behind["pos"][:2]], (x, y)) <= STAYED_M
            entry["rechecked"] = {"stayed": stayed, "opening": round(opening, 4)}
        entry.update(opening_closed=round(closed, 4), opening_aside=round(opening, 4), stayed=stayed)
        if not stayed and opening > HELD_OPENING:
            in_hand = None if left_behind is None else _yaw(left_behind, expect=object_yaw)
            entry["in_hand_yaw"] = None if in_hand is None else round(in_hand, 1)
            return {"value": value, "xy": [x, y], "bottom": bottom, "opening": opening, "object_yaw": object_yaw, "fingers": fingers, "turn": turn,
                    "reading": reading, "in_hand_yaw": in_hand, "grip_above": grip_above}
        here = _tcp_now(api, arm)
        _go(api, arm, [here[0], here[1], max(here[2], hover)], quat, "closed", SPEED_FREE)
        for _ in range(HOLDS_OPEN):
            api._hold(5, gripper="open", arm=arm)
        _home(api, arm, log)  # out of the camera's way before the next reading
        # moved but not held: knocked; looked for within FIND_M of where it lay (_find), never by value alone over the table: the head camera's
        # outlines do not tell 8/9/5/6 or 7/1 apart (round 3's observation-only pass), so a reading by value alone often lands on another digit
        near, reading = (x, y), None
    raise _Stop("grip_miss")


def _tcp_now(api, arm):
    return [float(v) for v in api._tcp(arm)]


def _carry(api, arm, held, goal, surface_z, log):
    """Up, across with the wrist turning the digit level, down onto the surface. Stops if the opening reads nothing in the fingers (an aid; the
    reading after placing is the check)."""
    yaw, by = held["object_yaw"], "before_grip"
    in_hand = held.get("in_hand_yaw")
    if in_hand is not None and abs(_wrap(in_hand - yaw)) > TWIST_DEG:  # turned in the fingers: level what is held
        yaw, by = in_hand, "in_hand"
    level = abs(yaw) <= TURN_MAX_DEG
    step = yaw if level else math.copysign(TURN_MAX_DEG, yaw)  # turned over: as far as the wrist goes, the rest by the second carry (REPLACES)
    placed = held["fingers"] - step
    held_quat, quat = _tool(held["fingers"]), _tool(placed)
    hand = _centre(held.get("value"), goal, yaw - step, held.get("turn", 0.0))  # the hand where it closed on the digit; the origin onto the goal
    start = api._tcp(arm)
    grip_above = held.get("grip_above", GRIP_ABOVE_M)  # where the fingers closed over the digit's bottom
    z = min(TOP_Z, surface_z + CLEAR_M + grip_above)
    up = _go(api, arm, [start[0], start[1], z], held_quat, "closed", SPEED_CARRY)
    across = _go(api, arm, [hand[0], hand[1], z], quat, "closed", SPEED_CARRY)
    _settle(api, arm)
    now = _opening(api, arm)
    entry = {"carry": [round(float(v), 4) for v in goal], "hand": [round(float(v), 4) for v in hand], "z": round(z, 3), "levelled": level, "levelled_by": by, "turned_deg": round(-step, 1),
             "fingers_placed": round(placed, 1), "up": up, "across": across, "opening_across": round(now, 4)}
    log.append(entry)
    if now <= HELD_OPENING:
        entry["slipped"] = True
        for _ in range(HOLDS_OPEN):
            api._hold(5, gripper="open", arm=arm)
        return None
    touch = surface_z + TOUCH_M + grip_above
    entry["down"] = _go(api, arm, [hand[0], hand[1], touch], quat, "closed", SPEED_FINE, tolerance_m=0.002)
    _settle(api, arm)
    for _ in range(HOLDS_OPEN):
        api._hold(5, gripper="open", arm=arm)
    entry["opening_released"] = round(_opening(api, arm), 4)
    entry["rise"] = _go(api, arm, [hand[0], hand[1], touch + HOVER_M], quat, "open", SPEED_FINE)
    return placed


def _park(api, arm, goal, log):
    """Out of the way beside ``goal``: PARK_SIDE_M toward the arm's own side, PARK_BACK_M nearer the robot, at the home height, the wrist as it is."""
    state = api._state()
    start = (state.get("home_eef") or state["initial_eef"])[arm]
    home = _geom().tool_center({"pos": start["position"], "quat": start["quaternion_wxyz"]})
    side = 1.0 if arm == "right" else -1.0
    x = min(max(goal[0] + side * PARK_SIDE_M, REACH_X[arm][0]), REACH_X[arm][1])
    out = _go(api, arm, [x, goal[1] - PARK_BACK_M, home[2]], state["eef"][arm]["quaternion_wxyz"], "open", SPEED_FREE, tolerance_m=HOME_TOL_M)
    log.append({"park": arm, **out})


def _trip(api, arm, value, near, goal, surface_z, log, home=True, reading=None, face=False, level_known=False):
    """One arm: picked, carried, set down, let go, both arms home (or this one parked beside, home=False), the digit read where it was set down;
    else anywhere (dropped on the way). ``reading``: as _pick's."""
    held = _pick(api, arm, value, near, goal, log, reading=reading, face=face, level_known=level_known)
    _carry(api, arm, held, goal, surface_z, log)
    if home:  # both: the other may be parked from an earlier call, and the whole task wants both back (debug points: 5/5 qualified scored 40)
        for each in (arm, *(a for a in REACH_X if a != arm)):
            _home(api, each, log)
    else:
        _park(api, arm, goal, log)
    after = _clear_read(api, f"digit {value} up", goal, log)
    if after is None or math.dist([float(v) for v in after["pos"][:2]], goal[:2]) > 0.04:
        after = _still_read(api, f"digit {value} up", None, log)
    if after is not None:  # the face as the outline reads it, both faces tried: reported, not acted on
        both = _still_read(api, f"digit {value}", goal, log)
        after = {**after, "face_up": None if both is None else both.get("face_up")}
    return held, after


def _handover_spot(avoid):
    """The middle spot nearest HANDOVER_XY with no digit read within 5 cm."""
    for dx, dy in HANDOVER_SHIFTS_M:
        spot = (HANDOVER_XY[0] + dx, HANDOVER_XY[1] + dy)
        if all(math.dist(spot, xy) >= 0.05 for xy in avoid):
            return spot
    return None


def _judge(value, reading, pad_xy):
    """What the reading after placing says against the pad: off, heading, face; the check's three conditions as the camera sees them."""
    if reading is None:
        return {"seen": False}
    off = math.dist([float(v) for v in reading["pos"][:2]], pad_xy)
    yaw = _yaw(reading)
    face_up = reading.get("face_up")
    turn = None if yaw is None else abs(_wrap(yaw))
    if value == 0 and turn is not None:
        turn = min(turn, 180.0 - turn)  # 0 may stand either way up
    return {"seen": True, "off_m": round(off, 4), "yaw_deg": None if yaw is None else round(yaw, 1), "turn_deg": None if turn is None else round(turn, 1),
            "face_up": face_up, "face_ambiguous": value in FACE_SYMMETRIC, "confidence": reading.get("confidence"), "note": reading.get("note"),
            "looks_placed": off <= REPLACE_M and turn is not None and turn <= REPLACE_DEG}


def place_digit_obs(api, value, pad, near=None, budget=SKILL_ROWS, home=True):
    """Carry digit ``value`` (read from the images) onto pad ``pad`` (0 is the leftmost, smallest x); ``near`` [x, y] is where the caller sees it in
    the images: required (status need_near at once, no rows, without it), since the outline cannot tell the values apart.
    ``home=False`` leaves the arm that set it down parked beside the pad; home=True sends both arms back where the episode began."""
    value, pad = int(value), int(pad)
    out = {"skill": "place_digit_obs", "value": value, "pad": pad, "status": None, "rows": 0, "error": None, "log": []}
    return _run(api, out, budget, lambda: _place(api, value, pad, near, out, home))


def set_aside_digit_obs(api, value, near=None, spots=None, budget=SKILL_ROWS, home=True):
    """Carry digit ``value`` (read from the images, ``near`` [x, y] where the caller sees it: required, as for place_digit_obs) off the pads onto free
    table (``spots``, ASIDE_SPOTS by default: the nearest at least ASIDE_PAD_M from every pad and ASIDE_DIGIT_M from every other digit read, that the arm
    picking it up reaches without the handover)."""
    value = int(value)
    out = {"skill": "set_aside_digit_obs", "value": value, "status": None, "rows": 0, "error": None, "log": []}
    return _run(api, out, budget, lambda: _set_aside(api, value, near, spots, out, home))


def _run(api, out, budget, body):
    """The skills' row budget and stops: ``body()`` gives the status; out of rows, both arms home from the rows held back."""
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    used, primitives = api._skill_used, api._skill_primitives
    remaining = api._state().get("remaining_rows")
    cap = budget if remaining is None else min(budget, remaining)
    api._skill_budget, api._skill_used, api._skill_primitives = max(0, cap - HOME_RESERVE_ROWS), 0, 0
    try:
        try:
            out["status"] = body()
        except _Stop as stop:
            out["status"] = str(stop)
        except BudgetExhausted as exc:
            out.update(status="budget_exhausted", error=str(exc))
            api._skill_budget = cap
            try:
                for arm in REACH_X:
                    _home(api, arm, out["log"])
            except (BudgetExhausted, SkillRefused, SkillBlocked) as home_exc:
                out["home_error"] = str(home_exc)[:200]
        except (SkillRefused, SkillBlocked) as exc:
            out.update(status="refused", error=str(exc)[:400])
    finally:
        out["rows"] = api._skill_used
        api._skill_budget = None
        api._skill_used += used
        api._skill_primitives += primitives
    out["remaining_rows"] = api._state().get("remaining_rows")
    return out


def _place(api, value, pad, near, out, home=True):
    log = out["log"]
    if value not in HALF:
        raise _Stop("no_such_digit")
    if near is None:
        raise _Stop("need_near")  # which shape is which value comes from the images (the caller), not from the outline: see _pick
    _set_down_held(api, log)
    pad_reading = _still_read(api, f"pad {pad}", None, log)
    if pad_reading is None:
        raise _Stop("no_pad_reading")
    pad_xy = [float(v) for v in pad_reading["pos"][:2]]
    out["pad_xy"] = [round(v, 4) for v in pad_xy]
    first = _find(api, value, near, log)
    if first is None:
        raise _Stop("not_located")
    out["before"] = _judge(value, first, pad_xy)
    twice, looked = False, None  # turned past what one carry turns (TURN_MAX_DEG): the first grip starts from the look, its carry parks the arm
    # review.rescue_skills.arrange_wrist_check false (the state says so): no wrist half-turn check; a digit the head reads level on its pad is left alone
    if out["before"]["looks_placed"] and value not in HALF_SYMMETRIC and api._state().get("arrange_wrist_check", True) is not False:
        turn, looked = _wrist_turn(api, value, first, log, face=True)
        out["before"]["wrist_turn_deg"] = None if turn is None else round(turn, 1)
        if turn is not None and turn > REPLACE_DEG:  # set down upside down: the head read the half turn nearer level
            out["before"]["looks_placed"] = False
            twice = turn > TURN_MAX_DEG
    if out["before"]["looks_placed"]:
        return "already_placed"  # read on its pad and level: not touched (a digit on its pad but turned is carried again, levelled)
    where = [float(v) for v in first["pos"][:2]]
    level_known = False  # after a carry of this call that levelled the digit
    for attempt in range(1 + REPLACES):
        arms = _arms_for(where[0], pad_xy[0])
        if arms is None:
            raise _Stop("out_of_reach")
        if len(arms) == 2:
            digits = api.locate("digits") or {}
            avoid = [i["pos"][:2] for i in digits.get("items", []) if math.dist(i["pos"][:2], where) > 0.02]
            spot = _handover_spot(avoid)
            if spot is None:
                raise _Stop("no_handover_spot")
            # the first arm waits beside the middle, on its own side, until the last leg sends both home: going home from the middle turns the
            # wrist back and cost 46 rows against 19 for the wait (round 3 verify points, random g0: four handovers ran the rows out)
            _, middle = _trip(api, arms[0], value, where, spot, TABLE_Z, log, home=False, face=attempt == 0, level_known=level_known)
            if middle is None:
                raise _Stop("lost_at_handover")
            where = [float(v) for v in middle["pos"][:2]]
        first_grip = twice and attempt == 0
        held, after = _trip(api, arms[-1], value, where, pad_xy, TABLE_Z + PAD_TOP_M, log, home=home and not first_grip,
                            reading=first if first_grip and arms[-1] == looked else None, face=attempt == 0 and len(arms) == 1,
                            level_known=level_known)
        out.update(arms=arms, opening_held=round(held["opening"], 4), turn=held["turn"], tries=attempt + 1)
        out["after"] = judged = _judge(value, after, pad_xy)
        if not judged["seen"]:
            raise _Stop("not_seen_after")
        carried = next((e for e in reversed(log) if "carry" in e), {})
        if not judged["looks_placed"] and judged["off_m"] <= REPLACE_M and carried.get("levelled", True) and not first_grip:
            judged["looks_placed"], judged["head_turn_not_trusted"] = True, True  # on its pad, read turned only by the head: left alone
        if judged["looks_placed"]:
            if home and twice and attempt == 0:
                for arm in REACH_X:
                    _home(api, arm, log)
            return "placed"
        where = [float(v) for v in after["pos"][:2]]
        level_known = bool(carried.get("levelled")) and not first_grip
    return "off_after_replace"


def _set_aside(api, value, near, spots, out, home=True):
    log = out["log"]
    if value not in HALF:
        raise _Stop("no_such_digit")
    if near is None:
        raise _Stop("need_near")
    _set_down_held(api, log)
    first = _find(api, value, near, log)
    if first is None:
        raise _Stop("not_located")
    where = [float(v) for v in first["pos"][:2]]
    pads = [[float(v) for v in p["pos"][:2]] for p in ((api.locate("pads") or {}).get("items") or [])]
    others = [i["pos"][:2] for i in ((api.locate("digits") or {}).get("items") or []) if math.dist(i["pos"][:2], where) > 0.02]
    free = [s for s in (spots or ASIDE_SPOTS) if all(math.dist(s, p) >= ASIDE_PAD_M for p in pads)
            and all(math.dist(s, d) >= ASIDE_DIGIT_M for d in others) and len(_arms_for(where[0], s[0]) or []) == 1]
    log.append({"aside_spots": len(spots or ASIDE_SPOTS), "free": len(free), "pads_read": len(pads)})
    if not free:
        raise _Stop("no_free_spot")
    spot = min(free, key=lambda s: math.dist(s, where))
    arm = _arms_for(where[0], spot[0])[0]
    out.update(spot=[round(float(v), 4) for v in spot], arms=[arm])
    held, after = _trip(api, arm, value, where, spot, TABLE_Z, log, home=home)
    out.update(opening_held=round(held["opening"], 4), turn=held["turn"])
    if after is None:
        raise _Stop("not_seen_after")
    xy = [float(v) for v in after["pos"][:2]]
    out["after"] = {"pos": [round(v, 4) for v in xy], "off_spot_m": round(math.dist(xy, spot), 4),
                    "nearest_pad_m": None if not pads else round(min(math.dist(xy, p) for p in pads), 4)}
    return "set_aside" if not pads or min(math.dist(xy, p) for p in pads) >= ASIDE_PAD_M - REPLACE_M else "still_on_a_pad"



# ---------------------------------------------------------------------------------------------- turning a face-down digit over (prototype)

FLIP_BASES = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}  # roughly where each arm's base stands: the wrist stays on its side of the digit
FLIP_END_M = 0.010  # the hand closes this far from the grip point toward the digit's end away from the base: stood up, that end is on top
FLIP_CLEAR_M = 0.02  # the digit's lower end over the table while it is stood up in the fingers
FLIP_DROP_M = 0.12  # mode "drop": the tool centre this high over the table when it lets go
FLIP_PRESS_M = 0.004  # lowered to this far under where its lower end meets the table: stopped by the touch. Stood on its longer side the tool centre
                      # is then 3.1-3.7 cm over the table, the wrist level with it at 90 degrees and 1.3 cm lower at 95: how close the wrist may
                      # come (and whether the digit stands when let go) is the first thing the exploration reads
FLIP_PUSH_FROM_M, FLIP_PUSH_TO_M, FLIP_PUSH_BELOW_M = 0.03, 0.06, 0.015  # the closed fingertips start this far beyond the standing digit, push its top
                                                                        # this far toward the wrist's side, this far under the top


def _extent(value, origin, along):
    """How far the outline reaches from ``origin`` (digit frame, m) along the unit ``along`` (digit frame)."""
    return float(np.max(OUTLINES[value] @ np.asarray(along) - np.asarray(origin) @ np.asarray(along)))


def _outlines():
    data = json.loads(GLYPHS.read_text(encoding="utf-8"))
    return {int(v): _outline(e) for v, e in data["digits"].items()}


OUTLINES = _outlines()


def _about(axis, deg):
    h = math.radians(deg) / 2.0
    return (math.cos(h), math.sin(h) * axis[0], math.sin(h) * axis[1], math.sin(h) * axis[2])


def flip_digit_obs(api, value, near=None, budget=SKILL_ROWS, home=True, stand_deg=90.0, end_m=FLIP_END_M, push=True, mode="stand", turn=None,
                   drop_m=FLIP_DROP_M, check=True):
    """Turn a face-down digit ``value`` (read from the images at ``near`` [x, y]) face up near where it lies: gripped across, off centre toward
    one end, lifted and stood up on its other end by a turn of ``stand_deg`` about the fingers' line (past 90 it leans toward the wrist's side),
    lowered until it touches the table and let go; ``push`` then tips its top on over with the closed fingertips. ``mode="drop"`` instead turns it
    ``stand_deg`` with the tool centre ``drop_m`` over the table and lets it fall. ``turn`` (degrees from the digit's x axis) is the fingers' line;
    None: across the digit's shorter side, so it stands on its longer one and the hand stays higher. It does not level or centre it:
    place_digit_obs does that after. ``check`` false (v2): the caller has judged it face down, so the head camera's face reading (wrong for
    mirrored digits: round 5 precheck, 2 of 5 left alone face down) does not stop it. Afterwards it looks first where the pushed digit should
    lie (its length past the touch point, toward the push) and ``home`` false parks the arm beside instead of sending both home (about 40 rows).
    Prototype for exploration on WallX handover states."""
    value = int(value)
    out = {"skill": "flip_digit_obs", "value": value, "status": None, "rows": 0, "error": None, "log": [],
           "params": {"stand_deg": stand_deg, "end_m": end_m, "push": push, "mode": mode, "turn": turn, "drop_m": drop_m, "check": check}}
    return _run(api, out, budget, lambda: _flip(api, value, near, out, home, float(stand_deg), float(end_m), bool(push), str(mode), turn,
                                                float(drop_m), bool(check)))


def read_face_obs(api, value, near=None, budget=FACE_ROWS):
    """Which face of the digit ``value`` (read from the images at ``near`` [x, y]) is up, from the nearer hand's wrist camera held still
    WRIST_UP_M over the hover: both faces' outlines are fitted, and a mirrored digit is not a turned one for 1-7 and 9. The head camera's
    reading is too coarse for that (rounds 3-4: 2 of 5 face readings wrong after set-down, and three digits WallX had turned over were read
    face up before the grip). The hand is parked beside after. Status face_up, face_down or face_unknown (0 and 8 have no face check)."""
    value = int(value)
    out = {"skill": "read_face_obs", "value": value, "status": None, "rows": 0, "error": None, "log": []}
    return _run(api, out, budget, lambda: _read_face(api, value, near, out))


def _read_face(api, value, near, out):
    log = out["log"]
    if value not in HALF:
        raise _Stop("no_such_digit")
    if near is None:
        raise _Stop("need_near")
    # _clear_read: the wrist face probe (11-05) lost both trials at random g0 row 428, where WallX had left the left arm across the table
    first = _clear_read(api, f"digit {value}", near, log)
    if first is None:
        raise _Stop("not_located")
    x, y, z = (float(v) for v in first["pos"][:3])
    out["head"] = {"face_up": first.get("face_up"), "confidence": first.get("confidence")}
    arm = min((a for a in REACH_X if REACH_X[a][0] <= x <= REACH_X[a][1]), key=lambda a: abs(x - (0.3 if a == "right" else -0.3)), default=None)
    if arm is None:
        raise _Stop("out_of_reach")
    reading = _wrist_face(api, value, arm, x, y, z)
    if reading is not None and (reading.get("face_up") is None or float(reading.get("confidence") or 0.0) < FACE_CONF):
        log.append({"wrist_weak": reading.get("confidence"), "face_up": reading.get("face_up")})
        again = _wrist_face(api, value, arm, *(float(v) for v in reading["pos"][:2]), z)
        if again is not None and float(again.get("confidence") or 0.0) > float(reading.get("confidence") or 0.0):
            reading = again
    _park(api, arm, (x, y), log)
    if reading is None:
        raise _Stop("not_seen_by_wrist")
    out["wrist"] = {"face_up": reading.get("face_up"), "face_ambiguous": reading.get("face_ambiguous"), "confidence": reading.get("confidence"),
                    "pos": [round(float(v), 4) for v in reading["pos"][:3]]}
    if (value in FACE_SYMMETRIC or reading.get("face_ambiguous") or reading.get("face_up") is None
            or float(reading.get("confidence") or 0.0) < FACE_CONF):
        return "face_unknown"
    return "face_up" if reading["face_up"] else "face_down"


def clear_view_obs(api, budget=CLEAR_ROWS):
    """Both hands out of the head camera's way over the table: each wrist CLEAR_X_M out in x, at its own height and heading, still and open.
    For a read of the whole table from the head image (the fingers at home hide its near corners). Returns status (cleared, not_cleared),
    arms {arm: reached, residual_m}, rows, remaining_rows and log."""
    out = {"skill": "clear_view_obs", "status": None, "rows": 0, "error": None, "log": [], "arms": {}}
    return _run(api, out, budget, lambda: _clear_view_status(api, out))


def _clear_view_status(api, out):
    out["arms"] = _clear_view(api, out["log"])
    return "cleared" if all(a["reached"] for a in out["arms"].values()) else "not_cleared"


def _set_down_held(api, log):
    """A hand whose gripper is not open may hold a digit (the robot policy's carry at the hand-over): it goes straight down with its grip kept,
    until the table stops it or the tool centre is at the grip height over the table, opens there and rises. Round 7 dev random g1: a program
    opened the hand where it was, 16 cm up; the 8 fell, ended the wrong way round and pushed the 1 out of the arm's reach. An open hand: nothing."""
    done = {}
    for arm in REACH_X:
        now = api._state()["eef"][arm]
        command = float(now.get("gripper_command", now.get("gripper_opening", 1.0)))
        if command >= HAND_OPEN:
            continue
        quat = now["quaternion_wxyz"]
        tcp = [float(v) for v in api._tcp(arm)]
        low = TABLE_Z + GRIP_ABOVE_M
        down = _go(api, arm, [tcp[0], tcp[1], low], quat, "keep", SPEED_FINE, tolerance_m=0.002) if tcp[2] > low + TOUCH_M else None
        for _ in range(HOLDS):
            api._hold(5, gripper="open", arm=arm)
        here = [float(v) for v in api._tcp(arm)]
        _go(api, arm, [here[0], here[1], here[2] + HOVER_M + WRIST_UP_M], quat, "open", SPEED_FREE)
        done[arm] = {"command": round(command, 3), "from_z": round(tcp[2], 4), "opened_z": round(here[2], 4), "down": down}
        log.append({"set_down": arm, **done[arm]})
    return done


def _clear_view(api, log):
    """Each hand not already CLEAR_X_M out moves straight out in x to it, keeping its height and heading; both end still."""
    _set_down_held(api, log)
    arms = {}
    for arm in REACH_X:
        side = 1.0 if arm == "right" else -1.0
        now = api._state()["eef"][arm]
        dx = side * CLEAR_X_M - float(now["position"][0])
        if side * dx > HOME_TOL_M:
            tcp = [float(v) for v in api._tcp(arm)]
            moved = _go(api, arm, [tcp[0] + dx, tcp[1], tcp[2]], now["quaternion_wxyz"], "open", SPEED_FREE, tolerance_m=HOME_TOL_M)
            arms[arm] = {"reached": moved["reached"], "residual_m": moved["residual_m"]}
            log.append({"clear": arm, **moved})
        else:
            arms[arm] = {"reached": True, "residual_m": round(abs(dx), 4)}
        _settle(api, arm)
    return arms


def check_values_obs(api, reads, budget=VALUE_ROWS):
    """The values the caller read from the head image (``reads`` {value: [x, y]}), checked against the outlines before it ranks them: for a
    value with a look-alike (LOOK_ALIKE), both values' face-up outlines are fitted at its place in the head image. A 6 or 9 is pending when
    the value read fits nothing there or the look-alike fits HEAD_MARGIN better; it stays pending (their outlines are one turned), for the
    caller to read again. A 1 or 7 is always looked at once more from above with the nearer hand's wrist camera (the head image does not tell
    them apart): the outline fitting WRIST_MARGIN better decides it (confirmed, or ``seen`` the other), else it is pending. Values without a
    look-alike are not checked. Fewer values than pads: each digit shape no read is near is looked at with the wrist and its best value
    not read yet is added (``found``). The head camera reads with both hands clear of its view (clear_view_obs), first and again before
    the count (round 6 dev standard g2 l20: the count's head read came with the right hand still over the 7 it had just looked at, which hid
    the 1 next to it). Returns ``values`` {value: {status: confirmed | seen | pending | not_checked | found, seen_value, head, wrist}},
    ``reads`` with each seen value in place of the one read and each found one added, ``pending``, ``count`` {pads, values}, rows. The hands
    end clear of the head camera's view."""
    out = {"skill": "check_values_obs", "status": None, "rows": 0, "error": None, "log": [], "values": {}, "reads": {}, "pending": []}
    reads = {int(v): [float(c) for c in xy[:2]] for v, xy in dict(reads).items()}
    return _run(api, out, budget, lambda: _check_values(api, reads, out))


def _check_values(api, reads, out):
    log, looked, heads = out["log"], set(), {}
    _clear_view(api, log)
    # every head reading first, the hands still clear of the view: a hand over a 1 or 7 for its wrist look hid the digit read next (round-8
    # precheck 5, random g2 from row 0: the 6, 10 cm from the 7 the right hand was over, read nothing and counted as not there)
    for value, xy in sorted(reads.items(), reverse=True):
        twin = LOOK_ALIKE.get(value)
        entry = out["values"][value] = {"status": "not_checked"}
        if twin is None:
            continue
        head = heads[value] = {q: api.locate(f"digit {q} up", near=[xy[0], xy[1], TABLE_Z]) for q in (value, twin)}
        entry["head"] = {q: None if r is None else round(_score(r), 3) for q, r in head.items()}
        log.append({"check": value, "head": entry["head"]})
        entry["status"] = "pending"
        if value not in OUTLINE_APART and head[value] is not None and (head[twin] is None or _score(head[twin]) - _score(head[value]) < HEAD_MARGIN):
            entry["status"] = "confirmed"
    for value, xy in sorted(reads.items(), reverse=True):
        twin = LOOK_ALIKE.get(value)
        if twin is None or value not in OUTLINE_APART:
            continue
        entry, head = out["values"][value], heads[value]
        at = head[value] or head[twin]
        x, y = (float(v) for v in (at["pos"][:2] if at is not None else xy))
        arm = min((a for a in REACH_X if REACH_X[a][0] <= x <= REACH_X[a][1]), key=lambda a: abs(x - (0.3 if a == "right" else -0.3)), default=None)
        if arm is None:
            continue
        _go(api, arm, [x, y, TABLE_Z + max(HALF[value], HALF[twin]) + HOVER_M + WRIST_UP_M], _tool(0.0), "open", SPEED_FREE)
        _settle(api, arm)
        looked.add(arm)
        wrist = {q: api.locate(f"digit {q} up", cameras=[f"cam_{arm}_wrist"], near=[x, y, TABLE_Z]) for q in (value, twin)}
        entry["wrist"] = {q: None if r is None else round(_score(r), 3) for q, r in wrist.items()}
        log.append({"check": value, "wrist": entry["wrist"], "arm": arm})
        mine, other = (_score(wrist[q]) if wrist[q] is not None else 0.0 for q in (value, twin))
        if wrist[twin] is not None and other - mine >= WRIST_MARGIN:
            entry.update(status="seen", seen_value=twin)
        elif wrist[value] is not None and mine - other >= WRIST_MARGIN:
            entry["status"] = "confirmed"
    if looked:
        _clear_view(api, log)
    _find_missing(api, reads, out, looked)
    if looked:
        _clear_view(api, log)
    for value, xy in reads.items():
        entry = out["values"][value]
        seen = entry.get("seen_value")
        out["reads"][seen if seen is not None and seen not in reads else value] = xy
        if entry["status"] == "pending":
            out["pending"].append(value)
    return "checked"


def _find_missing(api, reads, out, looked):
    """Fewer values read than pads (one per digit): each digit shape in the head image that no read is near (MISSING_M), best fit first, is
    looked at from above with the nearer hand's wrist camera, and the best face-up value not read yet is added (status ``found``). Round 6
    dev standard g2 l20: the row-0 read gave a second 7 for the 1, so three values for four pads, and the 1 was never placed."""
    log = out["log"]
    pads = (api.locate("pads") or {}).get("items") or []
    taken = {(out["values"].get(v) or {}).get("seen_value") or v for v in reads}
    short = len(pads) - len(taken)
    out["count"] = {"pads": len(pads), "values": len(taken)}
    if short <= 0:
        return
    shapes = (api.locate("digits") or {}).get("items") or []
    missing = [d for d in shapes if min((math.dist(d["pos"][:2], xy) for xy in reads.values()), default=1.0) > MISSING_M]
    log.append({"count": out["count"], "unread_shapes": [[round(float(c), 4) for c in d["pos"][:2]] for d in missing]})
    for d in sorted(missing, key=lambda d: -float(d.get("confidence") or 0.0))[:short]:
        x, y = (float(c) for c in d["pos"][:2])
        arm = min((a for a in REACH_X if REACH_X[a][0] <= x <= REACH_X[a][1]), key=lambda a: abs(x - (0.3 if a == "right" else -0.3)), default=None)
        if arm is None:
            continue
        _go(api, arm, [x, y, TABLE_Z + max(HALF.values()) + HOVER_M + WRIST_UP_M], _tool(0.0), "open", SPEED_FREE)
        _settle(api, arm)
        looked.add(arm)
        seen = api.locate("digit", cameras=[f"cam_{arm}_wrist"], near=[x, y, TABLE_Z])
        best = next((e for e in (seen or {}).get("values") or [] if e.get("face_up") and int(e["value"]) not in taken), None)
        log.append({"unread": [round(x, 4), round(y, 4)], "arm": arm, "wrist": None if best is None else {best["value"]: best["score"]}})
        if best is None:
            continue
        value = int(best["value"])
        taken.add(value)
        reads[value] = [x, y]
        out["values"][value] = {"status": "found", "wrist": {value: best["score"]}}


def _wrist_face(api, value, arm, x, y, z):
    """The hand still WRIST_UP_M over the hover at (x, y), and its wrist camera's reading of the digit there."""
    _go(api, arm, [x, y, z + HALF[value] + HOVER_M + WRIST_UP_M], _tool(0.0), "open", SPEED_FREE)
    _settle(api, arm)
    return api.locate(f"digit {value}", cameras=[f"cam_{arm}_wrist"], near=[x, y, TABLE_Z])


def _flip(api, value, near, out, home, stand_deg, end_m, push, mode, turn, drop_m, check=True):
    geom, log = _geom(), out["log"]
    if value not in HALF:
        raise _Stop("no_such_digit")
    if near is None:
        raise _Stop("need_near")
    first = _still_read(api, f"digit {value}", near, log)
    if first is None:
        raise _Stop("not_located")
    out["before"] = {"pos": [round(float(v), 4) for v in first["pos"][:3]], "face_up": first.get("face_up"),
                     "yaw": [(s or {}).get("deg") for s in first.get("yaw") or []]}
    if check and first.get("face_up") is True and value not in FACE_SYMMETRIC:
        return "face_up_already"
    x, y, z = (float(v) for v in first["pos"][:3])
    arm = min((a for a in REACH_X if REACH_X[a][0] <= x <= REACH_X[a][1]), key=lambda a: abs(x - (0.3 if a == "right" else -0.3)), default=None)
    if arm is None:
        raise _Stop("out_of_reach")
    yaw = _wrap(float(((first.get("yaw") or [{}])[0] or {}).get("deg") or 0.0))
    bottom = z - HALF[value]
    if turn is None:  # across the shorter side: the longer one stands
        turn = max(GRIP_TURNS, key=lambda g: np.ptp(OUTLINES[value] @ np.array([-math.sin(math.radians(g)), math.cos(math.radians(g))])))
    turn = float(turn)
    grip = (GRIPS.get(value) or {}).get(turn)
    origin = np.asarray(grip[1] if grip is not None else CENTROID.get(value, (0.0, 0.0)), dtype=float)
    t = math.radians(turn + 90.0)
    across = np.array([math.cos(t), math.sin(t)])  # in the digit's frame: square to the fingers' line, along the digit
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    world = lambda v: np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    toward_base = np.asarray(FLIP_BASES[arm]) - np.array([x, y])
    if float(world(across) @ toward_base) > 0.0:
        across = -across  # toward the end away from the base: stood up, that end is on top and the hand reaches out from the base's side
    grip_d = origin + across * min(end_m, max(0.0, _extent(value, origin, across) - PAD_HALF_M))
    gx, gy = np.array([x, y]) + world(grip_d)
    lower = _extent(value, grip_d, -across)  # the stood digit's lower end under the hand
    upper = _extent(value, grip_d, across)
    fingers = _fold(yaw + turn)
    quat = _tool(fingers)
    f = math.radians(fingers)
    axis = (math.cos(f), math.sin(f), 0.0)
    e = np.append(world(across), 0.0)  # away from the base; the stood digit's top falls on over toward -e (the wrist's side)
    sense = 1.0 if float((geom.rot(_about(axis, 90.0)) @ e)[2]) > 0.0 else -1.0
    stand = geom.unit(geom.quat_mul(_about(axis, sense * stand_deg), quat))
    hover, down = bottom + 2 * HALF[value] + HOVER_M, bottom + GRIP_ABOVE_M
    lifted = TABLE_Z + lower + FLIP_CLEAR_M
    if mode == "drop":
        lifted = max(lifted, TABLE_Z + drop_m)
    entry = {"flip": value, "mode": mode, "arm": arm, "turn": turn, "fingers_deg": round(fingers, 1), "grip_xy": [round(float(gx), 4), round(float(gy), 4)],
             "lower_m": round(lower, 4), "upper_m": round(upper, 4), "stand_deg": stand_deg}
    log.append(entry)
    entry["approach"] = _go(api, arm, [gx, gy, hover], quat, "open", SPEED_FREE)
    entry["down"] = _go(api, arm, [gx, gy, down], quat, "open", SPEED_FINE, tolerance_m=0.002)
    for _ in range(HOLDS):
        api._hold(5, gripper="closed", arm=arm)
    entry["lift"] = _go(api, arm, [gx, gy, max(lifted, down + LIFT_M)], quat, "closed", SPEED_FINE)
    entry["opening_lifted"] = round(_opening(api, arm), 4)
    if _opening(api, arm) <= HELD_OPENING:
        for _ in range(HOLDS_OPEN):
            api._hold(5, gripper="open", arm=arm)
        _home(api, arm, log)
        raise _Stop("grip_miss")
    entry["up"] = _go(api, arm, [gx, gy, lifted], quat, "closed", SPEED_FINE)
    entry["stand"] = _go(api, arm, [gx, gy, lifted], stand, "closed", SPEED_FINE, max_primitives=60)
    entry["opening_stood"] = round(_opening(api, arm), 4)
    if mode == "drop":
        for _ in range(HOLDS_OPEN + 1):
            api._hold(5, gripper="open", arm=arm)
        here = _tcp_now(api, arm)
        entry["rise"] = _go(api, arm, [here[0], here[1], here[2] + HOVER_M], stand, "open", SPEED_FINE)
        return _flip_after(api, value, x, y, arm, home, out, log)
    entry["lower"] = _go(api, arm, [gx, gy, TABLE_Z + lower - FLIP_PRESS_M], stand, "closed", SPEED_FINE / 2, tolerance_m=0.002, max_primitives=60)
    contact = _tcp_now(api, arm)
    entry["contact_z"] = round(contact[2], 4)
    for _ in range(HOLDS_OPEN + 1):
        api._hold(5, gripper="open", arm=arm)
    top = contact[2] + upper
    entry["rise"] = _go(api, arm, [contact[0], contact[1], top + 0.03], stand, "open", SPEED_FINE)
    if push:
        start = np.array(contact[:2]) + e[:2] * FLIP_PUSH_FROM_M
        end = np.array(contact[:2]) - e[:2] * FLIP_PUSH_TO_M
        entry["push"] = {"over": _go(api, arm, [start[0], start[1], top + 0.04], quat, "closed", SPEED_FINE, max_primitives=60),
                         "drop": _go(api, arm, [start[0], start[1], top - FLIP_PUSH_BELOW_M], quat, "closed", SPEED_FINE),
                         "push": _go(api, arm, [end[0], end[1], top - FLIP_PUSH_BELOW_M], quat, "closed", SPEED_FINE)}
        here = _tcp_now(api, arm)
        _go(api, arm, [here[0], here[1], top + 0.04], quat, "open", SPEED_FINE)
        land = np.array(contact[:2]) - e[:2] * (lower + upper) / 2.0  # tipped over its touching end toward the push
        return _flip_after(api, value, x, y, arm, home, out, log, landing=(float(land[0]), float(land[1])))
    return _flip_after(api, value, x, y, arm, home, out, log)


def _flip_after(api, value, x, y, arm, home, out, log, landing=None):
    if home:
        for each in REACH_X:
            _home(api, each, log)
    else:
        _park(api, arm, landing or (x, y), log)
    after = None
    for near in ([landing] if landing else []) + [(x, y), None]:
        after = after or _still_read(api, f"digit {value}", near, log)
    if after is None:
        raise _Stop("not_seen_after")
    out["after"] = {"pos": [round(float(v), 4) for v in after["pos"][:3]], "face_up": after.get("face_up"),
                    "yaw": [(s or {}).get("deg") for s in after.get("yaw") or []], "moved_m": round(math.dist(after["pos"][:2], (x, y)), 4)}
    return "flipped" if after.get("face_up") is True else "still_face_down" if after.get("face_up") is False else "face_unknown"



# ------------------------------------------------------------------------------------------------ the whole arrangement in one call

def read_values_obs(api, budget=CLEAR_ROWS):
    """Every digit's value and place, read for the program: a hand that holds something sets it down, both hands leave the head camera's view
    (clear_view_obs), and the locate's digit shapes, lettered on the head image, are read by a separate model call (perception/digit_read.py:
    the read the scripted rounds 5-7 gave their programs). Returns status (read, read_failed, not_cleared), reads {value: [x, y]}, twice (a
    value given to two shapes: both places, the first kept in reads), shapes (how many were lettered), rows, remaining_rows and log."""
    out = {"skill": "read_values_obs", "status": None, "rows": 0, "error": None, "log": [], "reads": {}, "twice": {}, "shapes": None}
    return _run(api, out, budget, lambda: _read_values(api, out))


def _read_values(api, out):
    arms = _clear_view(api, out["log"])
    if not all(a["reached"] for a in arms.values()):
        out["log"].append({"clear": arms})
    reading = api.locate("digit values", judge=True)
    items = (reading or {}).get("items") or []
    out["shapes"] = None if reading is None else reading.get("note")
    if not items:
        out["error"] = None if reading is None else reading.get("note")
        return "read_failed"
    for item in items:
        value, xy = int(item["value"]), [round(float(c), 4) for c in item["pos"][:2]]
        if value in out["reads"]:
            out["twice"].setdefault(value, [out["reads"][value]]).append(xy)
        else:
            out["reads"][value] = xy
    for value, places in list(out["twice"].items()):  # a value given to two shapes: one of them may be its look-alike (round 6 l20: a 1 read
        twin = LOOK_ALIKE.get(value)                   # as a second 7); the second is taken as it, and check_values_obs's looks say which is which
        if twin is not None and twin not in out["reads"] and len(places) == 2:
            out["reads"][twin] = places[1]
            out["log"].append({"twice": value, "second_taken_as": twin})
    return "read"


def arrange_all_obs(api, reads=None, tries=ALL_TRIES):
    """Every digit onto its pad from wherever the scene stands, in one call: the chain the scripted rounds 5-7 ran from row 0 (check_values_obs,
    then one place_digit_obs per digit, largest first onto pads 0.., the arms home after the last), made of the same calls, plus what a start
    after the robot policy has acted needs. ``reads`` {value: [x, y]}: every digit as the caller reads it in the images (a digit in a hand:
    that hand's place); left out, read_values_obs reads them (the hands clear, the lettered head image, a separate model read: the
    scripted rounds' own read). In order:
      1. a hand whose gripper is not open is lowered to the table before it opens (check_values_obs clears the view, _set_down_held);
      2. check_values_obs(reads); a value read where neither its outline nor its look-alike's fits anything is left out and the check run
         again, so the count's wrist look finds the shape no read is near; as many values as pads, else nothing is carried (values_short,
         values_over: the caller reads again);
      3. largest first: another digit lying where this one is to land is set aside (set_aside_digit_obs), then place_digit_obs;
         a digit not placed is left for a second call after the others (``tries``);
      4. the last look, hands clear: a digit read more than OFF_PAD_M from its pad's centre is carried once more;
      5. both arms where the episode began, open.
    Returns status (arranged, partial, values_short, values_over, need_reads, no_pad_reading, check_<status>, refused), order, placed
    {value: its last call's status}, left (values not on their pads by the last look), off_m {value: read distance from its pad}, steps
    (each call's skill, value, status and rows), rows and remaining_rows. Each carry has the rows a place_digit_obs call has."""
    from .rescue_skills import BudgetExhausted, SkillBlocked, SkillRefused
    out = {"skill": "arrange_all_obs", "status": None, "error": None, "order": [], "placed": {}, "left": [], "off_m": {}, "steps": [], "rows": 0}
    used, own_read = api._skill_used, reads is None
    if reads is None:  # the values and places from the read the scripted rounds used
        seen = read_values_obs(api)
        out["steps"].append({"skill": "read_values_obs", "status": seen["status"], "rows": seen["rows"], "reads": dict(seen["reads"]), "twice": dict(seen["twice"]),
                             "note": seen["shapes"], "set_down": [e["set_down"] for e in seen["log"] if "set_down" in e]})
        if seen["status"] != "read":
            out.update(status="read_failed", error=seen.get("error"), rows=api._skill_used - used, remaining_rows=api._state().get("remaining_rows"))
            return out
        reads = seen["reads"]
    try:
        reads = {int(v): [float(c) for c in xy[:2]] for v, xy in dict(reads or {}).items()}
    except (TypeError, ValueError):
        reads = {}
    if not reads or any(v not in HALF for v in reads):
        out["status"] = "need_reads"
        return out
    try:
        out["status"] = _arrange_all(api, reads, out, max(1, int(tries)), own_read)
    except (BudgetExhausted, SkillRefused, SkillBlocked) as exc:  # a reading between the calls refused: what was done stands
        out.update(status="refused", error=str(exc)[:300])
    out["rows"] = api._skill_used - used
    out["remaining_rows"] = api._state().get("remaining_rows")
    return out


def _rows_left(api):
    left = api._state().get("remaining_rows")
    return 10 ** 6 if left is None else int(left)


def _arrange_all(api, reads, out, tries, own_read=False):
    steps = out["steps"]
    for again in (False, True):
        check = check_values_obs(api, dict(reads), budget=SKILL_ROWS)
        steps.append({"skill": "check_values_obs", "status": check["status"], "rows": check["rows"], "pending": list(check.get("pending") or []),
                      "count": check.get("count"), "set_down": [e["set_down"] for e in check["log"] if "set_down" in e]})
        if check["status"] != "checked":
            out["error"] = check.get("error")
            return f"check_{check['status']}"
        # a caller's read where neither outline fits anything: no digit there. The skill's own read comes from shapes the locate has just fitted,
        # so nothing fitting there now is a reading that failed (a timeout), not an absent digit: the value stays as read (pending)
        absent = [] if own_read else [v for v in check["pending"]
                                      if all(score is None for kind in ("head", "wrist") for score in (check["values"][v].get(kind) or {}).values())]
        if again or not absent:
            break
        reads = {v: xy for v, xy in reads.items() if v not in absent}  # read where nothing fits: the count then looks for the shape no read is near
        steps[-1]["left_out"] = absent
        if not reads:
            return "need_reads"
    reads = {int(v): [float(c) for c in xy[:2]] for v, xy in check["reads"].items()}
    seen = {int(v): int(e["seen_value"]) for v, e in check["values"].items() if e.get("status") == "seen" and e.get("seen_value") is not None}
    for a, b in seen.items():  # two look-alikes each seen as the other: they change places (check_values_obs keeps a seen value only when it is free)
        if a < b and seen.get(b) == a and a in reads and b in reads:
            reads[a], reads[b] = reads[b], reads[a]
            steps[-1]["swapped"] = [a, b]
    pads = []
    for _ in range(PAD_READ_TRIES):  # a reading the service did not answer in time comes back as nothing (precheck 3: one of 9 readings, and the
        pads = [[float(c) for c in p["pos"][:2]] for p in ((api.locate("pads") or {}).get("items") or [])]  # call ended no_pad_reading at row 112)
        if pads:
            break
    if not pads:
        return "no_pad_reading"
    if len(reads) != len(pads):
        out["reads"] = {v: [round(c, 4) for c in xy] for v, xy in reads.items()}
        out["count"] = {"pads": len(pads), "values": len(reads)}
        return "values_short" if len(reads) < len(pads) else "values_over"
    order = out["order"] = sorted(reads, reverse=True)
    placed = out["placed"]
    # not_seen_after: carried and set down, the reading after it found nothing (a hand or the light): the last look decides, no second carry
    done = lambda v: placed.get(v) in ("placed", "already_placed", "not_seen_after")
    for attempt in range(tries):
        todo = [v for v in order if not done(v)]
        for k, value in enumerate(todo):
            if _rows_left(api) <= HOME_RESERVE_ROWS:
                break
            pad = order.index(value)
            for other in order:
                if other != value and not done(other) and math.dist(reads[other], pads[pad]) < ALL_ASIDE_M:
                    moved = set_aside_digit_obs(api, other, near=reads[other], budget=SKILL_ROWS, home=False)
                    steps.append({"skill": "set_aside_digit_obs", "value": other, "status": moved["status"], "rows": moved["rows"]})
                    spot = (moved.get("after") or {}).get("pos") or (moved.get("spot") if moved["status"] == "set_aside" else None)
                    if spot:
                        reads[other] = [float(spot[0]), float(spot[1])]
            last = k == len(todo) - 1
            result = place_digit_obs(api, value, pad, near=reads[value], budget=SKILL_ROWS, home=last)
            placed[value] = result["status"]
            steps.append({"skill": "place_digit_obs", "value": value, "pad": pad, "status": result["status"], "rows": result["rows"], "try": attempt + 1})
            if done(value):
                reads[value] = list(pads[pad])
            else:  # where it was last read, for the second call
                seen = next((e["pos"] for e in reversed(result["log"]) if str(e.get("read", "")).startswith(f"digit {value}") and e.get("pos")), None)
                if seen:
                    reads[value] = [float(seen[0]), float(seen[1])]
        if all(done(v) for v in order):
            break
    look = {"skill": "last_look", "status": None, "rows": 0, "error": None, "log": [], "off": {}}
    _run(api, look, VERIFY_ROWS, lambda: _last_look(api, order, pads, placed, look))
    out["off_m"] = dict(look["off"])
    steps.append({"skill": "last_look", "status": look["status"], "rows": look["rows"], "off_m": dict(look["off"])})
    for value in order:
        off, seen = look["off"].get(value), (look.get("seen") or {}).get(value) or {}
        sure = float(seen.get("confidence") or 0.0)
        # the episode still runs, so something is not right yet. A read is acted on only when it is sure enough: a weak one put a 1 that
        # stood right 2.5 cm off (confidence 0.14) and the carry tipped it; a 7 read 1.7 cm off at 0.52 was carried again and the episode succeeded
        # (precheck 1); a 7 knocked 4.8 cm, not read at its pad and found beside it at 0.27, was left there under the confidence rule alone (precheck 4)
        moved = off is not None and off > OFF_PAD_M and (sure >= LOOK_CONF or value in look.get("around", ()))
        turned = value not in HALF_SYMMETRIC and (seen.get("turn_deg") or 0.0) > LOOK_TURN_DEG and sure >= LOOK_TURN_CONF
        if not (moved or turned) or _rows_left(api) <= HOME_RESERVE_ROWS + 100:
            continue
        steps[-1].setdefault("acted_on", {})[value] = {"off_m": off, "turn_deg": seen.get("turn_deg"), "confidence": seen.get("confidence")}
        pad = order.index(value)
        result = place_digit_obs(api, value, pad, near=look["at"][value], budget=SKILL_ROWS, home=True)
        placed[value] = result["status"]
        steps.append({"skill": "place_digit_obs", "value": value, "pad": pad, "status": result["status"], "rows": result["rows"], "try": "after the last look"})
        after = result.get("after") or {}
        out["off_m"][value] = after.get("off_m") if after.get("seen") else None
    home = {"skill": "home", "status": None, "rows": 0, "error": None, "log": []}
    _run(api, home, CELL_ROWS, lambda: _homes(api, home["log"]))
    steps.append({"skill": "home", "status": home["status"], "rows": home["rows"]})
    out["left"] = [v for v in order if not done(v) or (out["off_m"].get(v) is not None and out["off_m"][v] > 0.02)]
    return "arranged" if not out["left"] else "partial"


def _last_look(api, order, pads, placed, look):
    """Both hands clear of the head camera, then each value read at its pad: how far from the pad's centre (None: not read there)."""
    _clear_view(api, look["log"])
    look["at"], look["seen"], look["around"], shapes = {}, {}, [], None
    for pad, value in enumerate(order):
        reading = _still_read(api, f"digit {value} up", pads[pad], look["log"]) or _still_read(api, f"digit {value}", pads[pad], look["log"])
        if reading is None and placed.get(value) in ("placed", "already_placed"):  # read on its pad after its carry, not now: a digit shape
            # up to LOOK_M off the pad's centre and not on a neighbour's pad (one never read there, not_seen_after, is not looked for)
            if shapes is None:
                shapes = [[float(c) for c in i["pos"][:2]] for i in ((api.locate("digits") or {}).get("items") or []) if i.get("pos")]
            around = [xy for xy in shapes if math.dist(xy, pads[pad]) <= LOOK_M and all(math.dist(xy, p) > LOOK_OTHER_M for j, p in enumerate(pads) if j != pad)]
            for xy in sorted(around, key=lambda xy: math.dist(xy, pads[pad])):
                reading = _still_read(api, f"digit {value} up", xy, look["log"])
                if reading is not None:
                    look["around"].append(value)  # nothing reads at the pad, a digit shape lies beside it: it was moved after its carry
                    break
        if reading is None:
            look["off"][value] = None
            continue
        at = look["at"][value] = [float(c) for c in reading["pos"][:2]]
        look["off"][value] = round(math.dist(at, pads[pad]), 4)
        look["seen"][value] = _judge(value, reading, pads[pad])
    return "looked"


def _homes(api, log):
    for arm in REACH_X:
        if _away(api, arm) > HOME_TOL_M:
            _home(api, arm, log)
    return "home"

