"""stack_blocks' interface for a program (experiments/review-ladder/L3N/round7-fold-hem.md, stack S1): ``stack_blocks_obs`` stacks the three
blocks the head camera sees, one on another.

A tool a program calls when it chooses to: it does not decide when, or whether the blocks count as stacked. It reads ``api.locate('blocks')``
(oeh_policy.perception.block_locate, the head camera) and the arms' own state, nothing else: no truth, no task check. It returns what it read
and did: ``status``, the plan, each placement's moves, ``rows``. It does not send the arms home at the end (the caller's).

What it does (the scripted skill S1 v5, stack-s1/deploy.py and stack_block.py; trials 2026-11-03 on GPU 6 and 7, see round7-fold-hem.md):

- read the blocks; with three seen, the base is the middle one along x, the other two go on it nearest first;
- when the base lies under HIGH_X from the middle (no arm reached a level-2 carry's height there), the block nearest a spot SPOT_X out on
  the side with more blocks is first set there and becomes the base, at the place it is then read (within 6 cm of the spot);
- each block is picked from a fresh read (the read nearest the plan, off the base) and set on the base (level 1), then on that block (level
  2), at the base's position; a level-2 carry first goes CARRY_SHORT short of the stack at level-1 carry height, then up and over;
- a block no single arm can carry to the base (REACH_ACROSS past the middle) is first set down in the middle by its own arm, no farther from
  the robot than STAGE_Y_MAX (STAGE_SHIFT nearer when a block lies within 6 cm), that arm goes home out of the way, the block is read again
  and carried on by the other arm;
- each pick: above, down, close, lift, carry, lower, open, rise RISE_M. Wrist and heights are OpenWAM's own top-down block grasps.

Round 8 (ladder-L3N5S-r8b, 2026-11-03; round7-fold-hem.md "stack 第 8 轮"):

- two reads, not three: OpenWAM had already stacked two blocks, and the head camera reads a pair as one block (standard g0 step 191: the
  pair read 4.7 cm along the ray, as single blocks do). The program cannot tell which read is the pair, so it builds at the spot and takes
  every pick from the top first: it closes at a pair's top height (PAIR_DZ above a table grasp) and holds there when the opening says it
  holds something (HELD_OPENING); otherwise it opens and grasps on the table. A read still there after a pick is the pair's lower block;
- a block with another within FINGER_X along the fingers (top-down, the fingers close along x) is taken with the wrist turned a quarter
  about the vertical (ACROSS_Q) when that leaves the fingers clear (standard g2 step 327: three blocks 3.4-3.9 cm apart, two picks stopped
  3.2 and 3.5 cm above the table on the neighbour and took nothing).

Round 8 debug (2026-11-03, standard g0 step 191, 0 of 2): the top probe at 0.805 closed on the single block too (opening 0.30, the block
carried off): its top is at 0.80 (truth: a table block's centre 0.7825), and the finger pads reach 0.5-1 cm below the tool centre (they
caught that edge at 0.805 and clear the table at Z_GRASP 0.775). The probe is now at 0.82 (PAIR_DZ 0.045), 1 cm or more above a single
block, across 2.5 cm or more of a pair's top block (0.80-0.835). A block taken there hangs PAIR_DZ - CUBE_M (1 cm) lower under the tool
centre than one taken on the table, so its lift and set-down are that much higher: at the old heights the carried block was pushed into
what it was set on and the blocks scattered.

Round 8 debug, second pass (tree-s8b, 2026-11-03): at 0.82 nothing was caught on the single block (it did not move), but after the probe's
4 closed rows the opening still read 0.178, over HELD_OPENING: the opening closes 0.2 a row, so 4 rows from 1.0 leave it near 0.2 on
nothing. The program 'took' the single block's top three times and carried nothing. The probe now closes PROBE_ROWS (6) rows, in two holds (a skill step takes 1-5 rows: one hold of 6 was refused, tree-s8c):
0 on nothing, 0.30 on a block.

Round 8 debug, fourth pass (tree-s8d): the probe read 0 over the pair and the table grasp then pulled its lower block out (onto the base,
level 1) while the top block fell to the table 4-6 cm away, past SOURCE_NEAR. The pair's read was 1.67 cm past its top block, away from the
head camera: the read puts the pixels at READ_Z, and the top block's centre is at PAIR_TOP_Z. The probe now goes to top_xy(read), the point
on the camera ray at that height; the table grasp stays at the read.

Round 8 debug, fifth pass (tree-s8e), and the reading of passes 2-5 again: the right wrist camera shows the pair already lying side by side
on the table when the hand, coming over at Z_CLEAR (0.835), reached it. The fingertips reach 0.76 cm past the tool centre and the fingers
are 6.1 cm wide (X5A link7/link8 meshes), and a pair's top is at 0.835: the hand swept the top block off before every probe, so the probe
held nothing (passes 4-5) or the lower block (pass 1). In two-read mode the hand now comes over a read at Z_OVER_PAIR (0.855; the CPU IK
check of experiments/review-ladder/hang/reach/ik_reach.py solves both arms top-down at x = 0, y -0.19/-0.21, tool centre 0.835-0.87). After
an empty probe it moves over the read at the probe's height before going down (pass 5's diagonal descent from the probe point knocked the
single block 6 cm).

Round 8 validation (tree-s8f/s8g, standard g0 steps 160-185, OpenWAM's handover with an arm raised or still on its way home): the head
camera read parts of a raised arm as blocks (13-53 cm from any block, on either arm's side; the left gripper's and then the right gripper's
light cap were filtered, then other parts read) and a raised hand hid a block (steps 160 and 175: the single block not read). Every read
where both arms stood home was right (all step-0 reads, the regression points). So the program first brings an arm more than HOME_NEAR
from home back there (START_Q, its gripper as it is), rising first to Z_OVER_PAIR when it is lower so it cannot sweep a block, and reads
only then.
"""
from __future__ import annotations

import math

from .perception.pose_geometry import HEAD_POSITION
from .rescue_fold import _Stop, _run  # the same run frame (budget, refusals) and stop as the fold programs

STACK_ROWS = 300  # S1 v5's five trials used 182-239 rows (four placements with the base set out and the middle relay)
TOP_Q = [0.5, -0.5, 0.5, 0.5]  # OpenWAM's own top-down block grasp wrist (head-frame states of stack round 4)
HOME = {"left": [-0.30, -0.202, 0.922], "right": [0.30, -0.202, 0.922]}
START_Q = [0.7071, 0.0, 0.0, 0.7071]
Z_CLEAR, Z_GRASP, Z_CARRY = 0.835, 0.775, 0.875  # near x = 0 the right arm's top-down wrist misses 0.88 by 5.7 cm and 0.875 by 4.4 cm;
                                                  # at 0.835 the fingertips clear a table block by 2.7 cm
Z_PLACE = {0: 0.785, 1: 0.815, 2: 0.850}  # tool centre at release: on the table (0), or the carried cube's bottom ~0.5-1 cm above a 1- or
                                          # 2-cube stack of 3-3.5 cm
REACH_ACROSS = 0.04  # how far past the middle (x = 0) an arm reaches (an arm sent to x = +0.256 from the left stopped near x = +0.05)
RISE_M = 0.06
HIGH_X = 0.15  # a level-2 carry reached at x = 0.256 and 0.338 and stopped 10 cm short at x = 0.004: a base must lie this far out
CARRY_SHORT = 0.06  # the high carry's waypoint stops this far short of the stack in x (a 3.5 cm cube, 2.5 cm to spare)
SPOT_X = 0.22  # where a base is set down when no block lies HIGH_X out: inside the measured high reach on that side
SPOT_NEAR = 0.06  # a block this near the spot (or the stage) moves it toward the robot; the set-down base is read within this of the spot
SPOT_SHIFT = 0.07
STAGE_Y_MAX = -0.10  # the middle relay's stage lies at least this near the robot (the staged carry's residual: 0.2 cm at y -0.19, 3.1 cm short
                     # at -0.055)
STAGE_SHIFT = 0.07
OFF_BASE = 0.03  # a read this far from the base is a block still to place
STAGE_NEAR = 0.05  # the staged block is read within this of the stage
PAIR_DZ = 0.045  # a pair's top block is grasped this much above a table grasp (see the module's text: at 0.03 the fingers caught a
                 # single block's top edge)
CUBE_M = 0.035  # a block's side (round 8 truth: a table block's centre 0.7825, a pair's top 0.8175)
HELD_OPENING = 0.05  # as rescue_store: under a closed command the opening is 0 on nothing, above this on something
Z_OVER_PAIR = 0.855  # two reads: the hand comes over a read this high (a pair's top is 0.835; the fingertips reach 0.76 cm past the tool
                     # centre, X5A finger meshes): at Z_CLEAR the fingers swept the top block off (see the module's text)
READ_Z = 0.780  # perception.block_locate.Z_MID: a read is the box's pixels put on this height
PAIR_TOP_Z = 0.8175  # a pair's top block's centre (round 8 truth)
PROBE_ROWS = 6  # the top probe closes this long: the opening closes 0.2 a row (an empty close from 1.0 read 0.178 after 4 rows), a 3.5 cm
                # block stops it at 0.30
FINGER_X, FINGER_Y = 0.06, 0.03  # another read within FINGER_X along the fingers' line and FINGER_Y off it is in the fingers' way
SOURCE_NEAR = 0.05  # two reads: a read this near where a pick was planned is still to place (a pair's lower block reads ~2-3 cm nearer
                   # the camera than the pair)
HOME_NEAR = 0.03  # an arm this far or more from HOME at the call is brought home before the first read (see the module's text)
ACROSS_Q = {"left": [0.0, -0.7071, 0.0, 0.7071], "right": [0.7071, 0.0, 0.7071, 0.0]}  # TOP_Q turned a quarter about the vertical (fingers
                                                                                         # along y), the wrist's top toward the arm's side


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def top_xy(read_xy):
    """Where a pair's top block is, from the pair's read: the read puts the pixels at READ_Z, the top block's centre is at PAIR_TOP_Z,
    nearer the head camera along the ray (standard g0 step 191: read 1.67 cm past it, this puts it within 0.16 cm)."""
    cx, cy, cz = HEAD_POSITION
    k = (cz - PAIR_TOP_Z) / (cz - READ_Z)
    return cx + (read_xy[0] - cx) * k, cy + (read_xy[1] - cy) * k


def reaches(arm, x):
    return x <= REACH_ACROSS if arm == "left" else x >= -REACH_ACROSS


def pick_arm(block_xy, onto_xy):
    """The arm on the side of the carry's midpoint (the robot's left is -x)."""
    return "left" if (block_xy[0] + onto_xy[0]) / 2 < 0 else "right"


def carry_arm(block_xy, onto_xy):
    """An arm that reaches both ends (the midpoint's side when both do), or None: then the block goes through the middle."""
    ok = [arm for arm in ("left", "right") if reaches(arm, block_xy[0]) and reaches(arm, onto_xy[0])]
    if not ok:
        return None
    return pick_arm(block_xy, onto_xy) if len(ok) == 2 else ok[0]


def build_spot(blocks_xy):
    """Where to build when the middle block is not HIGH_X out: (spot, arm, block to set there first). The side with more blocks (the
    blocks' mean x on a tie), SPOT_X out, at the blocks' mean y but no nearer the robot than -0.20; SPOT_SHIFT toward the robot when a
    block lies within SPOT_NEAR of it. The block set there first is that side's block nearest the spot."""
    xs = [b[0] for b in blocks_xy]
    right, left = sum(x >= 0 for x in xs), sum(x < 0 for x in xs)
    sign = 1.0 if right > left or (right == left and sum(xs) >= 0) else -1.0
    spot = [sign * SPOT_X, max(sum(b[1] for b in blocks_xy) / len(blocks_xy), -0.20)]
    if any(_d(b, spot) < SPOT_NEAR for b in blocks_xy):
        spot = [spot[0], spot[1] - SPOT_SHIFT]
    arm = "right" if sign > 0 else "left"
    first = min((b for b in blocks_xy if reaches(arm, b[0])), key=lambda b: _d(b, spot))
    return spot, arm, first


def in_the_way(xy, others, along):
    """Whether another read lies in the fingers' way when they close along x ("x") or y ("y")."""
    i, j = (0, 1) if along == "x" else (1, 0)
    return any(abs(o[i] - xy[i]) < FINGER_X and abs(o[j] - xy[j]) < FINGER_Y for o in others if _d(o, xy) > 1e-6)


def wrist_for(xy, others, arm):
    """TOP_Q, or ACROSS_Q when a read is in the fingers' way along x and none along y."""
    return ACROSS_Q[arm] if in_the_way(xy, others, "x") and not in_the_way(xy, others, "y") else TOP_Q


def stack_blocks_obs(api, budget=STACK_ROWS):
    """Stack the three blocks the head camera sees (see the module's text)."""
    return _run(api, budget, lambda out: _stack(api, out), skill="stack_blocks_obs")


def _read(api):
    reading = api.locate("blocks")
    return [] if reading is None else [b for b in reading.get("blocks") or []]


def _brief(blocks):
    return [{"xy": b["xy"], "across_m": b.get("across_m")} for b in blocks]


def _stack(api, out):
    out.update(placements=[], plan=None)

    def move(log, arm, tag, xyz, gripper="keep", path=None, q=None):
        r = api.move_to(arm, {"position": [float(v) for v in xyz], "quaternion_wxyz": q or TOP_Q}, gripper=gripper,
                        path=[[float(v) for v in p] for p in path] if path else None)
        log["moves"].append({"tag": tag, "reached": r["reached"], "rows": r["rows"], "err_m": round(float(r["ik_error"]["position_m"]), 4),
                             "refused": r["refused"], "blocked": r["blocked"]})
        return r

    def place(block_xy, onto_xy, level, arm, others=(), try_top=False):
        q = wrist_for(block_xy, others, arm)
        log = {"arm": arm, "block_xy": [round(float(v), 4) for v in block_xy], "onto_xy": [round(float(v), 4) for v in onto_xy],
               "level": level, "wrist": "top" if q is TOP_Q else "across", "moves": []}
        out["placements"].append(log)
        bx, by = block_xy
        ox, oy = onto_xy
        tx, ty = top_xy(block_xy) if try_top else block_xy
        move(log, arm, "above_block", [tx, ty, Z_OVER_PAIR if try_top else Z_CLEAR], gripper="open", q=q)
        took = None
        if try_top:  # a pair's top block first; nothing there: the table (the fingers clear a table block's top by 1 cm or more)
            move(log, arm, "down_top", [tx, ty, Z_GRASP + PAIR_DZ], gripper="open", q=q)
            for rows in (PROBE_ROWS // 2, PROBE_ROWS - PROBE_ROWS // 2):  # a skill step takes 1..5 rows
                api._hold(rows, gripper="closed", arm=arm)
            opening = float(api._state()["eef"][arm]["gripper_opening"])
            log["top_opening"] = round(opening, 3)
            if opening > HELD_OPENING:
                took = "top"
                bx, by = tx, ty
            else:  # over the read at the probe's height (clear of a table block's top by 1.2 cm), then down
                api._hold(2, gripper="open", arm=arm)
                move(log, arm, "over_block", [bx, by, Z_GRASP + PAIR_DZ], gripper="open", q=q)
        if took is None:
            move(log, arm, "down_block", [bx, by, Z_GRASP], gripper="open", q=q)
            api._hold(4, gripper="closed", arm=arm)  # a grip starts only through a gripper field
            took = "table"
        log["took"] = took
        dz = PAIR_DZ - CUBE_M if took == "top" else 0.0  # a block taken from the top hangs this much lower under the tool centre
        move(log, arm, "lift_block", [bx, by, Z_CLEAR + dz], gripper="closed", q=q)
        if level == 2:  # level-1 carries at Z_CLEAR + 0.02 reached every time, the straight high carry from x = 0 1 of 3
            side = 1.0 if ox >= 0 else -1.0
            move(log, arm, "carry", [ox, oy, Z_CARRY], gripper="closed", path=[[ox - side * CARRY_SHORT, oy, Z_CLEAR + 0.02]])
        else:
            move(log, arm, "carry", [ox, oy, Z_CLEAR + 0.02], gripper="closed")
        move(log, arm, "lower", [ox, oy, Z_PLACE[level] + dz], gripper="closed")
        api._hold(3, gripper="open", arm=arm)
        now = api._tcp(arm)
        move(log, arm, "rise", [now[0], now[1], now[2] + RISE_M], gripper="open")
        return log

    def set_base(spot):
        """The set-down block can land off the spot (2.6 cm once, and the next block slid off): build where it is read."""
        near = [b for b in _read(api) if _d(b["xy"], spot) < SPOT_NEAR]
        return min(near, key=lambda b: _d(b["xy"], spot))["xy"] if near else spot

    def onto_base(pick, base, level, now, try_top=False):
        """Carry ``pick`` onto the base, through the middle when no single arm reaches both."""
        others = [b["xy"] for b in now]
        if carry_arm(pick, base) is None:  # through the middle: its own arm sets it down at x = 0, beside the base's y
            stage = [0.0, min(base[1], STAGE_Y_MAX)]
            if any(_d(b["xy"], stage) < SPOT_NEAR for b in now):
                stage = [0.0, stage[1] - STAGE_SHIFT]
            own = "left" if pick[0] < 0 else "right"
            log = place(pick, stage, 0, own, others, try_top)
            log["staged"] = True
            r = api.move_to(own, {"position": HOME[own], "quaternion_wxyz": START_Q}, gripper="open")  # out of the other arm's way
            log["moves"].append({"tag": "clear", "reached": r["reached"], "rows": r["rows"],
                                 "err_m": round(float(r["ik_error"]["position_m"]), 4), "refused": r["refused"], "blocked": r["blocked"]})
            now = _read(api)
            near = [b for b in now if _d(b["xy"], stage) < STAGE_NEAR]
            pick = min(near, key=lambda b: _d(b["xy"], stage))["xy"] if near else stage
            others, try_top = [b["xy"] for b in now], False
        return place(pick, base, level, carry_arm(pick, base) or pick_arm(pick, base), others, try_top)  # as the scripted skill: the
                                                                                                      # midpoint's arm

    out["cleared"] = []
    for arm in ("left", "right"):  # both arms home before reading (see the module's text)
        now = [float(v) for v in api._tcp(arm)]
        if math.dist(now, HOME[arm]) < HOME_NEAR:
            continue
        log = {"arm": arm, "from": [round(v, 4) for v in now], "moves": []}
        out["cleared"].append(log)
        if now[2] < Z_OVER_PAIR:
            q_now = [float(v) for v in api._state()["eef"][arm]["quaternion_wxyz"]]
            move(log, arm, "rise", [now[0], now[1], Z_OVER_PAIR], q=q_now)
        move(log, arm, "home", HOME[arm], q=START_Q)
    seen = _read(api)
    out["first_read"] = _brief(seen)
    if len(seen) == 2:  # a pair and a block (see the module's text): everything to the spot, each pick from the top first
        xys = [b["xy"] for b in seen]
        spot, arm, first_xy = build_spot(xys)
        out["plan"] = {"mode": "two_reads", "spot": spot, "spot_arm": arm}
        place(first_xy, spot, 0, arm, xys, try_top=True)
        base = set_base(spot)
        out["plan"]["base"] = base
        sources = [first_xy] + [x for x in xys if x is not first_xy]
        level = 1
        while level <= 2:
            now = _read(api)
            off = [b for b in now if _d(b["xy"], base) > OFF_BASE]
            near = next(([b for b in off if _d(b["xy"], s) < SOURCE_NEAR] for s in sources
                         if any(_d(b["xy"], s) < SOURCE_NEAR for b in off)), None)
            if not near:
                break
            source = next(s for s in sources if any(_d(b["xy"], s) < SOURCE_NEAR for b in off))
            pick = min(near, key=lambda b: _d(b["xy"], source))["xy"]
            onto_base(pick, base, level, now, try_top=True)
            level += 1
        out["plan"]["levels"] = level - 1
        out["after"] = _brief(_read(api))
        return "placed"
    if len(seen) < 3:
        raise _Stop("blocks_not_seen")
    found = sorted(sorted(seen, key=lambda b: -b["score"])[:3], key=lambda b: b["xy"][0])
    base = found[1]["xy"]
    rest = [found[0], found[2]]
    out["plan"] = {"base": base}
    if abs(base[0]) < HIGH_X:  # too near the middle for a level-2 carry: set a base down SPOT_X out first
        spot, arm, first_xy = build_spot([b["xy"] for b in found])
        place(first_xy, spot, 0, arm, [b["xy"] for b in found])
        rest = [b for b in found if b["xy"] is not first_xy]
        base = set_base(spot)
        out["plan"].update(base=base, spot=spot, moved_base_from=first_xy, spot_arm=arm)
    order = sorted(rest, key=lambda b: _d(b["xy"], base))
    out["plan"]["order"] = [b["xy"] for b in order]
    for level, planned in enumerate(order, start=1):
        now = _read(api)  # the block may have been nudged: the read nearest the plan, off the stack
        cands = [b for b in now if _d(b["xy"], base) > OFF_BASE]
        pick = min(cands, key=lambda b: _d(b["xy"], planned["xy"]))["xy"] if cands else planned["xy"]
        onto_base(pick, base, level, now)
    after = _read(api)
    out["after"] = _brief(after)
    return "placed"
