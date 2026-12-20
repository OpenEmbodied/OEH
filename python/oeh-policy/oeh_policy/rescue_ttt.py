"""play_tic_tac_toe's interface for a program (exp/play_tic_tac_toe-r1, round 1): ``ring_to_cell_obs`` moves a ring that lies on the
board off its cell's centre onto the centre of a free cell, then sends both arms to their start poses so the opponent can move.

A tool a program calls when it chooses to: it does not decide when, or whether the ring counts. It reads ``api.locate('board')``'s ``ttt``
(oeh_policy.perception.ttt_locate, the head camera: board, cells, rings, crosses) and the arms' own state, nothing else: no truth, no task
check. It returns what it read and did: ``status``, the ring, the cell, the moves, ``before`` and ``after`` (the ring's distance from the
cell's centre as read), ``rows``.

Why (round 0, ladder-L3LR-ttt-r0, 6 development episodes): OpenWAM let its first ring go 2.4 to 5 cm from the far-middle cell's centre in 5
of 6 (read on step 95 by the board locate; the official check had all five off 1.5 cm). The opponent moves only once a piece is within 1.8 cm
of a cell's centre and both arms are back, so the game stalled; Review's corrections took about 50 to 300 rows and left the ring 1.5 cm off in one
(l1). Rings 2 to 5 were set within 1 cm in every episode. OpenWAM's own ring grasps (round 0, read from its commands: 19 grasps of
a ring at its start place) close with the tool centre 1.2 to 6.9 mm from the ring's centre (median about 3 mm) at 0.776-0.780 on the
table, its wrist tilted as Q below; its regrasps of a ring on the board closed at 0.795-0.801. Its one first ring that counted was let go
with the tool centre at 0.80 (about 2 cm above the board's top).

What it does:

- both arms to their start poses first (rising to Z_CLEAR first when lower), so the head camera sees the whole board;
- read; the ring to move is the one named by ``cell`` (the ring nearest that cell's centre) or, without it, the ring on the board
  farthest from its nearest cell's centre; when that is CENTRE_OK or less it returns already_centred and moves nothing;
- the cell: ``cell`` when given, else the cell nearest the ring with no other piece within OCCUPIED_M of its centre;
- the arm: the side of the ring and cell's midpoint (left when it is within MIDDLE_M of x = 0, as OpenWAM takes the middle column);
- pick: above the ring at Z_CLEAR, down to Z_GRASP, close, lift; the ring's offset from the measured tool centre at the close is kept;
- place: carry over the cell (less that offset), lower to Z_PLACE + LOW_ABOVE, correct up to FINE_TRIES times on the measured tool
  centre (a command past the target by the residual) until within FINE_M, lower to Z_PLACE, open, rise RISE_M, start pose;
- read again (after); once more when the ring is still over CENTRE_OK off and rows remain (attempts at most ATTEMPTS).
"""
from __future__ import annotations

import math

from .rescue_fold import _Stop, _run  # the same run frame (budget, refusals) and stop as the fold and stack programs

SKILL_ROWS = 220
HOME = {"left": [-0.30, -0.202, 0.922], "right": [0.30, -0.202, 0.922]}
START_Q = [0.7071, 0.0, 0.0, 0.7071]
Q = {"left": [0.7491, -0.2506, 0.4324, 0.4349], "right": [0.4364, -0.428, 0.2454, 0.7524]}  # OpenWAM's own ring grasp wrists (round 0)
BOARD_TOP = 0.781
Z_GRASP = 0.7775 + (BOARD_TOP - 0.765)  # OpenWAM's table grasp, on the 1.6 cm board
Z_PLACE = 0.7965          # the held ring's bottom 2.5 mm over the board (it hangs 1.25 cm under the tool centre)
Z_CLEAR = 0.84            # 4.9 cm over the board's top: the fingertips clear a lying ring or cross
LOW_ABOVE = 0.012
RISE_M = 0.05
CENTRE_OK = 0.006         # read within this of the centre: left alone (round 0: the counted first ring read 6.3 mm, l1's corrected 14.8)
OCCUPIED_M = 0.035        # another piece this near a cell's centre takes it
MIDDLE_M = 0.01
HOME_NEAR = 0.03
HELD_OPENING = 0.05       # as rescue_store / rescue_stack: under a closed command the opening is 0 on nothing, above this on something
FINE_M, FINE_TRIES = 0.002, 2
ATTEMPTS = 2
TOL_M = 0.003             # move_to's tolerance on the legs that set the ring's place (the sim's arm ends within 2.5 mm: stack round 8)
NEAR_RING_M = 0.06        # with ``cell``: the ring read nearest it, within this


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ring_to_cell_obs(api, cell=None, budget=SKILL_ROWS):
    """Move a ring lying off its cell's centre onto a free cell's centre, then both arms to their start poses (see the module's text)."""
    if cell is not None and (type(cell) is not int or not 0 <= cell <= 8):
        raise ValueError("cell is an integer 0..8 (cell k: column k % 3 along +x, row k // 3 along +y), or None")
    return _run(api, budget, lambda out: _body(api, out, cell), skill="ring_to_cell_obs")


def _brief(reading):
    if reading is None:
        return None
    reading = reading["ttt"]
    return {"rings": [{k: r.get(k) for k in ("xy", "cell", "offset_m")} for r in reading.get("rings", []) if r.get("on_board")],
            "crosses": [{k: c.get(k) for k in ("xy", "cell")} for c in reading.get("crosses", []) if c.get("on_board")],
            "board": reading.get("board")}


def choose(reading, cell=None):
    """(ring, target cell index) or a status string. Pure: the reading's ``ttt`` only."""
    rings = [r for r in reading.get("rings", []) if r.get("on_board")]
    if not rings:
        return "no_ring_on_board"
    cells = reading["cells"]
    if cell is not None:
        near = [r for r in rings if _d(r["xy"], cells[cell]["xy"]) < NEAR_RING_M]
        if not near:
            return "no_ring_near_cell"
        ring = min(near, key=lambda r: _d(r["xy"], cells[cell]["xy"]))
        if _d(ring["xy"], cells[cell]["xy"]) <= CENTRE_OK:
            return "already_centred"
        target = cell
    else:
        ring = max(rings, key=lambda r: r["offset_m"])
        if ring["offset_m"] <= CENTRE_OK:
            return "already_centred"
        target = None
    others = [p["xy"] for p in reading.get("rings", []) + reading.get("crosses", []) if p.get("on_board") and p is not ring]
    free = [c["index"] for c in cells if all(_d(o, c["xy"]) > OCCUPIED_M for o in others)]
    if target is None:
        if not free:
            return "no_free_cell"
        target = min(free, key=lambda k: _d(ring["xy"], cells[k]["xy"]))
    elif target not in free:
        return "cell_taken"
    return ring, target


def arm_for(ring_xy, cell_xy):
    mid = (ring_xy[0] + cell_xy[0]) / 2
    return "left" if mid < MIDDLE_M else "right"


def _body(api, out, cell):
    out.update(cleared=[], attempts=[], before=None, after=None, cell=None, arm=None)

    def move(log, arm, tag, xyz, gripper="keep", q=None, tol=None):
        kw = {} if tol is None else {"tolerance_m": tol}
        r = api.move_to(arm, {"position": [float(v) for v in xyz], "quaternion_wxyz": q or Q[arm]}, gripper=gripper, **kw)
        log["moves"].append({"tag": tag, "reached": r["reached"], "rows": r["rows"], "err_m": round(float(r["ik_error"]["position_m"]), 4),
                             "refused": r["refused"], "blocked": r["blocked"]})
        return r

    def home(arm, log):
        now = [float(v) for v in api._tcp(arm)]
        if math.dist(now, HOME[arm]) < HOME_NEAR:
            return
        if now[2] < Z_CLEAR:
            q_now = [float(v) for v in api._state()["eef"][arm]["quaternion_wxyz"]]
            move(log, arm, "rise", [now[0], now[1], Z_CLEAR], q=q_now)
        move(log, arm, "home", HOME[arm], q=START_Q)

    for arm in ("left", "right"):
        log = {"arm": arm, "moves": []}
        home(arm, log)
        if log["moves"]:
            out["cleared"].append(log)
    for attempt in range(ATTEMPTS):
        reading = api.locate("board")
        if reading is None:
            raise _Stop("board_not_seen" if attempt == 0 else "board_not_seen_after")
        if attempt == 0:
            out["before"] = _brief(reading)
        else:
            out["after"] = _brief(reading)
        picked = choose(reading["ttt"], cell if cell is not None else out["cell"])
        if isinstance(picked, str):
            return picked if attempt == 0 else "placed"
        ring, target = picked
        cell_xy = reading["ttt"]["cells"][target]["xy"]
        arm = arm_for(ring["xy"], cell_xy)
        out.update(cell=target, arm=arm)
        log = {"arm": arm, "ring_xy": ring["xy"], "ring_offset_m": ring["offset_m"], "cell": target, "cell_xy": cell_xy, "moves": []}
        out["attempts"].append(log)
        rx, ry = ring["xy"]
        move(log, arm, "above_ring", [rx, ry, Z_CLEAR], gripper="open")
        move(log, arm, "down_ring", [rx, ry, Z_GRASP], gripper="open", tol=TOL_M)
        api._hold(4, gripper="closed", arm=arm)
        opening = float(api._state()["eef"][arm]["gripper_opening"])
        log["opening"] = round(opening, 3)
        tcp = [float(v) for v in api._tcp(arm)]
        if opening <= HELD_OPENING:
            api._hold(2, gripper="open", arm=arm)
            move(log, arm, "rise_empty", [tcp[0], tcp[1], Z_CLEAR], gripper="open")
            home(arm, log)
            raise _Stop("not_held")
        off = [rx - tcp[0], ry - tcp[1]]
        log["held_offset_m"] = [round(v, 4) for v in off]
        move(log, arm, "lift", [tcp[0], tcp[1], Z_CLEAR], gripper="closed")
        goal = [cell_xy[0] - off[0], cell_xy[1] - off[1]]
        move(log, arm, "carry", [goal[0], goal[1], Z_CLEAR], gripper="closed")
        cmd = list(goal)
        move(log, arm, "lower", [cmd[0], cmd[1], Z_PLACE + LOW_ABOVE], gripper="closed", tol=TOL_M)
        for _ in range(FINE_TRIES):  # a command past the target by what the arm still lacks
            now = [float(v) for v in api._tcp(arm)]
            miss = [goal[0] - now[0], goal[1] - now[1]]
            if math.hypot(*miss) <= FINE_M:
                break
            cmd = [cmd[0] + miss[0], cmd[1] + miss[1]]
            move(log, arm, "fine", [cmd[0], cmd[1], Z_PLACE + LOW_ABOVE], gripper="closed", tol=TOL_M)
        move(log, arm, "set_down", [cmd[0], cmd[1], Z_PLACE], gripper="closed", tol=TOL_M)
        api._hold(3, gripper="open", arm=arm)
        now = [float(v) for v in api._tcp(arm)]
        log["released_tcp"] = [round(v, 4) for v in now]
        move(log, arm, "rise", [now[0], now[1], now[2] + RISE_M], gripper="open")
        home(arm, log)
    reading = api.locate("board")
    out["after"] = _brief(reading)
    return "placed"
