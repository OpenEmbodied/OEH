"""Review ladder L3: the skill surface's primitives on the rescue cell's api (``review.rescue_skills``).

Ported from exp/skill-surface fc4303cb (``oeh_policy.skill_surface``, library skills ``regrasp`` and ``box_approach``); the
design and what differs is experiments/review-ladder/L3/skill-merge.md. The code runs in the cell worker, synchronously as
it did there: every read and every motion is one RPC the host decides on (``review_rescue_cell.RescueCell``), one primitive
per packet, so the worker gains computation and no motion authority. ``_RescueApi`` itself does not change.

Absent the key, or with ``enabled: false``, nothing here is imported by a cell and no name is added to anything.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import traceback

import numpy as np

from . import rescue_arrange, rescue_fasten, rescue_fold, rescue_hang, rescue_pour, rescue_stack, rescue_store, rescue_toast, rescue_ttt
from .code_execution.planner_cells import _RescueApi
from .review import _unit, angle_between, quat_from_rotvec, quat_mul, rotvec_between
from .sim_truth import TCP_OFFSET, tool_center

KEYS = {"enabled", "primitives", "truth_in_cell", "model_cells", "pose_provider", "locate", "arrange_wrist_check", "arrange_home_wrist", "arrange_place_rows"}
PRIMITIVES = ("move_to", "regrasp", "box_approach", "grip_drag", "set_opening", "yaw_gate_place", "locate", "grip_drag_obs", "yaw_gate_place_obs2",
              "move_both", "hang_mug_obs", "restage_mug_obs", "place_in_opening", "verify_after_release",
              "rack_insert_obs", "laptop_check_obs", "headset_hang_obs", "fold_sleeve_obs", "fold_hem_obs", "stack_blocks_obs",
              "pour_into", "bottle_acquire", "pour_into_obs", "bottle_acquire_obs", "bottle_regrasp_obs",
              "place_digit_obs", "set_aside_digit_obs", "ring_to_cell_obs", "flip_digit_obs", "read_face_obs", "check_values_obs",
              "clear_view_obs", "arrange_all_obs", "read_values_obs", "nut_place_obs", "nut_seat_obs", "nut_pick_obs", "nut_move_obs", "fasten_all_obs")
# each skill's max_rows (fc4303cb; grip_drag: skillsurface 816c8532; yaw_gate_place: d5401da0; grip_drag_obs: skillsurface 827fe3ed; yaw_gate_place_obs2: 069d1075)
SKILL_ROWS = {"regrasp": 60, "box_approach": 80, "grip_drag": 300, "yaw_gate_place": 120, "grip_drag_obs": 400, "yaw_gate_place_obs2": 260,
              "hang_mug_obs": rescue_hang.SKILL_ROWS, "restage_mug_obs": rescue_hang.SKILL_ROWS,
              "place_in_opening": rescue_toast.SKILL_ROWS, "verify_after_release": rescue_toast.VERIFY_ROWS,
              "rack_insert_obs": rescue_store.SKILL_ROWS, "laptop_check_obs": rescue_store.CHECK_ROWS, "headset_hang_obs": rescue_store.HANG_ROWS,
              "fold_sleeve_obs": rescue_fold.SKILL_ROWS, "fold_hem_obs": rescue_fold.HEM_ROWS,
              "stack_blocks_obs": rescue_stack.STACK_ROWS,
              "pour_into": 300, "bottle_acquire": 120, "pour_into_obs": 300, "bottle_acquire_obs": 130, "bottle_regrasp_obs": 210,
              "place_digit_obs": rescue_arrange.CELL_ROWS, "set_aside_digit_obs": rescue_arrange.CELL_ROWS, "flip_digit_obs": rescue_arrange.CELL_ROWS,
              "read_face_obs": rescue_arrange.FACE_ROWS, "check_values_obs": rescue_arrange.VALUE_ROWS, "clear_view_obs": rescue_arrange.CLEAR_ROWS,
              "read_values_obs": rescue_arrange.CLEAR_ROWS,
              "arrange_all_obs": rescue_arrange.CELL_ROWS,  # a call is made of place_digit_obs calls (their rows each) and runs while the cell has rows
              "ring_to_cell_obs": rescue_ttt.SKILL_ROWS, "nut_place_obs": rescue_fasten.SKILL_ROWS, "nut_seat_obs": rescue_fasten.SEAT_ROWS, "nut_pick_obs": rescue_fasten.PICK_ROWS, "nut_move_obs": rescue_fasten.MOVE_ROWS, "fasten_all_obs": rescue_fasten.ALL_ROWS}
SKILL_MIN_ROWS = {"grip_drag": 80}  # may start on what a cell has left (one stage and the way home); the others need all their rows
# primitives that read only api.locate and the arm's own state, never truth or _poses, and write no skill record: under observed_only they run with
# review.sim_truth left out (user 2026-11-02: no round executes with truth read), api.locate then being the perception service
READ_NO_TRUTH = ("locate", "move_to", "move_both", "pour_into_obs", "bottle_acquire_obs", "bottle_regrasp_obs",  # pour 3beb5597; regrasp: pour round 3
                 "survey", "set_tool_down", "pick_place_into", "home_and_survey")  # sweep_blocks 79d535b5 (rescue_tabletop.py: cameras and the arm's state)
READ_NO_TRUTH += ("hang_mug_obs", "restage_mug_obs")  # hang_mugs (rescue_hang.py: the hang locate and the arm's state)
READ_NO_TRUTH += ("place_in_opening", "verify_after_release")  # make_toast (rescue_toast.py: api.locate and the arm's state)
READ_NO_TRUTH += ("rack_insert_obs", "laptop_check_obs", "headset_hang_obs")  # store_laptop (rescue_store.py: api.locate and the arm's state)
READ_NO_TRUTH += ("place_digit_obs", "set_aside_digit_obs", "flip_digit_obs", "read_face_obs", "check_values_obs", "clear_view_obs", "arrange_all_obs", "read_values_obs")  # arrange_largest_number (rescue_arrange.py: api.locate and the arms' state)
READ_NO_TRUTH += ("fold_sleeve_obs", "fold_hem_obs")  # fold_clothes (rescue_fold.py: the garment locate and the arms' state)
READ_NO_TRUTH += ("stack_blocks_obs",)  # stack_blocks (rescue_stack.py: the block locate and the arms' state)
READ_NO_TRUTH += ("ring_to_cell_obs",)  # play_tic_tac_toe (rescue_ttt.py: the board locate and the arms' state)
READ_NO_TRUTH += ("nut_place_obs", "nut_seat_obs", "nut_pick_obs", "nut_move_obs", "fasten_all_obs")  # fasten_screws (rescue_fasten.py: the bolt locate / the wrist reading and the arm's state)
POSE_PROVIDERS = ("truth",)  # the perception line adds "perception": L3/skill-merge.md
# what answers api.locate, on the host (oeh_policy.rescue_locate). "dev_stub" is the truth plus noise and delay: a development stand-in, not a
# result without the truth. The perception line adds its Locator behind the same api.locate.
# "dev_stub_independent" is pack's: each read drawn apart, front/back swapped now and then.
LOCATE_PROVIDERS = {"dev_stub": {"noise_seed", "case", "first_t_along_m"}, "dev_stub_independent": {"noise_seed", "flip_p", "front_local", "noise_m", "noise_deg"},
                    "perception": {"socket", "prime_label", "exclude_text"}}  # H-PT-g: the perception line's Locator as a service (oeh_policy.perception.locate_service)
# the confidence a reading needs before grip_drag_obs calls the block there (it acts on GDO_CONFIDENCE_MIN). H-PT-g round 1: every clear reading
# of the real locate scored 1.00, standard g0's false pass rested on readings of 0.57..0.64 that put the block on the pad. A provider not listed
# keeps the acting line, so the stub-backed levels run as before.
LOCATE_DONE_CONFIDENCE = {"perception": 0.9}
MAX_CELL_ROWS = 400
RPC_METHODS = ("truth", "poses", "skill_eef", "skill_hold", "skill_record")  # what a worker with skills may ask its host
# skill_memo: what a skill measured, kept on the host for a later program in the episode (review_rescue_cell._memo_reply); offered with these primitives
MEMO_PRIMITIVES, MEMO_KEYS = {"pour_into_obs", "bottle_acquire_obs", "bottle_regrasp_obs"}, ("pour_grasp", "pour_cup")
OPENING = {"set_opening", "yaw_gate_place", "yaw_gate_place_obs2", "rack_insert_obs", "nut_place_obs", "nut_seat_obs", "nut_pick_obs", "nut_move_obs", "fasten_all_obs"}  # these add skill_opening: a block without them keeps today's worker
YAW_GATES = ("yaw_gate_place", "yaw_gate_place_obs2")  # the primitives with the "yaw_gate" field: exact poses, keep as the ledger, no wrist_turn (L3/skill-merge.md)
TEMPLATES = Path(__file__).with_name("rescue_skill_templates.json")
TEMPLATES_SHA256 = "8015b56338c58169a3c8170bc3e0f8ca4e8e3935406066700c1d352c3cc12210"  # fc4303cb's grasp_templates.json
# Round 3 (experiments/review-ladder/L3/README.md): grasp templates per object and arm (medoids of the first lifts in 54 pack
# episodes' truth series) and the holding-reach table (max link z per 5 cm (x, y) cell while an arm carried an object).
TEMPLATES_V2 = Path(__file__).with_name("rescue_skill_templates_v2.json")
REACH_TABLE = Path(__file__).with_name("rescue_reach_table.json")
REACH_ARMS = Path(__file__).with_name("rescue_reach_arms.json")  # round 4: per-arm (x, y) cells the link was ever seen at
REACH_MARGIN_M = 0.02
HOLD_MAX = 0.75  # a gripper command at most this is a grip (fc4303cb's value; the guard's hold_grip uses its own 0.6)
STILL_M, STILL_RAD = 0.002, 0.01  # measured change below both over a primitive: the arm did not move
BLOCKED_AFTER = 2  # primitives in a row
# v2 (experiments/review-ladder/L3/README.md, H3e' round 2): the chain's steady tracking residual on the real Kernel path
# is 6-9 mm (L3K r3/r4: median 8.7-8.9 mm after a primitive, minimum 2 mm), so a 4 mm tolerance was never met and every
# hover leg spent its 16 primitives on a geometric tail. Tolerance 12 mm; a leg also stops when two primitives in a row
# gain less than NO_GAIN_M toward the goal (the residual floor is reached), keeping the rows for the next leg.
TOLERANCE_M = 0.012
NO_GAIN_M = 0.002
NO_GAIN_RAD = 0.02
NO_GAIN_AFTER = 2
WRIST_TURN_MAX_RAD = math.radians(170.0)  # a takeover program's rows are exempt from the guard's wrist_turn rule (bounds stay); a grasp from a home-like wrist needs ~150 deg (L3K3 r1)
MAX_WAYPOINTS = 8
MAX_ERROR = 400


def validate_rescue_skills(value, review: Mapping) -> dict:
    if not isinstance(value, Mapping) or set(value) - KEYS or "enabled" not in value:
        raise ValueError(f"review.rescue_skills takes {sorted(KEYS)}, with enabled")
    if type(value["enabled"]) is not bool:
        raise ValueError("review.rescue_skills.enabled must be boolean")
    out = {"enabled": value["enabled"], "primitives": value.get("primitives", []),
           "truth_in_cell": value.get("truth_in_cell", False), "model_cells": value.get("model_cells", False)}
    primitives = out["primitives"]
    if (not isinstance(primitives, list) or len(set(map(str, primitives))) != len(primitives)
            or set(primitives) - set(PRIMITIVES)):
        raise ValueError(f"review.rescue_skills.primitives must be distinct names of {list(PRIMITIVES)}")
    for key in ("truth_in_cell", "model_cells"):
        if type(out[key]) is not bool:
            raise ValueError(f"review.rescue_skills.{key} must be boolean")
    if "pose_provider" in value:  # copied only when written, so that a block without it keeps its hash
        if value["pose_provider"] not in POSE_PROVIDERS:
            raise ValueError(f"review.rescue_skills.pose_provider must be one of {list(POSE_PROVIDERS)}")
        out["pose_provider"] = value["pose_provider"]
    if "locate" in value:  # likewise
        out["locate"] = _validate_locate(value["locate"])
    if "arrange_wrist_check" in value:  # likewise; false: place_digit_obs leaves a digit the head reads level on its pad alone, no wrist look
        if type(value["arrange_wrist_check"]) is not bool:
            raise ValueError("review.rescue_skills.arrange_wrist_check must be boolean")
        out["arrange_wrist_check"] = value["arrange_wrist_check"]
    if "arrange_home_wrist" in value:  # likewise; false: the arrange skills send an arm home with its wrist still pointing down
        if type(value["arrange_home_wrist"]) is not bool:
            raise ValueError("review.rescue_skills.arrange_home_wrist must be boolean")
        out["arrange_home_wrist"] = value["arrange_home_wrist"]
    if "arrange_place_rows" in value:  # likewise; place_digit_obs's and set_aside_digit_obs's rows a call (default CELL_ROWS)
        rows = value["arrange_place_rows"]
        if type(rows) is not int or not rescue_arrange.CELL_ROWS <= rows <= rescue_arrange.SKILL_ROWS:
            raise ValueError(f"review.rescue_skills.arrange_place_rows must be {rescue_arrange.CELL_ROWS}..{rescue_arrange.SKILL_ROWS}")
        out["arrange_place_rows"] = rows
    if not out["enabled"]:
        return out
    observed = isinstance(review.get("takeover_program"), Mapping) and review["takeover_program"].get("observed_only") is True
    if not primitives and not observed:  # observed_only with no primitive: a program of the base api, no skill opened
        raise ValueError("review.rescue_skills.primitives must not be empty when enabled")
    if review.get("rescue_cell") is not True:
        raise ValueError("review.rescue_skills needs review.rescue_cell: its primitives run in rescue cells")
    truthless = (observed and "sim_truth" not in review and not set(primitives) - set(READ_NO_TRUTH)
                 and ("locate" not in primitives or out.get("locate", {}).get("provider") == "perception"))
    if (primitives or "sim_truth" in review) and not truthless and (not isinstance(review.get("sim_truth"), Mapping)
                                                                    or review["sim_truth"].get("scene") is not True):
        raise ValueError("review.rescue_skills needs review.sim_truth with scene: true: its primitives read the truth "
                         f"(only observed_only with no primitive, or only {list(READ_NO_TRUTH)} and the perception locate, runs without it)")
    guard = review.get("guard")
    if not isinstance(guard, Mapping) or guard.get("hold_grip") is not True or guard.get("even_eef") is not True:
        raise ValueError("review.rescue_skills needs review.guard.hold_grip and even_eef")
    if {"grip_drag_obs", "yaw_gate_place_obs2", "hang_mug_obs", "restage_mug_obs", "place_in_opening", "verify_after_release", "rack_insert_obs",
            "laptop_check_obs", "headset_hang_obs", "fold_sleeve_obs", "fold_hem_obs", "stack_blocks_obs",
            "pour_into", "bottle_acquire", "pour_into_obs", "bottle_acquire_obs", "bottle_regrasp_obs",
            "place_digit_obs", "set_aside_digit_obs", "ring_to_cell_obs", "flip_digit_obs", "read_face_obs", "check_values_obs", "arrange_all_obs", "read_values_obs", "nut_place_obs", "nut_seat_obs", "nut_pick_obs", "nut_move_obs", "fasten_all_obs"} & set(primitives) and "locate" not in primitives:
        raise ValueError("review.rescue_skills.primitives: grip_drag_obs, yaw_gate_place_obs2, hang_mug_obs, restage_mug_obs, place_in_opening, "
                         "verify_after_release, rack_insert_obs, laptop_check_obs, headset_hang_obs, fold_sleeve_obs, fold_hem_obs, stack_blocks_obs, "
                         "pour_into, bottle_acquire and their _obs versions, place_digit_obs, set_aside_digit_obs, ring_to_cell_obs, "
                         "flip_digit_obs, read_face_obs and check_values_obs need locate")
    if ("locate" in primitives) != ("locate" in out):
        raise ValueError("review.rescue_skills: the locate primitive and the locate block go together")
    if "locate" in primitives and review.get("rescue_progress") is not None:
        raise ValueError("review.rescue_skills: api.locate is either this primitive or review.rescue_progress's, not both")
    return out


def _validate_locate(value) -> dict:
    if not isinstance(value, Mapping) or value.get("provider") not in LOCATE_PROVIDERS or set(value) - LOCATE_PROVIDERS[value["provider"]] - {"provider"}:
        raise ValueError(f"review.rescue_skills.locate takes provider one of {list(LOCATE_PROVIDERS)} and that provider's keys")
    if type(value.get("noise_seed", 0)) is not int or not isinstance(value.get("case", ""), str):
        raise ValueError("review.rescue_skills.locate: noise_seed is an integer, case a string")
    if type(value.get("first_t_along_m", 0.0)) not in (int, float):
        raise ValueError("review.rescue_skills.locate.first_t_along_m must be a number")
    if any(type(value.get(key, 0.0)) not in (int, float) or value.get(key, 0.0) < 0 for key in ("noise_m", "noise_deg")):
        raise ValueError("review.rescue_skills.locate: noise_m and noise_deg are numbers of at least 0")
    if type(value.get("flip_p", 0.0)) not in (int, float) or not isinstance(value.get("front_local", {}), Mapping):
        raise ValueError("review.rescue_skills.locate: flip_p is a number, front_local maps labels to axes")
    if value["provider"] == "perception" and not (isinstance(value.get("socket"), str) and value["socket"]):
        raise ValueError("review.rescue_skills.locate: the perception provider needs its service socket path")
    if "prime_label" in value and not (isinstance(value["prime_label"], str) and value["prime_label"]):
        raise ValueError("review.rescue_skills.locate.prime_label is the first look's label, a non-empty string")
    if "exclude_text" in value and type(value["exclude_text"]) is not bool:
        raise ValueError("review.rescue_skills.locate.exclude_text must be boolean")
    return dict(value)


def config(cfg: Mapping) -> dict | None:
    """The block when enabled, else None."""
    value = cfg.get("review", {}).get("rescue_skills")
    return value if value and value.get("enabled") is True else None


def for_model(cfg: Mapping) -> bool:
    value = config(cfg)
    return bool(value and value["model_cells"])


def cell_row_limit(cfg: Mapping, default: int) -> tuple[int, int]:
    """(lowest, highest) ``review.rescue_cell_rows`` allowed: wider only when a model cell can call the primitives."""
    if not for_model(cfg):
        return 1, default
    program = cfg.get("review", {}).get("takeover_program")
    # takeover_program.max_cell_rows widens the ceiling for a level that needs one long program (its own range is checked there)
    highest = program["max_cell_rows"] if isinstance(program, Mapping) and type(program.get("max_cell_rows")) is int else MAX_CELL_ROWS
    rows = config(cfg).get("arrange_place_rows")
    return max((rows if rows is not None and p in ARRANGE_ROWS_PRIMITIVES else SKILL_ROWS.get(p, 1) for p in config(cfg)["primitives"]),
               default=1), highest


def load_templates_v2() -> dict:
    return json.loads(TEMPLATES_V2.read_text(encoding="utf-8"))["templates"]


def load_reach_table() -> dict:
    return json.loads(REACH_TABLE.read_text(encoding="utf-8"))


def load_reach_arms() -> dict:
    return json.loads(REACH_ARMS.read_text(encoding="utf-8"))


def arm_reaches(table: Mapping, arm: str, x: float, y: float) -> bool | None:
    """Whether ``arm``'s link was ever seen at this (x, y) cell or a neighbour (108 episodes); None without a table."""
    cells = ((table or {}).get("arms") or {}).get(arm)
    if not cells:
        return None
    cell = float(table.get("cell_m", 0.05))
    cx, cy = round(x / cell) * cell, round(y / cell) * cell
    return any(f"{cx + dx:.2f},{cy + dy:.2f}" in cells for dx in (-cell, 0.0, cell) for dy in (-cell, 0.0, cell))


def reach_max_z(table: Mapping, x: float, y: float) -> float | None:
    """The highest link z an arm was seen holding an object at this (x, y) cell or its 8 neighbours; None off the table."""
    cell = float(table.get("cell_m", 0.05)); grid = table.get("max_link_z") or {}
    best = None
    cx, cy = round(x / cell) * cell, round(y / cell) * cell
    for dx in (-cell, 0.0, cell):
        for dy in (-cell, 0.0, cell):
            z = grid.get(f"{cx + dx:.2f},{cy + dy:.2f}")
            if z is not None and (best is None or z > best):
                best = float(z)
    return best


def load_templates() -> dict:
    body = TEMPLATES.read_bytes()
    if hashlib.sha256(body).hexdigest() != TEMPLATES_SHA256:
        raise ValueError("rescue_skill_templates.json differs from the file its sha256 pins")
    return json.loads(body)


def source_methods(cfg: Mapping, model: bool) -> list[str]:
    """The api names a cell's source may use besides the base ones. ``model``: a model-written cell, which also needs
    ``truth_in_cell`` for ``api.truth``; a program cell's code is the harness's own."""
    value = config(cfg)
    return [*value["primitives"], *(() if model and not value["truth_in_cell"] else ("truth",))]


def worker_config(cfg: Mapping, model: bool, limits: Mapping) -> dict:
    """What a cell's worker gets (spawn arguments): the names its source may use, what it may ask, limits and templates."""
    opening = ("skill_opening",) if OPENING & set(config(cfg)["primitives"]) else ()
    locate = {"pose_locate": True} if "locate" in config(cfg)["primitives"] else {}  # a block without it keeps today's worker
    done = LOCATE_DONE_CONFIDENCE.get((config(cfg).get("locate") or {}).get("provider")) if locate else None
    if done is not None:
        locate["locate_done_confidence"] = done
    both = ("skill_eef2",) if {"move_both", "fold_hem_obs"} & set(config(cfg)["primitives"]) else ()  # a block without them keeps today's worker
    memo = ("skill_memo",) if MEMO_PRIMITIVES & set(config(cfg)["primitives"]) else ()  # ... nor without these
    return {**locate, "source_methods": source_methods(cfg, model),
            "rpc_methods": [*RPC_METHODS, *opening, *(("skill_locate",) if locate else ()), *both, *memo],
            "limits": {key: limits[key] for key in ("correction_max_translation_m", "correction_max_rotation_rad",
                                                    "row_max_translation_m", "row_max_rotation_rad")},
            "templates": load_templates(), "templates_v2": load_templates_v2(), "reach": load_reach_table(),
            "reach_arms": load_reach_arms()}


TOOL_TEXT = (
    " This cell's api also has: api.move_to(arm, {'position': [x, y, z], 'quaternion_wxyz': [w, x, y, z]}, gripper='keep', "
    "path=None) with the tool centre point's target (arm position + 0.15 m along the arm frame's x axis), any distance, "
    "returning reached, ik_error (the measured residual), blocked, rows; api.regrasp(object, arm) and "
    "api.box_approach(object, arm), which read the simulator truth, need 60 and 80 rows in steps, and return status, passed "
    "and measures. These measure their limits from the pose at each of their own steps, not from the cell start.")

TOOL_TEXT_OBSERVED_MOVE_TO = (
    " This cell's api also has: api.move_to(arm, {'position': [x, y, z], 'quaternion_wxyz': [w, x, y, z]}, gripper='keep', "
    "path=None) with the tool centre point's target (arm position + 0.15 m along the arm frame's x axis), any distance, "
    "returning reached, ik_error (the measured residual), blocked, rows; it measures its limits from the pose at each of its "
    "own steps, not from the cell start.")

TOOL_TEXT_MORE = {
    "move_both": (" api.move_both({'left': tcp_pose, 'right': tcp_pose}, gripper={'left': 'keep', 'right': 'keep'}) moves both arms at "
                  "once, each row carrying both, toward tool centre point targets as move_to does (an arm left out, or there already, "
                  "holds where it is); it returns, per arm, reached, ik_error and blocked, and rows."),
    "grip_drag": (" api.grip_drag(object, arm=None) grips the block with closed fingers just above the table, slides it flat "
                  "onto its pad, lets go, lifts and sends the arm home; it picks the arm when none is given, may use 300 rows, "
                  "needs at least 80 to start, and returns status, passed, measures and result.stop."),
    "set_opening": (" api.set_opening(arm, command, steps=2) tightens a grip the arm already holds to at least an opening command "
                    "and returns rows and refused; a grip already that tight stays as it is, at 0 rows. It cannot loosen a grip (gripper='open' lets go)."),
    "yaw_gate_place": (" api.yaw_gate_place(object, arm, front_local=[x, y, z], held_turn_deg=0.0) turns the held item in hand "
                       "to an accepted heading and places it in the box; front_local is its front axis in its own frame. It "
                       "needs 120 rows and returns status, passed and measures."),
    "locate": (" api.locate(label, cameras=None, near=None, crops=False) takes one observation of one object (near, when given, is "
               "[x, y, z], three numbers in metres), holds still for a few rows, and returns pos, yaw (both ways round, each with deg and score, best first), confidence, views and "
               "note, or None when it sees nothing; a reading with a hand near the object or moving is not worth having."),
    "grip_drag_obs": (" api.grip_drag_obs(object) slides the block flat onto its pad as grip_drag does, knowing only what api.locate "
                      "and the arms report; it needs 400 rows and returns status, passed, measures and result.stop."),
    "yaw_gate_place_obs2": (" api.yaw_gate_place_obs2(object, arm, others=[labels]) sets the held item down where the box and the others "
                            "leave room, reads it, picks it up again, turns it to an accepted heading and places it in the box, knowing only "
                            "what api.locate and the arm report; it needs 260 rows and returns status, passed, measures and result.outcome."),
    "pour_into": (" api.pour_into(arm, cup_kind='mug'|'goblet', heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0, cycles=1) pours from the "
                  "bottle the arm already holds: it reads the bottle and the cup, stands the bottle upright beside the cup, tilts it in stages to 160 degrees with the "
                  "mouth kept 1 to 5 cm behind the cup's mouth centre (against the pour heading) and 4 to 6 cm above its rim, holds at the steep stages, comes back "
                  "through 40 degrees (held 20 rows) to upright; cycles=2 tips and returns twice. The heading defaults to toward the middle from the arm's side (left "
                  "arm +x, right arm -x); the shifts move every mouth target (behind, left of the heading, up). Up to 300 rows, usually 200 to 250; returns status "
                  "(poured, not_held, no_cup_reading, blocked, dropped, budget_exhausted, refused), stages (each tilt and mouth_err_mm), max_tilt_deg, "
                  "rows_above_100, tilt_at_end_deg, cup_moved_m, opening_before, opening_after, rows, remaining_rows. It cannot see the liquid."),
    "bottle_acquire": (" api.bottle_acquire(arm=None) grasps the standing bottle round its body from the side and lifts it 5 cm: it reads the bottle, uses the arm on "
                       "the bottle's side unless one is given, comes in level from behind, closes, lifts and reads again. Up to 120 rows; returns status (held, "
                       "grip_miss, not_following, blocked, no_reading, budget_exhausted, refused), arm, opening_closed, opening_lifted, bottle_rise_m, hand_rise_m, "
                       "axis_in_link (pass it to pour_into), rows, remaining_rows."),
    "pour_into_obs": (" api.pour_into_obs(arm, cup_kind=None|'mug'|'goblet', heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0, cycles=1, "
                      "axis_in_link=None, mouth_in_link=None) is pour_into knowing only what api.locate and the arm report. Where the mouth sits in the hand comes from "
                      "mouth_in_link (bottle_acquire_obs returns it; not given, the numbers this episode's last bottle_acquire_obs measured for the same arm, if the bottle is seen to move with that hand: in that acquire, or now after a 3 cm rise, read where the grasp puts it; still_held says which) or, without them, from one reading of the bottle upright in the hand, standing or already lifted; "
                      "when that reading is too poor (the hand hides it), the hand lifts the bottle 4 cm and reads it again, and uses the reading if it is clear and "
                      "rose with the hand (bottle_reading.look); otherwise from a typical body grasp, several cm off when the grasp is not typical, with "
                      "bottle_reading.low_confidence (mouth_from says which: acquire, last_acquire, reading_standing, reading_held, reading_lifted, grasp_prior). The cup's mouth centre and rim "
                      "height come from one reading of the cup (its fitted shape; cup_kind None takes mug or goblet from it too, cup_reading says what it saw); "
                      "while the stream runs the cup is read again before each stage and the stream follows it if it slid (cup_track). "
                      "Readings under confidence 0.6 are not used, except a cup reading lying within 1.5 cm of a clear one read earlier in the same program (bottle_acquire_obs reads the cup first) while neither hand is within 10 cm of it, which counts as that cup untouched; with no clear one, a reading of 0.4 or more gets a second after the holding hand rises 4 cm, and two such readings within 1.5 cm, the hands 10 cm away, give their mean (cup_reading.agree says which). Each stage corrects the arm's measured pose against its target. Whatever stops it "
                      "part way, a tipped bottle is brought back upright first (stopped, way_back); an opening that shows the bottle has left the hand stops it at once "
                      "(status dropped); with too few rows for another stage the tilt ends there and the bottle comes back upright (cut_at_deg). Up to 300 rows; returns what pour_into returns plus mouth_from."),
    "bottle_acquire_obs": (" api.bottle_acquire_obs(arm=None) grasps the standing bottle round its body from the side, lifts it 5 cm, draws back 4 cm, and "
                           "reads the bottle again: follows is True when it is seen clearly and moved with the hand (moved_m against hand_moved_m), False when it is "
                           "seen still where it stood, None when not seen well enough (tipped in the hand, or hidden). Up to 130 rows; returns status (held, held_unverified when follows is None, grip_miss, "
                           "not_following, blocked, no_reading, low_confidence, budget_exhausted, refused), arm, opening_closed, opening_lifted, moved_m, hand_moved_m, axis_in_link and mouth_in_link (pass both "
                           "to pour_into_obs), cup_seen (it reads the cup first, before the hand nears it), rows, remaining_rows."),
    "bottle_regrasp_obs": (" api.bottle_regrasp_obs(arm) is for a bottle that hand already holds by a grasp no skill made (where the mouth sits in it is then "
                           "not known): it stands the bottle back on the table and grasps it again with bottle_acquire_obs. The set-down turns the bottle upright as a "
                           "typical body grasp holds it, keeps it 12 cm from the cup's reading, lowers it until the table stops it, opens, draws back and up, and reads the "
                           "bottle standing (set_down.status set_down, or set_down_unseen when that reading is under 0.6). Up to 210 rows; returns what bottle_acquire_obs "
                           "returns (axis_in_link and mouth_in_link for pour_into_obs; a later pour_into_obs on that arm uses them itself) plus set_down; with no "
                           "bottle in that hand, status not_held."),
    "place_digit_obs": (" api.place_digit_obs(value, pad, near=None, home=True) carries the digit you read as value onto pad number pad (0 is the leftmost, "
                        "smallest x), knowing only what api.locate and the arms report: it reads the pad and the digit at near [x, y], where you see it in the images "
                        "(required: the head camera's outlines do not tell 8, 9, 5 and 6, or 7 and 1, apart, so without near it returns need_near at once, "
                        "using no rows; a near up to 10 cm off still finds it), grips it from above at mid-height across its x axis, its waist (its y axis, its two ends, first for 2 and 8; the other if that misses), closes fully, lifts it clear and moves aside, and "
                        "calls it held only when the head camera no longer sees it where it lay (the opening is only an aid), turns it level on the way (its x axis to the world's), sets it on the pad, lets go, sends the arm back "
                        "where the episode began (home=False instead parks it beside the pad at its home height, out of the head camera's way; the arm stays there until something moves it, and the next carry starts from there; home=True sends both arms back, a parked one too), reads it again from the head camera and carries it once more if it is more than 1.2 cm off the "
                        "pad's centre or turned more than 30 degrees, or from wherever it is read if it fell on the way. A digit already read on that pad within 1.2 cm and 30 degrees "
                        "is left alone (already_placed) once the nearer hand's wrist camera, looking from above, agrees it is level (not for 0 and 8): the head camera reads a digit set down upside down (turned half round) as level, and the wrist camera tells the two apart; such a digit is turned level in two carries on the pad (about 290 rows). One on the pad but turned further is picked up there and set down level. A digit one arm cannot reach goes by the middle, one arm to the other. It does "
                        "not turn a digit over: before the first grip (and before calling one on its pad level) the wrist camera over it fits both faces, and a digit read face down "
                        "with confidence 0.6 or more is not gripped: status face_down, the hand parked beside, few rows used; then call flip_digit_obs on it and place_digit_obs again "
                        "(WallX turned digits face down in rounds 3-4; the head camera cannot tell). A weaker face reading is carried as before (not 1, 0, 8). Up to 400 rows, usually "
                        "120 to 250 a carry, 60 of them kept to send both arms home (opening the hand) if the rest run out; returns status (placed, already_placed, face_down, need_near, off_after_replace, grip_miss, slipped_in_carry, not_located, no_pad_reading, "
                        "not_seen_after, out_of_reach, budget_exhausted, refused), pad_xy, before and after (off_m, yaw_deg, turn_deg, face_up, "
                        "confidence, note, looks_placed, wrist_turn_deg), arms, opening_held, tries, rows, remaining_rows and log."),
    "set_aside_digit_obs": (" api.set_aside_digit_obs(value, near=None, home=True) carries the digit you read as value, at near [x, y] where you see it "
                            "(required, as for place_digit_obs), off the pads onto free table in front of the pads' row on its own arm's side: the nearest spot "
                            "at least 7 cm from every pad and 6 cm from every other digit read that one arm reaches, so a pad another digit belongs on is free "
                            "(a swap: set one aside, place the other, place the first). It grips and carries as place_digit_obs does. Up to 400 rows, usually "
                            "120 to 250; returns status (set_aside, still_on_a_pad, need_near, no_free_spot, not_located, grip_miss, not_seen_after, "
                            "budget_exhausted, refused), spot, after (pos, off_spot_m, nearest_pad_m), arms, rows, remaining_rows and log."),
    "arrange_all_obs": (" api.arrange_all_obs(reads=None) carries every digit onto its pad in one call, from wherever the scene stands. A hand that is "
                        "not open is first lowered to the table and opened there, so what it holds is set down, not dropped. With no reads it then reads "
                        "the digits itself (api.read_values_obs: both hands out of the head camera's view, every digit-shaped thing lettered on the head "
                        "image, and a separate model read of that image, about 20 to 40 s, giving each value and its place; the scripted rounds' read). "
                        "With reads {value: [x, y]} (every digit you read in the images and where; one in a hand: that hand's place) it uses yours. Then "
                        "check_values_obs(reads); with as many values as "
                        "pads, one place_digit_obs per digit, largest first onto pad 0, 1, ...: a digit lying where another is to land is set aside first, a "
                        "digit not placed gets a second call after the others. Last, with both hands out of the head camera's view, each digit is read at "
                        "its pad and one read more than 1.5 cm off is carried once more; both arms end where the episode began, open. It runs while the "
                        "program has rows (a carry usually 110 to 250, across the middle 250 to 400). Returns status (arranged, partial, values_short or "
                        "values_over: fewer or more values than pads, nothing carried: pass your own reads; read_failed, need_reads, no_pad_reading, refused), order, placed "
                        "({value: its last call's status}), left (values not on their pads), off_m ({value: read distance from its pad}), steps, rows and "
                        "remaining_rows."),
    "read_values_obs": (" api.read_values_obs() reads every digit's value and place for you: a hand holding something sets it down, both hands leave the "
                        "head camera's view, every digit-shaped thing the locate reads is lettered on the head image and a separate model call reads the "
                        "digit under each letter (about 20 to 40 s; about 30 to 60 rows). Returns status (read, read_failed), reads ({value: [x, y]}), twice "
                        "(a value it gave to two shapes), shapes, rows, remaining_rows and log. It does not check 1 against 7 or count the pads: "
                        "check_values_obs(reads) does."),
    "clear_view_obs": (" api.clear_view_obs() moves both hands out of the head camera's way: each wrist 45 cm out from the middle (15 cm further "
                       "out than where the episode began), at its height and heading, open and still. At the start the fingers stand between the head "
                       "camera and the near corners of the digits' area and hide part of what lies there. About 30 to 60 rows, up to 160; returns status "
                       "(cleared, not_cleared), arms ({arm: reached, residual_m}), rows, remaining_rows and log."),
    "check_values_obs": (" api.check_values_obs(reads) checks the values you read from the head image before you rank them: reads is {value: [x, y]}, "
                         "each digit you read and where. A value with a look-alike (1 and 7, 6 and 9) has both outlines fitted at its place in the head image; "
                         "a 6 or 9 is pending when yours fits nothing there or the look-alike fits clearly better; they are one outline turned half round, so a "
                         "pending 6 or 9 stays pending: read that block again in the image. Every 1 or 7 gets one more look from above with the nearer hand's "
                         "wrist camera (the head image does not tell them apart), which settles it when one outline fits clearly better (confirmed, or status "
                         "seen with seen_value), else pending. Other values are not checked. Fewer values than pads (one pad per digit): each digit shape none "
                         "of your reads is near gets a wrist look and its best value not read yet is added (status found). No rows without a 1 or 7 or a "
                         "missing value, about 80 a wrist look; the head camera reads with both hands out of its view (clear_view_obs), where they end; up to 300; returns status, values "
                         "({value: status confirmed, seen, pending, not_checked or found, seen_value, head and wrist fit scores}), reads (your reads with each "
                         "seen value in place of yours and each found one added), pending, count {pads, values}, rows, remaining_rows and log."),
    "read_face_obs": (" api.read_face_obs(value, near=None) tells which face of the digit you read as value, at near [x, y] (required), "
                      "is up: the nearer hand's wrist camera looks down at it from about 10 cm and both faces' outlines are fitted (a mirrored digit "
                      "is not a turned one, except 0 and 8). Use it before carrying or leveling a digit WallX may have turned over (rounds 3-4: "
                      "WallX turned three digits face down, and the head camera read all three face up). A wrist reading under 0.6 confidence is looked at once "
                      "more; still under it, the status is face_unknown. Turn a digit over only on face_down: face_unknown is not a reason to flip "
                      "(a flip costs about 190 rows and a wrong one turns a face-up digit over). About 55 to 95 rows, up to 180 (a hand that hides "
                      "the digit from the head camera is sent home first); returns "
                      "status (face_up, face_down, face_unknown, need_near, not_located, not_seen_by_wrist, out_of_reach, budget_exhausted), head, "
                      "wrist, rows, remaining_rows and log."),
    "flip_digit_obs": (" api.flip_digit_obs(value, near=None, home=False) turns the digit you read as value, lying face down at near [x, y] (required, "
                       "as for place_digit_obs), face up near where it lies: it grips it across, off centre toward the end away from its arm's base, "
                       "lifts it, turns it 100 degrees about the fingers' line so it stands on its other end, lowers it until it touches, lets go and "
                       "tips its top over with the closed fingertips; then it parks the arm beside (home=True: both arms home, about 40 rows more) and "
                       "looks for the digit where it should have fallen. It does not level or centre the digit: call place_digit_obs after it, with "
                       "the after position as near. It turns whatever you call it on, so call it only on a digit you judge face down: 0 and 8 need no "
                       "flip; the camera's face reading is wrong about 2 times in 5 either way, so judge the face from the images yourself. Tried on "
                       "real states: turned face up 5 of 9 when it had the rows; it takes about 180 to 250 rows, and place_digit_obs after it another "
                       "160 to 180, so both rarely fit in one program. Up to 400 rows; returns status "
                       "(flipped, still_face_down, face_unknown, need_near, not_located, out_of_reach, budget_exhausted, refused), "
                       "before, after, rows, remaining_rows and log."),
    "hang_mug_obs": (" api.hang_mug_obs(near, peg=None) hangs the mug standing upright near [x, y] on a peg, knowing only what api.locate and the "
                     "arms report: the arm on the peg's side that reaches the peg (right for pegs pointing +x) first holds its wrist camera over the mug looking down to read the "
                     "handle's heading, then pinches the wall opposite the handle from above, lifts it and "
                     "calls it held only when the head camera no longer reads a mug where it stood (the opening is only an aid), turns it on the way so "
                     "the handle points across the peg away from the robot, pitches the hand forward so the handle turns up over the body, brings the handle's hole outside the peg's tip on the peg's line, slides it "
                     "in, lowers it onto the peg, lets go, sends the arm back where the episode began and reads the mugs again. peg is a k from "
                     "api.locate('rack')['hooks']; only the pegs along the tree's x axis are offered (the check accepts no others); by default the "
                     "lowest free one on the arm's side. Up to 400 rows, usually 200 to 300; returns status (hung, not_on_peg, grip_miss, "
                     "slipped_after_lift, slipped_in_carry, not_located, not_upright, maybe_hanging (read against the tree's foot, maybe_hook, and the "
                     "wrist camera did not see it standing), restage_first (only the other arm reaches the mug: call api.restage_mug_obs(near, to=restage_to, "
                     "handle_deg=restage_handle_deg), then hang it from restage_to), no_rack_reading, out_of_reach, peg_not_offered, turn_too_far (restage it "
                     "with handle_deg=restage_handle_deg first), blocked_on_the_way_down, budget_exhausted, refused), arm, peg, before and after (pos, place, yaw, confidence, note), "
                     "opening_held, rows, remaining_rows and log. It has not yet run on the simulator."),
    "restage_mug_obs": (" api.restage_mug_obs(near, to=None, handle_deg=90.0) picks the mug standing upright near [x, y] the same way and sets it "
                        "down upright at to [x, y] (by default a free spot in front on the arm's side, where the task's layout starts mugs) with "
                        "the handle pointing handle_deg (90 is away from the robot), lets go, sends the arm back where the episode began and reads "
                        "it again: a mug OpenWAM can try again from a start it knows. Up to 400 rows, usually 150 to 250; returns status (restaged, "
                        "restaged_off, not_upright_after, not_seen_after, grip_miss, slipped_after_lift, not_located, not_upright, maybe_hanging, out_of_reach, "
                        "no_free_spot, turn_too_far, budget_exhausted, refused), to, before, after, off_m, rows and log."),
    "place_in_opening": (" api.place_in_opening(side=None, force=False, arm=None) sets the slice a closed hand holds into one of the toaster's two "
                         "openings, knowing only what api.locate and the arms report: side is 'right' (the opening at larger x) or 'left'; without "
                         "it the opening read free (nearer the hand when both are); an opening read occupied is refused unless force. It reads the "
                         "slice in the hand on the fingers' pinch plane, turns the hand so the slice stands upright along the opening, brings it "
                         "over the opening, lowers it in 8 mm steps until the arm stops following or the slice reaches the floor (stopped at the "
                         "rim: up, a few mm along or across, down again), backs off 3 mm, lets go, lifts the hand 15 cm straight up and reads the "
                         "opening again. Up to 260 rows, usually 120 to 200; returns status (placed, placed_high, not_in_slot, placed_unverified, "
                         "side_occupied, both_occupied, not_holding, no_toaster_reading, turn_too_far, slipped_in_carry, budget_exhausted, "
                         "refused), arm, side, slot_read (both openings before: occupied, fill), held (the slice as read: tilt_deg, below_tcp_m), "
                         "slice_assumed, turn_deg, descents, stop_z, bottom_z, above_floor_m, high, verify (verdict in_slot, high, fallen, empty "
                         "or unknown; unknown is not in_slot), rows and log. It has not yet run on the simulator."),
    "verify_after_release": (" api.verify_after_release() reads, with the hands still, what each opening holds: slots (side, verdict in_slot, high "
                             "(bread standing higher than a slice resting on the floor: caught at the rim or on another), empty or unknown, "
                             "fill, top_seen_z, seat_top_z) and loose slices seen elsewhere; up to 40 rows, no motion."),
    "rack_insert_obs": (" api.rack_insert_obs(arm=None) sets the closed laptop a hand holds upright into the rack's slot, knowing only what "
                        "api.locate and the arms report: it carries the hand over the slot 15 cm over the walls' tops keeping its orientation, "
                        "reads the held laptop's heading against the slot from that arm's wrist camera and turns the hand about the vertical "
                        "until within 0.4 degrees (the closed laptop is 13.5 mm thick, the slot's mouth 14 mm), lowers it in 5 mm steps until "
                        "the arm stops following (stopped on the walls' tops: up, the heading again, 2 or 4 mm across, down again), lets go in "
                        "place, lifts the hand 12 cm straight up and reads the laptop from the head camera. It does not send the hand home. "
                        "Up to 300 rows, usually 120 to 220; returns status (stored, not_standing, released_unverified, "
                        "released_high_unverified, misaligned (the laptop still held over the rack), slot_not_seen, not_holding, "
                        "no_rack_reading, slipped_in_carry, turn_too_far, budget_exhausted, refused), arm, rack, rel_yaw_deg (each reading), "
                        "turns, held, descents (over_tops_m where each stopped), stop_over_tops_m, verify (verdict standing, at_rack_not_upright, "
                        "elsewhere or unknown; place, fit), rows and log. It has not yet run on the simulator."),
    "fasten_all_obs": (" api.fasten_all_obs() does the whole task in one call, from any state: a closed hand sets down what it holds on the free "
                       "strip in the middle (a hand closed on a nut that is on a bolt opens there), both hands go to their start poses, the head camera gives each colour's nut and bolt (a colour whose nut is not "
                       "seen apart from its bolt is left alone), then for each colour the hand on the bolt's side picks the nut (a nut out of "
                       "that hand's reach first goes through the free strip in the middle with the other hand), reads it over its bolt from "
                       "the wrist camera and puts it on as api.nut_seat_obs does; at the end both hands open and go back to their start poses. "
                       "260 to 300 rows a nut, 480 to 540 with a hand-over; returns status (done, or partly with nuts: {colour: status}), "
                       "rows, remaining_rows."),
    "nut_pick_obs": (" api.nut_pick_obs(arm, colour, near=None) picks the nut of that colour up from the table with that hand and holds it "
                     "over its bolt, ready for api.nut_seat_obs(arm, colour). The places come from the first head frame (api.locate('parts')); "
                     "near=[x, y] gives the nut's place when it has moved since the start. The hand opens, turns its tool down over the "
                     "nut, reads the nut from its wrist camera (to half a millimetre), grips it, lifts and carries it. Use the hand on the "
                     "bolt's side (left for a bolt at x < 0) and only for a nut that hand reaches (within 0.485 m of its base: left "
                     "[-0.3, -0.45], right [0.3, -0.45]). Up to 200 rows, usually about 100; returns status (holding_over_bolt; missed when "
                     "the fingers closed on nothing; no_nut_reading; no_parts_reading), rows, remaining_rows."),
    "nut_move_obs": (" api.nut_move_obs(arm, colour, near=None) is for a nut whose bolt is on the other side, out of that bolt's hand's "
                     "reach: the hand on the nut's side picks it up as api.nut_pick_obs does, sets it down upright on the free strip in the "
                     "middle of the table ([0, -0.15]) and parks on its own side, open. Then the other hand takes it with "
                     "api.nut_pick_obs(other_arm, colour, near=[0, -0.15]). Up to 200 rows, usually about 105; returns status (set_down; "
                     "missed; no_nut_reading), rows, remaining_rows."),
    "nut_seat_obs": (" api.nut_seat_obs(arm, colour) puts the nut that hand holds onto its bolt (colour is red, blue, pink, yellow or white, "
                     "the nut's and its bolt's). Call it while the hand holds the nut upright roughly over its bolt (within about 2 cm, "
                     "the nut 6 to 8 cm above the bolt's tip). It reads where the nut is over the bolt from that hand's wrist camera "
                     "(to about half a millimetre; it needs no head-camera reading), holds the nut 4 mm off the bolt's axis just over "
                     "the tip, lets go so that the nut hooks the tip, closes again (which rights it and lets it slide down), turns it "
                     "two more strokes, then opens and lifts 6 cm. Up to 400 rows, usually about 200; returns status (done; no_wrist_reading when the bolt is not in the "
                     "wrist camera's view: move the nut over the bolt and call again; not_holding; refused), rows, remaining_rows and a "
                     "log of its readings. It does not pick the nut up and cannot tell an upside-down nut."),
    "nut_place_obs": (" api.nut_place_obs(arm, colour) puts the nut that hand holds onto its bolt so that letting go seats it: it reads "
                      "the bolt's xy from the head camera (api.locate('bolt_<colour>'), kept from the episode's first observation; colour is "
                      "red, blue, pink or yellow, the nut's), takes the held nut's xy from the arm (the nut sits 150 mm along the hand's x "
                      "axis), moves the hand by the difference at its current height, lowers it to a fixed height where the nut's bottom hangs "
                      "a few millimetres over the bolt tip (it never presses on the tip), opens the gripper over 14 rows so the nut drops "
                      "onto the tip, holds, then rights a nut left leaning on the tip (fingers over the bolt, closed halfway, pressed 7 mm "
                      "down, opened), lifts 6 cm. Within "
                      "about 9 mm of the bolt a released nut self-centres onto the shank; from 11 mm it tumbles off and lands upside down, "
                      "and an upside-down nut threaded on never counts. Up to 200 rows, usually 70 to 110; returns status (released, "
                      "not_holding, no_bolt_reading, bolt_too_far, below_stop_height, budget_exhausted, refused), bolt (the reading), "
                      "delta_mm, hover (reached, or blocked when something stopped the hand first), est_clear_mm, righting (how, "
                      "pressed_mm), rows and log. It does not tighten and does not check the seat; let OpenWAM tighten afterwards."),
    "laptop_check_obs": (" api.laptop_check_obs() reads, with the hands still, the rack and the laptop: status standing (at the rack, the "
                         "upright outline fits best), at_rack_not_upright, elsewhere (laptop.place: hand, stand, table) or unknown; up to 30 "
                         "rows, no motion."),
    "headset_hang_obs": (" api.headset_hang_obs() hangs the headphones the left hand holds over their stand (the cups straddling the saddle, "
                         "as WallX brings them) onto the cradle, knowing only what api.locate and the arms report: the cradle from the stand's "
                         "post (api.locate('pole'), kept from the episode's start), the band's bridge across the cradle from the side, by the "
                         "free right hand's wrist camera held beside the stand (api.locate('headset_side')), else from the head camera. The "
                         "right hand goes there first when it is open, aimed at the band as the head camera reads it, and back home at the end. It reads at the hand-over, moves the hand "
                         "across by that (1.5 cm up) and, when the head camera reads it over 2.5 cm along the saddle, back along by 1.5 cm; it "
                         "lowers the hand 1 cm at a time until the band stops following it for two steps on the head camera (resting on the "
                         "saddle; the arm stopping counts only right after a step the band did not follow), reads again; within 1 cm it lets go "
                         "in place, else up, across by at most 1.5 cm and down to rest again (twice at most). A pass whose arm stopped with the "
                         "band never seen resting moves nothing across; every pass so, it lets go if the side view reads it within 1 cm (held up on the "
                         "saddle), else goes back up still holding (not_rested). Let go, it "
                         "lifts the hand 8 cm and reads the band near the cradle, else the headphones on the table. It does not turn the left "
                         "hand or send it home. Up to 380 rows; returns status (on_stand, not_on_stand, released_unread, not_holding, "
                         "no_stand_reading, not_over_stand, no_headset_reading, not_at_stand, not_rested, refused, budget_exhausted), view "
                         "(whether the side view was used), passes (each read's across_m and across_from, each rest's steps), after, rows."),
    "fold_sleeve_obs": (" api.fold_sleeve_obs(side, arm=None) lays the side ('left' or 'right') sleeve on the opposite chest, knowing only what "
                        "api.locate('garment') and the arm report: the hand opens, the garment is read where the hand is (if the garment is not seen "
                        "or the hand is within 8 cm of the cuff read, the hand first lifts and goes to the start pose and it is read again), the "
                        "hand goes down on the cuff (the garment's farthest end on that side), closes, lifts it 3 cm, carries it to the opposite "
                        "chest (fixed from the attempt's first reading of the garment), lowers, opens, rises 6 cm and reads the garment again. It "
                        "does not send the arm home. Up to 160 rows, usually about 70; returns status (read, garment_not_seen, garment_not_seen_after, "
                        "budget_exhausted, refused), side, arm, cleared_view, before and after (sides: reach_m and tip_xy per side; y_span; area_px), "
                        "tip_xy, target_xy, moves (reached per move), rows and remaining_rows. api.locate('garment') returns garment.sides, y_span, "
                        "frame and first (the attempt's first reading's reach per side and y_span)."),
    "fold_hem_obs": (" api.fold_hem_obs() folds the hem up with both hands at once, knowing only what api.locate('garment') and the arms "
                     "report: both hands open; unless both are at the start pose (within 5 cm), both lift and go there first so that no arm hides "
                     "a corner; the garment is read, both hands go down 2.5 cm in from the hem's two corners, "
                     "close, lift, carry them up the garment by 0.65 of the attempt's first reading's span (toward the collar, the shoulders' "
                     "side), lower, open, rise 6 cm and read the garment again. It does not send the arms home. Up to 160 rows; returns status "
                     "(read, garment_not_seen, garment_not_seen_after, budget_exhausted, refused), cleared_view, before and after (as "
                     "fold_sleeve_obs, plus hem: corner_xy per side), corners_xy, grasp_xy, target_xy, moves (reached per arm per move), rows "
                     "and remaining_rows. api.locate('garment') also returns garment.hem (corner_xy and across_m per side, low_m)."),
    "stack_blocks_obs": (" api.stack_blocks_obs() stacks the three blocks, knowing only what api.locate('blocks') and the arms report: the blocks "
                         "are read; the middle one along x is the base and the other two go on it, nearest first. When the base lies within 15 cm "
                         "of the middle (x = 0), the block nearest a spot 22 cm out on the side with more blocks is first set there and becomes the "
                         "base. Each block is picked from a fresh read with the wrist straight down (above, down, close, lift, carry, lower, open, "
                         "rise 6 cm); a block that neither arm can carry to the base is first set down in the middle by its own arm, which then "
                         "goes to the start pose, and the other arm carries it on. It does not send the arms home. Up to 300 rows, usually 180 to "
                         "240; returns status (placed, blocks_not_seen, budget_exhausted, refused), first_read, plan (base, spot, order), "
                         "placements (arm, block_xy, onto_xy, level, staged, moves with reached per move), after, rows and remaining_rows. "
                         "api.locate('blocks') returns blocks (xy, across_m, score per block seen) and other_boxes."),
    "ring_to_cell_obs": (" api.ring_to_cell_obs(cell=None) moves a ring lying on the board off its cell's centre onto the centre of a free "
                         "cell, knowing only what api.locate('board') and the arms report: both arms first go to their start poses; the board "
                         "is read; the ring is the one nearest cell (0..8: column cell % 3 along +x, row cell // 3 along +y, so 0 is the near "
                         "left cell and 7 the far middle one) or, without cell, the ring farthest from its nearest cell's centre; read within "
                         "0.6 cm of the centre it is left alone (already_centred). It goes to cell, or the nearest cell with no other piece in "
                         "it, picked and set down with OpenWAM's own ring grasp (above, down, close, lift, carry, lower, correct on the arm's "
                         "measured place, set down, open, rise 5 cm), then the arm returns to its start pose; once more if the ring is read "
                         "still over 0.6 cm off. Up to 220 rows, usually 70 to 110; returns status (placed, already_centred, no_ring_on_board, "
                         "no_ring_near_cell, no_free_cell, cell_taken, not_held, board_not_seen, budget_exhausted, refused), cell, arm, before "
                         "and after (rings with xy, cell and offset_m; crosses; board), attempts (moves with reached per move), rows and "
                         "remaining_rows. api.locate('board') returns board (center, yaw_deg, side_m), cells (index, xy, piece: ring, cross or "
                         "None, offset_m), rings and crosses (xy, on_board, cell, offset_m). It reads with the head camera only; a raised arm "
                         "over the board hides what is under it.")}


# api.locate's exclude (arrange and hang_mugs, 2026-11-02): told to the model only under locate.exclude_text, so a block without it keeps its text
TOOL_TEXT_LOCATE_EXCLUDE = (" api.locate also takes exclude=[[x, y], ...] (at most 8 places, metres): a candidate centred within 5 cm "
                            "of one of them is not taken as this label, for places already read as other objects.")


# arrange_home_wrist false: the arrange skills' text says the arm goes home with the wrist still down
PLACE_DIGIT_HOME_TEXT = "sends the arm back where the episode began ("
PLACE_DIGIT_HOME_KEPT_TEXT = ("sends the arm back over where the episode began with its wrist still pointing down (turning it back costs about 130 "
                              "rows and the task does not check the arms' pose, only the digits and open grippers; ")
# arrange_wrist_check false: place_digit_obs's text without the wrist half-turn check it then does not make
PLACE_DIGIT_WRIST_TEXT = "is left alone (already_placed) once the nearer hand's wrist camera, looking from above, agrees it is level (not for 0 and 8): the head camera reads a digit set down upside down (turned half round) as level, and the wrist camera tells the two apart; such a digit is turned level in two carries on the pad (about 290 rows)."
PLACE_DIGIT_NO_WRIST_TEXT = ("is left alone (already_placed): the head camera reads a digit turned half round, or lying face down, as level, and "
                             "this call does not look further.")


# arrange_place_rows: the two carrying skills' text gives the rows a call has
ARRANGE_ROWS_PRIMITIVES = ("place_digit_obs", "set_aside_digit_obs")
ARRANGE_ROWS_TEXT = "Up to 400 rows"


def tool_text(cfg: Mapping) -> str:
    """TOOL_TEXT, then a sentence for each primitive listed that has one: a block without them keeps today's text. Under
    takeover_program.observed_only the text names only what this cell's api has, and nothing that reads the truth."""
    rows = config(cfg).get("arrange_place_rows")
    more = "".join(text.replace(ARRANGE_ROWS_TEXT, f"Up to {rows} rows") if rows is not None and name in ARRANGE_ROWS_PRIMITIVES else text
                   for name, text in TOOL_TEXT_MORE.items() if name in config(cfg)["primitives"])
    if config(cfg).get("arrange_wrist_check") is False:
        more = more.replace(PLACE_DIGIT_WRIST_TEXT, PLACE_DIGIT_NO_WRIST_TEXT)
    if config(cfg).get("arrange_home_wrist") is False:
        more = more.replace(PLACE_DIGIT_HOME_TEXT, PLACE_DIGIT_HOME_KEPT_TEXT)
    if "locate" in config(cfg)["primitives"] and (config(cfg).get("locate") or {}).get("exclude_text") is True:
        more += TOOL_TEXT_LOCATE_EXCLUDE
    if cfg.get("review", {}).get("takeover_program", {}).get("observed_only") is True:
        return (TOOL_TEXT_OBSERVED_MOVE_TO if "move_to" in config(cfg)["primitives"] else "") + more
    return TOOL_TEXT + more


# ---------------------------------------------------------------------------------------------- geometry (fc4303cb)

class geom:
    """Small geometry the skills share. Quaternions are wxyz; the tool centre point is sim_truth's."""
    unit = staticmethod(_unit)
    quat_mul = staticmethod(quat_mul)
    quat_from_rotvec = staticmethod(quat_from_rotvec)
    tool_center = staticmethod(tool_center)

    @staticmethod
    def rot(q) -> np.ndarray:
        w, x, y, z = _unit(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    @staticmethod
    def compose(pos_a, quat_a, pos_b, quat_b):
        """T_a * T_b as (pos, quat)."""
        ra = geom.rot(quat_a)
        return ra @ np.asarray(pos_b, dtype=float) + np.asarray(pos_a, dtype=float), _unit(quat_mul(quat_a, quat_b))

    @staticmethod
    def link_for_tcp(tcp, quat):
        """The link position whose tool centre point is ``tcp`` under orientation ``quat``."""
        return np.asarray(tcp, dtype=float) - geom.rot(quat) @ np.asarray(TCP_OFFSET)

    @staticmethod
    def tilt_deg(quat, up_local) -> float:
        """Angle between the object's rest-up axis (given in its own frame) and the world z axis, in degrees."""
        up = geom.rot(quat) @ np.asarray(up_local, dtype=float)
        c = float(np.clip(up[2] / max(1e-9, float(np.linalg.norm(up))), -1.0, 1.0))
        return math.degrees(math.acos(c))

    @staticmethod
    def rest_up(quat0):
        """The object's rest-up axis in its own frame: the world z axis seen from its initial resting pose."""
        return geom.rot(quat0).T @ np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------- the api

LOCKED_RADIUS_M = 0.10  # round 5: a move_to this close to a locked object's position is refused


def locked_refusal(state, object=None, target=None):
    """Why the takeover's locked set forbids this call, or None (round 5): the object itself, or a target within
    LOCKED_RADIUS_M of a locked object's position at the lock. ``state`` is api.state()'s answer (``locked`` is
    {label: {pos}}), so skills that never read the truth stay that way."""
    locked = (state or {}).get("locked") or {}
    if isinstance(locked, list):
        locked = {label: {} for label in locked}
    if object is not None and object in locked:
        return f"{object} is locked: already within tolerance; only home / withdraw are allowed"
    if target is not None:
        for label, entry in locked.items():
            pos = (entry or {}).get("pos")
            if pos and math.dist([float(v) for v in target[:3]], [float(v) for v in pos[:3]]) <= LOCKED_RADIUS_M:
                return f"the target is {math.dist(target[:3], pos[:3]):.3f} m from locked {label}: already within tolerance; only home / withdraw are allowed"
    return None


class SkillRefused(ValueError):
    """A primitive the host refused: nothing moved."""


class SkillBlocked(RuntimeError):
    """A skill leg found the arm blocked (v2): the skill ends with status blocked, its rows stay with the cell."""


class BudgetExhausted(RuntimeError):
    """The skill's rows are used up."""


class _NoJitter:
    """A nominal call: every perturbation is zero."""

    @staticmethod
    def uniform(low, high, size=None):
        return 0.0 if size is None else np.zeros(size)


class SkillMethods:
    """The surface over ``self._call``: the worker's RPC, or a scripted driver's stand-in for it. Skills use the private
    names; a cell's source cannot name them (planner_cells.validate_source)."""

    templates: dict = {}
    limits: dict = {}
    _skill_budget = None
    _skill_used = 0
    _yaw_gate = False
    _skill_primitives = 0

    # -- reads -----------------------------------------------------------------------------------------------------
    def truth(self):
        return self._call("truth", {})

    def _poses(self):
        """Everything a skill perceives: the one read the host answers from ``pose_provider`` (the truth by default)."""
        return self._call("poses", {})

    def _state(self):
        return self._call("state", {"yaw_gate": True} if self._yaw_gate else {})

    def _rest_pose(self, truth, label):
        rest = ((truth.get("scene") or {}).get("rest") or {}).get(label)
        return (rest["pos"], rest["quat"]) if rest else None

    def _box_geometry(self, truth):
        return (truth.get("scene") or {}).get("box")

    def locate(self, label, cameras=None, near=None, crops=False, exclude=None, judge=False):
        """One observation of one object, asked for between actions: what the provider saw when asked, after holding still for
        the rows it takes. ``near`` is where to look first. ``exclude``: [x, y] places read as other objects, passed to the
        provider (the perception service skips masks centred there; the stubs ignore it); left out of the request when None.
        The skill decides when to read and what a reading is worth."""
        asked = {"phase": "observe", "label": label, "cameras": None if cameras is None else list(cameras),
                 "near": None if near is None else [float(v) for v in near], "crops": crops}
        if exclude is not None:
            asked["exclude"] = [[float(v) for v in p] for p in exclude]
        if judge:  # pack (2026-11-02): the perception service also asks Codex which way round the item lies (perception/front_judge.py)
            asked["judge"] = True
        delay = self._locate_call(asked)["delay_rows"]
        if delay:
            self._hold(delay)
        return self._locate_call({"phase": "read"})

    def _locate_call(self, params):
        try:
            return self._call("skill_locate", params)
        except RuntimeError as exc:
            raise SkillRefused(str(exc)) from exc

    def _tcp(self, arm):
        now = self._state()["eef"][arm]
        return np.asarray(tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]}))

    # -- one motion ------------------------------------------------------------------------------------------------
    def _spend(self, steps):
        if self._skill_budget is not None and self._skill_used + steps > self._skill_budget:
            raise BudgetExhausted(f"{self._skill_budget - self._skill_used} of {self._skill_budget} rows left")

    def _motion_call(self, method, params, steps):
        self._spend(steps)
        try:
            reply = self._call(method, {**params, "yaw_gate": True} if self._yaw_gate else params)
        except RuntimeError as exc:
            raise SkillRefused(str(exc)) from exc
        self._skill_used += reply["executed_rows"]
        self._skill_primitives += 1
        return reply

    def _hold(self, steps=1, gripper=None, arm=None):
        return self._motion_call("skill_hold", {"steps": steps, "gripper": gripper, "arm": arm}, steps)

    def _set_opening(self, arm, command, steps=2):
        return self._motion_call("skill_opening", {"arm": arm, "command": float(command), "steps": steps}, steps)

    def set_opening(self, arm, command, steps=2):
        try:
            return {"rows": self._set_opening(arm, command, steps)["executed_rows"], "refused": None}
        except SkillRefused as exc:  # a value, as move_to
            return {"rows": 0, "refused": str(exc)[:MAX_ERROR]}

    def _eef(self, arm, position, quaternion, gripper, steps):
        return self._motion_call("skill_eef", {
            "arm": arm, "position": [float(v) for v in position], "quaternion_wxyz": [float(v) for v in quaternion],
            "gripper": gripper, "steps": steps}, steps)

    def _chain(self, arm, position, quaternion, gripper="keep", tolerance_m=TOLERANCE_M, max_primitives=12, stop_blocked=False):
        """Chain primitives toward a far link-frame target, each from the measured pose, at most the correction limits
        away, until the arm is within ``tolerance_m`` or the primitives are used up. (error, blocked)"""
        goal_p, goal_q = np.asarray(position, dtype=float), _unit(quaternion)
        limits = self.limits
        lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
        err, still, before = None, 0, None
        best, no_gain = None, 0
        for _ in range(max_primitives):
            now = self._state()["eef"][arm]
            p, q = np.asarray(now["position"]), np.asarray(now["quaternion_wxyz"])
            if before is not None:
                still = (still + 1 if (float(np.linalg.norm(p - before[0])) < STILL_M
                                       and angle_between(before[1], q) < STILL_RAD) else 0)
            before = (p, q)
            dp = goal_p - p
            dist = float(np.linalg.norm(dp))
            rv = rotvec_between(q, goal_q)
            ang = float(np.linalg.norm(rv))
            err = (dist, ang)
            if dist <= tolerance_m and ang <= 0.03:
                return err, False
            if stop_blocked and still >= BLOCKED_AFTER:
                return err, True
            # v3: a primitive gains when either the distance or the angle to the goal improves (a rotation-limited
            # chain turns first and moves little: L3K2 r3/r4/r5 regrasp(car, left) spent 60 rows this way)
            gained = best is None or best[0] - dist >= NO_GAIN_M or best[1] - ang >= NO_GAIN_RAD
            no_gain = 0 if gained else no_gain + 1
            if no_gain >= NO_GAIN_AFTER:
                return err, still >= BLOCKED_AFTER  # the residual floor: no primitive gains any more
            best = (dist, ang) if best is None else (min(best[0], dist), min(best[1], ang))
            frac = min(1.0, lim_t / max(dist, 1e-9), lim_r / max(ang, 1e-9))
            p_next = p + dp * frac
            q_next = _unit(quat_mul(quat_from_rotvec(rv * frac), q))
            steps = max(1, min(5, math.ceil(max(dist * frac / limits["row_max_translation_m"],
                                                 ang * frac / limits["row_max_rotation_rad"]) + 1e-9)))
            self._eef(arm, p_next, q_next, gripper, steps)
        return err, still >= BLOCKED_AFTER

    def _chain_err(self, *args, **kwargs):
        return self._chain(*args, **kwargs)[0]

    def _leg(self, leg, *args, **kwargs):
        """A skill's leg (v2): stops when the arm is blocked and ends the skill with status blocked, so that the rows
        stay with the cell for another approach (L3K r3/r4: box_approach burnt 60 of 80 rows at a stalled carry height)."""
        err, blocked = self._chain(*args, stop_blocked=True, **kwargs)
        if blocked:
            raise SkillBlocked(f"{leg} blocked at {err[0]:.3f} m / {err[1]:.3f} rad from its target")
        return err

    def _eef2(self, targets, steps):
        """One step of both arms: {arm: (link position, quaternion, gripper)} in one decision (skill_eef2)."""
        return self._motion_call("skill_eef2", {"targets": {
            arm: {"position": [float(v) for v in p], "quaternion_wxyz": [float(v) for v in q], "gripper": g}
            for arm, (p, q, g) in targets.items()}, "steps": steps}, steps)

    # -- move_both: both tool centre points in the same rows ---------------------------------------------------------
    def move_both(self, tcp_poses, gripper=None, tolerance_m=TOLERANCE_M, max_primitives=16):
        """move_to for two arms at once: each step moves every arm not yet there (or stopped) by at most the correction limits
        toward its link target, both in one decision, so the rows carry both. An arm stops when it is within tolerance, or
        blocked (it did not move over BLOCKED_AFTER steps), or no step gains (move_to's chain rules, per arm); it then holds."""
        if not isinstance(tcp_poses, Mapping) or not tcp_poses or set(tcp_poses) - {"left", "right"}:
            raise ValueError("tcp_poses is {arm: {'position': [x, y, z], 'quaternion_wxyz': [w, x, y, z]}} for left and/or right")
        grippers = dict(gripper or {})
        goals = {}
        for arm, pose in tcp_poses.items():
            if not isinstance(pose, Mapping) or set(pose) != {"position", "quaternion_wxyz"}:
                raise ValueError('each tcp_pose is {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}')
            quat = _unit(pose["quaternion_wxyz"])
            goals[arm] = (np.asarray(geom.link_for_tcp(pose["position"], quat), dtype=float), quat)
        limits = self.limits
        lim_t, lim_r = limits["correction_max_translation_m"] - 0.002, limits["correction_max_rotation_rad"] - 0.01
        start_rows, start_primitives = self._skill_used, self._skill_primitives
        track = {arm: {"done": False, "blocked": False, "still": 0, "before": None, "best": None, "no_gain": 0} for arm in goals}
        refused = None
        try:
            for _ in range(max_primitives):
                eef = self._state()["eef"]
                step_targets, steps = {}, 1
                for arm, (goal_p, goal_q) in goals.items():
                    t = track[arm]
                    p, q = np.asarray(eef[arm]["position"]), np.asarray(eef[arm]["quaternion_wxyz"])
                    if t["before"] is not None:
                        t["still"] = (t["still"] + 1 if (float(np.linalg.norm(p - t["before"][0])) < STILL_M
                                                        and angle_between(t["before"][1], q) < STILL_RAD) else 0)
                    t["before"] = (p, q)
                    dist, rv = float(np.linalg.norm(goal_p - p)), rotvec_between(q, goal_q)
                    ang = float(np.linalg.norm(rv))
                    if not t["done"]:
                        if dist <= tolerance_m and ang <= 0.03:
                            t["done"] = True
                        elif t["still"] >= BLOCKED_AFTER:
                            t["done"] = t["blocked"] = True
                        else:
                            gained = t["best"] is None or t["best"][0] - dist >= NO_GAIN_M or t["best"][1] - ang >= NO_GAIN_RAD
                            t["no_gain"] = 0 if gained else t["no_gain"] + 1
                            t["best"] = (dist, ang) if t["best"] is None else (min(t["best"][0], dist), min(t["best"][1], ang))
                            t["done"] = t["no_gain"] >= NO_GAIN_AFTER
                    if t["done"]:
                        step_targets[arm] = (p, q, "keep")  # holds where it is
                        continue
                    frac = min(1.0, lim_t / max(dist, 1e-9), lim_r / max(ang, 1e-9))
                    step_targets[arm] = (p + (goal_p - p) * frac, _unit(quat_mul(quat_from_rotvec(rv * frac), q)), grippers.get(arm, "keep"))
                    steps = max(steps, min(5, math.ceil(max(dist * frac / limits["row_max_translation_m"],
                                                             ang * frac / limits["row_max_rotation_rad"]) + 1e-9)))
                if all(t["done"] for t in track.values()):
                    break
                self._eef2(step_targets, steps)
        except SkillRefused as exc:
            refused = str(exc)[:MAX_ERROR]
        eef = self._state()["eef"]
        out = {"rows": self._skill_used - start_rows, "primitives": self._skill_primitives - start_primitives, "refused": refused}
        for arm, (goal_p, goal_q) in goals.items():
            now = eef[arm]
            tcp = tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]})
            turned = float(angle_between(now["quaternion_wxyz"], goal_q))
            out[arm] = {"reached": float(np.linalg.norm(goal_p - np.asarray(now["position"]))) <= tolerance_m and turned <= 0.03,
                        "ik_error": {"position_m": float(np.linalg.norm(np.asarray(tcp_poses[arm]["position"], dtype=float) - np.asarray(tcp))),
                                     "rotation_rad": turned},
                        "blocked": track[arm]["blocked"], "tcp": [float(v) for v in tcp]}
        return out

    # -- move_to: the tool centre point -----------------------------------------------------------------------------
    def move_to(self, arm, tcp_pose, gripper="keep", path=None, tolerance_m=TOLERANCE_M, max_primitives=16):
        if not isinstance(tcp_pose, Mapping) or set(tcp_pose) != {"position", "quaternion_wxyz"}:
            raise ValueError('tcp_pose is {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}')
        quat = _unit(tcp_pose["quaternion_wxyz"])
        points = list(path or [])
        if len(points) > MAX_WAYPOINTS:
            raise ValueError(f"path takes at most {MAX_WAYPOINTS} waypoints")
        points.append(tcp_pose["position"])
        goal = geom.link_for_tcp(points[-1], quat)
        why_locked = locked_refusal(self._state(), target=points[-1])
        if why_locked:
            now = self._state()["eef"][arm]
            tcp_now = tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]})
            return {"reached": False, "ik_error": {"position_m": float(np.linalg.norm(np.asarray(points[-1], dtype=float) - np.asarray(tcp_now))),
                                                   "rotation_rad": float(angle_between(now["quaternion_wxyz"], quat))},
                    "blocked": False, "refused": why_locked, "rows": 0, "primitives": 0, "tcp": [float(v) for v in tcp_now]}
        start_rows, start_primitives = self._skill_used, self._skill_primitives
        blocked, refused = False, None
        try:
            for point in points:
                _, blocked = self._chain(arm, geom.link_for_tcp(point, quat), quat, gripper, tolerance_m, max_primitives,
                                         stop_blocked=True)
                if blocked:
                    break
        except SkillRefused as exc:
            refused = str(exc)[:MAX_ERROR]
        now = self._state()["eef"][arm]
        tcp = tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]})
        error = float(np.linalg.norm(np.asarray(points[-1], dtype=float) - np.asarray(tcp)))
        turned = float(angle_between(now["quaternion_wxyz"], quat))
        # The chain's own stopping rule, on the link: a tool centre residual also carries the 0.03 rad over the 0.15 m lever.
        reached = float(np.linalg.norm(goal - np.asarray(now["position"]))) <= tolerance_m and turned <= 0.03
        return {"reached": reached, "ik_error": {"position_m": error, "rotation_rad": turned},
                "blocked": blocked, "refused": refused, "rows": self._skill_used - start_rows,
                "primitives": self._skill_primitives - start_primitives, "tcp": [float(v) for v in tcp]}

    # -- a skill call (fc4303cb run_skill) --------------------------------------------------------------------------
    def _run_skill(self, name, object, arm, seed):
        """Precondition on the truth, the body under the row budget, the truth check after; every outcome is returned."""
        if not isinstance(object, str) or arm not in ("left", "right"):
            raise ValueError(f"{name} takes an object label and left or right")
        budget = SKILL_ROWS[name]
        remaining = self._state()["remaining_rows"]
        out = {"skill": name, "object": object, "arm": arm, "status": None, "passed": False, "measures": {},
               "rows_used": 0, "primitives": 0, "error": None, "result": None}
        why_locked = locked_refusal(self._state(), object=object)
        if why_locked:
            self._call("skill_record", {"event": "call", "skill": name, "object": object, "arm": arm, "seed": seed,
                                        "max_rows": budget, "truth_before": None, "precondition": {"ok": False, "reason": why_locked}})
            out.update(status="precondition_failed", precondition=why_locked)
            self._call("skill_record", {"event": "check", **out, "truth_after": None})
            return out
        if remaining < SKILL_MIN_ROWS.get(name, budget):
            return {**out, "status": "refused", "error": f"{name} may use {budget} rows; the cell has {remaining} left"}
        budget = min(budget, remaining)
        run, check, precondition = SKILLS[name]
        rng = _NoJitter() if seed is None else np.random.RandomState(seed)
        before = self._poses()
        used, primitives = self._skill_used, self._skill_primitives
        self._skill_budget, self._skill_used, self._skill_primitives = budget, 0, 0
        try:
            try:
                ok, reason = precondition(self, object, arm)
            except Exception as exc:  # noqa: BLE001 - recorded
                ok, reason = False, f"{type(exc).__name__}: {exc}"[:MAX_ERROR]
            self._call("skill_record", {"event": "call", "skill": name, "object": object, "arm": arm, "seed": seed,
                                        "max_rows": budget, "truth_before": before,
                                        "precondition": {"ok": bool(ok), "reason": reason}})
            result, status, error = None, "passed", None
            if not ok:
                status = "precondition_failed"
            else:
                try:
                    result = run(self, rng, object, arm)
                except BudgetExhausted as exc:
                    status, error = "budget_exhausted", str(exc)
                except SkillRefused as exc:
                    status, error = "refused", str(exc)[:MAX_ERROR]
                except SkillBlocked as exc:
                    status, error = "blocked", str(exc)[:MAX_ERROR]
                except Exception:  # noqa: BLE001 - recorded
                    status, error = "error", traceback.format_exc()[-MAX_ERROR:]
            after = self._poses()
            passed, measures = False, {}
            if ok:
                try:
                    passed, measures = check(self, before, after, result, object, arm)
                except Exception as exc:  # noqa: BLE001 - recorded
                    measures = {"check_error": f"{type(exc).__name__}: {exc}"[:MAX_ERROR]}
                if status in ("passed", "budget_exhausted") and not passed:
                    status = "failed"
                elif status == "budget_exhausted" and passed:
                    status = "passed"
            out.update(status=status, passed=bool(passed), measures=measures, rows_used=self._skill_used,
                       primitives=self._skill_primitives, error=error, result=result, precondition=reason)
            self._call("skill_record", {"event": "check", **out, "truth_after": after})
            return out
        finally:
            self._skill_budget = None
            self._skill_used += used
            self._skill_primitives += primitives

    def grip_drag(self, object, arm=None, seed=None):
        if arm is None:
            poses = SkillPoses(self, object)
            try:
                arm = _gd_first_arm(poses.t_pose(), poses.target_pose())
            except KeyError:
                arm = "left"  # the precondition reports it
        return self._run_skill("grip_drag", object, arm, seed)

    def yaw_gate_place(self, object, arm, seed=None, front_local=None, held_turn_deg=0.0):
        self._ygp_given = {"front_local": front_local, "held_turn_deg": held_turn_deg}
        self._yaw_gate = True  # a private name: a model cell's source cannot set it, only this call does
        try:
            return self._run_skill("yaw_gate_place", object, arm, seed)
        finally:
            self._yaw_gate = False

    def grip_drag_obs(self, object, seed=None, budget=SKILL_ROWS["grip_drag_obs"]):
        return _gdo_call(self, object, seed, budget)

    def yaw_gate_place_obs2(self, object, arm, seed=None, others=(), prefer=None, budget=SKILL_ROWS["yaw_gate_place_obs2"], held_by=None,
                            held_min_opening=None, front_judge=False, carry_tilt_deg=None, keep_first_box=False, carry_by_distance=False, fit_held=False, robust_box_vote=False, lift_held=False, look_in_box=False, relay_turn=False, geometry_box_vote=False):
        # held_by="grip" (pack, 2026-11-02): the perception service puts a held item's z on the table and reads it 5 cm off median
        # (pack v12-r4), so a held check by the reading's rise or place never passes; under "grip" the fingers' opening decides.
        # Both left out: the call is as before. front_judge (pack, 2026-11-02): the set-down reading's two ways round are settled by
        # Codex on crops of that observation (perception/front_judge.py), the template's own scores only when it gives no answer.
        # keep_first_box (pack, 2026-11-03): the reading before the carry that lies more than YGO_BOX_SHIFT_M from the first is dropped for the first.
        # lift_held (pack, 2026-11-03): fit_held's carry height without its slot rule (v20: the centred slot tipped the box under a wide car at d2).
        # geometry_box_vote (pack, 2026-11-03): the box's geometric readings (near wall, footprint fit) vote alone when they agree, else the
        # readings within half the best confidence when two or more agree, else robust_box_vote's rule (_ygo_vote_geometry).
        # relay_turn (pack, 2026-11-03): a turn no one grasp can make goes in two, the item set down at a middle heading in between.
        # look_in_box (pack, 2026-11-03): each other item is also read starting at the box's floor; inside the box with confidence it counts as there.
        # robust_box_vote (pack, 2026-11-03): the box's readings far from their median position are dropped and the rest's median confidence counts.
        # fit_held (pack, 2026-11-03): the held item's public half length decides the slot's room along the box's long side and the carry's height.
        # carry_by_distance (pack, 2026-11-03): each carry leg may use as many primitives as its length needs at the correction limit, plus two.
        # carry_tilt_deg (pack, 2026-11-03): the carry's lean toward the slot; left out, YGO_DEFAULTS' 25 (at 25 the CPU IK finds 'over'
        # unsolvable at three pose points, at 35 every waypoint of all eleven solves: L3/pack-obs/pack_reach_all.py).
        if carry_tilt_deg is not None and not 0.0 <= float(carry_tilt_deg) <= 60.0:
            raise ValueError("yaw_gate_place_obs2: carry_tilt_deg is between 0 and 60")
        if held_by not in (None, "reading", "grip") or (held_min_opening is not None and not 0.0 < float(held_min_opening) < 1.0):
            raise ValueError("yaw_gate_place_obs2: held_by is 'reading' or 'grip', held_min_opening an opening between 0 and 1")
        self._ygo_given = {"others": tuple(others), "prefer": prefer, **({"held_by": held_by} if held_by is not None else {}),
                           **({"held_min_opening": float(held_min_opening)} if held_min_opening is not None else {}),
                           **({"front_judge": True} if front_judge else {}),
                           **({"carry_tilt_deg": float(carry_tilt_deg)} if carry_tilt_deg is not None else {}),
                           **({"keep_first_box": True} if keep_first_box else {}),
                           **({"carry_by_distance": True} if carry_by_distance else {}),
                           **({"fit_held": True} if fit_held else {}),
                           **({"robust_box_vote": True} if robust_box_vote else {}),
                           **({"lift_held": True} if lift_held else {}),
                           **({"look_in_box": True} if look_in_box else {}),
                           **({"relay_turn": True} if relay_turn else {}),
                           **({"geometry_box_vote": True} if geometry_box_vote else {})}
        self._yaw_gate = True  # as yaw_gate_place: exact poses, kept grippers at the ledger, no wrist_turn
        try:
            return _ygo_call(self, object, arm, seed, budget)
        finally:
            self._yaw_gate = False

    def pour_into(self, arm, cup_kind="mug", heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0, cycles=1, axis_in_link=None):
        return rescue_pour.pour_into(self, arm, cup_kind=cup_kind, heading_deg=heading_deg, behind_shift_m=behind_shift_m, side_shift_m=side_shift_m,
                                     height_shift_m=height_shift_m, cycles=cycles, axis_in_link=axis_in_link, budget=SKILL_ROWS["pour_into"])

    def bottle_acquire(self, arm=None):
        return rescue_pour.bottle_acquire(self, arm=arm, budget=SKILL_ROWS["bottle_acquire"])

    def pour_into_obs(self, arm, cup_kind=None, heading_deg=None, behind_shift_m=0.0, side_shift_m=0.0, height_shift_m=0.0, cycles=1, axis_in_link=None,
                      mouth_in_link=None):
        return rescue_pour.pour_into_obs(self, arm, cup_kind=cup_kind, heading_deg=heading_deg, behind_shift_m=behind_shift_m, side_shift_m=side_shift_m,
                                         height_shift_m=height_shift_m, cycles=cycles, axis_in_link=axis_in_link, mouth_in_link=mouth_in_link,
                                         budget=SKILL_ROWS["pour_into_obs"])

    def bottle_acquire_obs(self, arm=None):
        return rescue_pour.bottle_acquire_obs(self, arm=arm, budget=SKILL_ROWS["bottle_acquire_obs"])

    def bottle_regrasp_obs(self, arm):
        return rescue_pour.bottle_regrasp_obs(self, arm, budget=SKILL_ROWS["bottle_regrasp_obs"])

    def _arrange_rows(self, name):
        """review.rescue_skills.arrange_place_rows when the level sets it (the cell's state carries it), else SKILL_ROWS."""
        return self._state().get("arrange_place_rows") or SKILL_ROWS[name]

    def place_digit_obs(self, value, pad, near=None, budget=None, home=True):
        return rescue_arrange.place_digit_obs(self, value, pad, near=near, budget=budget or self._arrange_rows("place_digit_obs"), home=home)

    def set_aside_digit_obs(self, value, near=None, budget=None, home=True):
        return rescue_arrange.set_aside_digit_obs(self, value, near=near, budget=budget or self._arrange_rows("set_aside_digit_obs"), home=home)

    def read_face_obs(self, value, near=None, budget=SKILL_ROWS["read_face_obs"]):
        return rescue_arrange.read_face_obs(self, value, near=near, budget=budget)

    def arrange_all_obs(self, reads=None):
        return rescue_arrange.arrange_all_obs(self, reads)

    def read_values_obs(self, budget=SKILL_ROWS["read_values_obs"]):
        return rescue_arrange.read_values_obs(self, budget=budget)

    def clear_view_obs(self, budget=SKILL_ROWS["clear_view_obs"]):
        return rescue_arrange.clear_view_obs(self, budget=budget)

    def check_values_obs(self, reads, budget=SKILL_ROWS["check_values_obs"]):
        return rescue_arrange.check_values_obs(self, reads, budget=budget)

    def flip_digit_obs(self, value, near=None, budget=SKILL_ROWS["flip_digit_obs"], home=False):
        # variant B of the exploration (rounds.md "Combined precheck result"): stood on its end by a 100-degree turn, then its top pushed over;
        # v2 (round 5 precheck 2/5, 0/5, 0/3): the program's call decides (no face re-check), parked beside unless home
        return rescue_arrange.flip_digit_obs(self, value, near=near, budget=budget, home=home, stand_deg=100.0, push=True, mode="stand", check=False)

    def hang_mug_obs(self, near, peg=None, budget=SKILL_ROWS["hang_mug_obs"]):
        return rescue_hang.hang_mug_obs(self, near, peg=peg, budget=budget)

    def restage_mug_obs(self, near, to=None, handle_deg=90.0, budget=SKILL_ROWS["restage_mug_obs"]):
        return rescue_hang.restage_mug_obs(self, near, to=to, handle_deg=handle_deg, budget=budget)

    def place_in_opening(self, side=None, force=False, arm=None, budget=SKILL_ROWS["place_in_opening"]):
        return rescue_toast.place_in_opening(self, side=side, force=force, arm=arm, budget=budget)

    def verify_after_release(self, budget=SKILL_ROWS["verify_after_release"]):
        return rescue_toast.verify_after_release(self, budget=budget)

    def nut_place_obs(self, arm, colour, budget=SKILL_ROWS["nut_place_obs"]):
        return rescue_fasten.nut_place_obs(self, arm=arm, colour=colour, budget=budget)

    def nut_seat_obs(self, arm, colour, budget=SKILL_ROWS["nut_seat_obs"]):
        return rescue_fasten.nut_seat_obs(self, arm=arm, colour=colour, budget=budget)

    def nut_pick_obs(self, arm, colour, near=None, budget=SKILL_ROWS["nut_pick_obs"]):
        return rescue_fasten.nut_pick_obs(self, arm=arm, colour=colour, near=near, budget=budget)

    def fasten_all_obs(self, budget=SKILL_ROWS["fasten_all_obs"]):
        return rescue_fasten.fasten_all_obs(self, budget=budget)

    def nut_move_obs(self, arm, colour, near=None, budget=SKILL_ROWS["nut_move_obs"]):
        return rescue_fasten.nut_move_obs(self, arm=arm, colour=colour, near=near, budget=budget)

    def rack_insert_obs(self, arm=None, budget=SKILL_ROWS["rack_insert_obs"]):
        return rescue_store.rack_insert_obs(self, arm=arm, budget=budget)

    def laptop_check_obs(self, budget=SKILL_ROWS["laptop_check_obs"]):
        return rescue_store.laptop_check_obs(self, budget=budget)

    def headset_hang_obs(self, budget=SKILL_ROWS["headset_hang_obs"]):
        return rescue_store.headset_hang_obs(self, budget=budget)

    def fold_sleeve_obs(self, side, arm=None, budget=SKILL_ROWS["fold_sleeve_obs"]):
        return rescue_fold.fold_sleeve_obs(self, side, arm=arm, budget=budget)

    def fold_hem_obs(self, budget=SKILL_ROWS["fold_hem_obs"]):
        return rescue_fold.fold_hem_obs(self, budget=budget)

    def stack_blocks_obs(self, budget=SKILL_ROWS["stack_blocks_obs"]):
        return rescue_stack.stack_blocks_obs(self, budget=budget)

    def ring_to_cell_obs(self, cell=None, budget=SKILL_ROWS["ring_to_cell_obs"]):
        return rescue_ttt.ring_to_cell_obs(self, cell=cell, budget=budget)

    def regrasp(self, object, arm, seed=None):
        return self._run_skill("regrasp", object, arm, seed)

    def box_approach(self, object, arm, seed=None):
        return self._run_skill("box_approach", object, arm, seed)


class SkillPoses:
    """What a skill reads of the object it handles, all of it from ``api._poses()``: the worker cannot hold a provider itself
    (it has no images, and a model's cell cannot pass an object), so the contract is the read. ``xy``, ``yaw``, ``z``."""
    diagnostic = True  # more readings for the log; no decision uses them
    hand_hides_block = True  # the arm goes home before a later reading, as a camera's provider would need

    def __init__(self, api, object, front_local=None):
        self.api, self.object, self.front_local = api, object, front_local

    def _flat(self, label):
        entry = self.api._poses()["objects"].get(label)
        if not entry or entry.get("missing") or entry.get("pos") is None:
            raise KeyError(f"{label} not located")
        q = entry["quat"]
        return {"xy": [float(v) for v in entry["pos"][:2]], "z": float(entry["pos"][2]),
                "yaw": math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))}

    def t_pose(self):
        return self._flat(self.object)

    def target_pose(self):
        return self._flat(GD_TARGET_PREFIX + self.object)

    def checks(self):
        return self.api._poses().get("success_checks")

    def _entry(self, label):
        entry = self.api._poses()["objects"].get(label)
        return None if not entry or entry.get("missing") or entry.get("pos") is None else entry

    def object_position(self, label):
        entry = self._entry(label)
        return None if entry is None else np.asarray(entry["pos"][:3], dtype=float)

    def ambiguous(self, label):
        entry = self._entry(label)
        return bool(entry and entry.get("ambiguous"))

    def front(self, label):
        """The item's front axis in the world (heading from its xy, elevation from its z)."""
        return geom.rot(self.api._poses()["objects"][label]["quat"]) @ np.asarray(self.front_local, dtype=float)

    def box_axes(self):
        r = geom.rot(self.api._poses()["objects"]["box"]["quat"])
        return r[:, 0], r[:, 1]

    def box_tilt_deg(self):
        read = self.api._poses()
        rest = self.api._rest_pose(read, "box")
        return None if rest is None else geom.tilt_deg(read["objects"]["box"]["quat"], geom.rest_up(rest[1]))

    def box_geometry(self):
        return self.api._box_geometry(self.api._poses())

    def placed_items(self, exclude):
        objects = self.api._poses()["objects"]
        return [np.asarray(e["pos"][:2], dtype=float) for label, e in objects.items()
                if label not in (exclude, "box") and not e.get("missing") and e.get("pos") is not None and e.get("qualifies")]


class SkillRescueApi(SkillMethods, _RescueApi):
    """The `api` of `rescue(api)` with ``review.rescue_skills``; which names a cell's source may use is the AST's."""

    def __init__(self, pipe, skills):
        super().__init__(pipe)
        self.templates, self.limits = skills["templates"], skills["limits"]
        self.templates_v2, self.reach = skills.get("templates_v2") or {}, skills.get("reach") or {}
        self.reach_arms = skills.get("reach_arms") or {}
        self._pose_locate = bool(skills.get("pose_locate"))
        self._locate_done_confidence = skills.get("locate_done_confidence")

    def locate(self, *args, **kwargs):
        """The primitive when the block lists it, else the cell's own (review.rescue_progress), as before."""
        return (SkillMethods if self._pose_locate else _RescueApi).locate(self, *args, **kwargs)


# ---------------------------------------------------------------------------------------------- regrasp (fc4303cb)

REGRASP_HOVER_M = 0.12
GRASP_CLOSE_ANYWAY_M = 0.02  # a blocked grasp leg this close to the object closes anyway (round 4)
REGRASP_LIFT_M = 0.08
HELD_RADIUS_M = 0.12
RISE_OK_M = 0.03
SLIP_MAX_M = 0.03


def _regrasp_precondition(api, object, arm):
    truth = api._poses()
    obj = (truth.get("objects") or {}).get(object)
    if not obj or obj.get("missing"):
        return False, "object missing from the truth"
    eef = api._state()["eef"][arm]
    tcp = geom.tool_center({"pos": eef["position"], "quat": eef["quaternion_wxyz"]})
    if math.dist(obj["pos"][:3], tcp) <= HELD_RADIUS_M and eef["gripper_command"] <= HOLD_MAX:
        return False, "the object is already held"
    rest = api._rest_pose(truth, object)
    if rest is None:
        return False, "no resting pose for the object"
    if obj["pos"][2] > rest[0][2] + 0.03:
        return False, f"object is {obj['pos'][2] - rest[0][2]:.3f} m above its resting height: not on its support"
    if not _grasp_candidates(api, object, arm):
        return False, "no grasp template for the object"
    # round 4: the hover point must lie where this arm has ever been (L3K3 r1: the left arm stalled 0.137 m short of a
    # car on the right side, twice); refuse with zero rows and name the other arm
    picked = _pick_grasp(api, object, arm, obj)
    if picked is not None:
        hover = picked[1]
        reach = arm_reaches(getattr(api, "reach_arms", None) or {}, arm, float(hover[0]), float(hover[1]))
        if reach is False:
            other = "right" if arm == "left" else "left"
            return False, f"the {arm} arm was never seen at ({hover[0]:.2f}, {hover[1]:.2f}): use the {other} arm"
    return True, "object free on its support, grasp template known"


def _grasp_candidates(api, object, arm):
    """Round 3: every template for this object (v2 per arm, then the fc4303cb one), each also turned by 180 degrees about
    the object's up axis (a two-finger grasp is symmetric); the caller picks the one nearest the wrist."""
    found = []
    v2 = (api.templates_v2.get(object) or {}) if getattr(api, "templates_v2", None) else {}
    for entry in v2.get(arm) or []:
        found.append({"rel_pos": entry["rel_pos"], "rel_quat": entry["rel_quat"], "from": f"v2:{arm}:{entry.get('source', '')[:24]}"})
    for other in ("left", "right"):
        if other != arm:
            for entry in v2.get(other) or []:
                found.append({"rel_pos": entry["rel_pos"], "rel_quat": entry["rel_quat"], "from": f"v2:{other}:{entry.get('source', '')[:24]}"})
    if object in api.templates:
        found.append({"rel_pos": api.templates[object]["rel_pos"], "rel_quat": api.templates[object]["rel_quat"], "from": "v1"})
    flipped = []
    half = quat_from_rotvec([0.0, 0.0, math.pi])
    for c in found:
        flipped.append({**c, "rel_quat": _unit(quat_mul(half, c["rel_quat"])), "rel_pos": [-c["rel_pos"][0], -c["rel_pos"][1], c["rel_pos"][2]],
                        "from": c["from"] + ":flip"})
    return found + flipped


def _pick_grasp(api, object, arm, obj):
    """The candidate whose grasp orientation turns the wrist least from where it is, within the guard's wrist limit."""
    now_q = np.asarray(api._state()["eef"][arm]["quaternion_wxyz"])
    best = None
    for c in _grasp_candidates(api, object, arm):
        p, q = geom.compose(obj["pos"][:3], obj["quat"], c["rel_pos"], c["rel_quat"])
        turn = float(angle_between(now_q, q))
        if best is None or turn < best[0]:
            best = (turn, p, q, c["from"])
    return best


REGRASP_TURN_SEGMENT_RAD = math.radians(55.0)  # round 7: one IK leg per segment of the wrist turn at the hover
REGRASP_CANDIDATES = 3  # round 7: templates tried, nearest wrist turn first, when the turn leg blocks
BOX_WATCH_TILT_DEG = 10.0  # round 7: a skill's leg stops the moment the box has moved (L3K6 r3: a left-arm program tipped it)


def _box_watch(api, box_before):
    """Round 7: after a leg, the box must not have moved (L3K6 r3 877: the left-arm program tipped the box and lost four
    conditions; r2 783 and r6 incidents likewise). Raises SkillBlocked so the cell keeps its rows for another approach."""
    box = api._poses()["objects"].get("box")
    if not box or box.get("missing") or not box_before:
        return
    shift = math.dist(box["pos"][:2], box_before["pos"][:2])
    rest = api._rest_pose(api._poses(), "box")
    tilt = geom.tilt_deg(box["quat"], geom.rest_up(rest[1])) if rest else 0.0
    if shift > BOX_SHIFT_MAX_M or tilt > BOX_WATCH_TILT_DEG:
        raise SkillBlocked(f"box moved {shift:.3f} m / tilted {tilt:.0f} deg during this leg: stop and withdraw")


def _ranked_grasps(api, object, arm, obj):
    """Round 7: every candidate by its wrist turn, nearest first, within the wrist limit."""
    now_q = np.asarray(api._state()["eef"][arm]["quaternion_wxyz"])
    ranked = []
    for c in _grasp_candidates(api, object, arm):
        p, q = geom.compose(obj["pos"][:3], obj["quat"], c["rel_pos"], c["rel_quat"])
        ranked.append((float(angle_between(now_q, q)), p, q, c["from"]))
    return sorted(ranked, key=lambda r: r[0])


def _turn_in_segments(api, arm, hover, from_q, to_q, max_primitives=6):
    """Round 7 (L3K6 r1/r2/r5: the turn leg blocked at 1.88 rad in one go): the wrist turn at the hover in segments, each its
    own IK leg; a blocked segment raises SkillBlocked from the leg."""
    from_q, to_q = np.asarray(from_q, dtype=float), np.asarray(to_q, dtype=float)
    total = float(angle_between(from_q, to_q))
    n = max(1, int(math.ceil(total / REGRASP_TURN_SEGMENT_RAD)))
    rv = _ygp_rotvec(from_q, to_q)
    err = (0.0, 0.0)
    for k in range(1, n + 1):
        goal = geom.unit(geom.quat_mul(geom.quat_from_rotvec(rv * (k / n)), from_q)) if k < n else to_q
        err = api._leg(f"turn{k}", arm, hover, goal, "open", max_primitives=max_primitives)
    return err


def _regrasp_run(api, rng, object, arm):
    jitter = rng.uniform(-0.01, 0.01, 3)
    yaw = math.radians(rng.uniform(-5.0, 5.0))
    api._hold(5, gripper="open", arm=arm)
    obj = api._poses()["objects"][object]
    box_before = api._poses()["objects"].get("box")
    ranked = [r for r in _ranked_grasps(api, object, arm, obj) if r[0] <= WRIST_TURN_MAX_RAD]
    if not ranked:
        turn = _ranked_grasps(api, object, arm, obj)[0][0]
        raise SkillBlocked(f"every grasp template turns the {arm} wrist {math.degrees(turn):.0f} degrees (limit 110): use the other arm")
    # round 5 (L3K/L3K2/L3K3/L3K4: regrasp(car, left) stalled at the same 0.137 m / 0.65 rad four rounds running): the
    # approach keeps the wrist as it is and only translates; the turn to the grasp orientation happens at the hover
    # point, where the arm is free; then the descent carries the grasp orientation.
    # round 7: the turn runs in segments, and a blocked turn tries the next template (flipped, other arm's) before giving up
    now_q = np.asarray(api._state()["eef"][arm]["quaternion_wxyz"])
    tried, e_hover, e_turn = [], None, None
    for turn, grasp_p0, grasp_q0, chosen in ranked[:REGRASP_CANDIDATES]:
        grasp_q = geom.unit(geom.quat_mul(geom.quat_from_rotvec([0.0, 0.0, yaw]), grasp_q0))
        grasp_p = np.asarray(grasp_p0) + jitter
        hover = grasp_p + np.array([0.0, 0.0, REGRASP_HOVER_M])
        try:
            e_hover = api._leg("hover", arm, hover, np.asarray(api._state()["eef"][arm]["quaternion_wxyz"]), "open", max_primitives=12)
            _box_watch(api, box_before)
            e_turn = _turn_in_segments(api, arm, hover, api._state()["eef"][arm]["quaternion_wxyz"], grasp_q)
            _box_watch(api, box_before)
            break
        except SkillBlocked as exc:
            tried.append(f"{chosen}: {exc}")
            if len(tried) == min(REGRASP_CANDIDATES, len(ranked)):
                raise SkillBlocked("; ".join(tried) + ": use the other arm") from exc
    try:
        e_grasp = api._leg("grasp", arm, grasp_p, grasp_q, "open", max_primitives=6)
    except SkillBlocked:
        # round 4 (L3K3 r5: the shoe was 1.9 cm from the tool centre when the grasp leg stalled): close and judge
        # by the lift instead of leaving with the fingers open
        obj_now = api._poses()["objects"][object]["pos"][:3]
        if float(np.linalg.norm(np.asarray(obj_now) - api._tcp(arm))) > GRASP_CLOSE_ANYWAY_M:
            raise
        e_grasp = (float(np.linalg.norm(np.asarray(obj_now) - api._tcp(arm))), 0.0)
    _box_watch(api, box_before)
    api._hold(5, gripper="closed", arm=arm)
    api._hold(3)
    at_grasp = api._poses()["objects"][object]["pos"][:3]
    tcp_at_grasp = api._tcp(arm).tolist()
    e_lift = api._leg("lift", arm, grasp_p + np.array([0.0, 0.0, REGRASP_LIFT_M]), grasp_q, "closed", max_primitives=4)
    return {"grasp_pose": [[round(float(v), 4) for v in grasp_p], [round(float(v), 5) for v in grasp_q]],
            "move_errors": {"hover": e_hover, "turn": e_turn, "grasp": e_grasp, "lift": e_lift}, "template": chosen,
            "templates_tried": tried, "wrist_turn_deg": round(math.degrees(turn), 1),
            "object_at_grasp": at_grasp, "tcp_at_grasp": tcp_at_grasp, "yaw_deg": math.degrees(yaw),
            "jitter_m": [round(float(v), 4) for v in jitter]}


def _regrasp_check(api, before, after, result, object, arm):
    rise = after["objects"][object]["pos"][2] - before["objects"][object]["pos"][2]
    measures = {"rise_m": round(rise, 4)}
    tcp = api._tcp(arm)
    if result and result.get("object_at_grasp"):
        d_obj = np.asarray(after["objects"][object]["pos"][:3]) - np.asarray(result["object_at_grasp"])
        d_tcp = tcp - np.asarray(result["tcp_at_grasp"])
        measures["slip_m"] = round(float(np.linalg.norm(d_obj - d_tcp)), 4)
        measures["lift_rise_m"] = round(float(d_obj[2]), 4)
    eef = api._state()["eef"][arm]
    measures["object_to_tcp_m"] = round(math.dist(after["objects"][object]["pos"][:3], tcp.tolist()), 4)
    measures["gripper_opening"] = eef["gripper_opening"]
    return (rise >= RISE_OK_M and measures.get("slip_m", 1.0) < SLIP_MAX_M), measures


# ---------------------------------------------------------------------------------------------- box_approach (fc4303cb)

BOX_CLEAR_M = 0.06  # v2: 0.10 put the carry (TCP 1.05 m, link ~1.20 m) past the arm's reach at the box (L3K r3/r4 stalled
                    # at link 1.17-1.18 m); OpenWAM's own successful carries: link z median 1.143, max 1.207, TCP median 1.02
BOX_OUTSIDE_M = 0.14
BOX_DROP_ABOVE_BOTTOM_M = 0.08
BOX_TILT_MAX_DEG = 15.0
BOX_SHIFT_MAX_M = 0.02


def _box_precondition(api, object, arm):
    truth = api._poses()
    obj = truth["objects"].get(object)
    if not obj or obj.get("missing"):
        return False, "object missing from the truth"
    eef = api._state()["eef"][arm]
    tcp = geom.tool_center({"pos": eef["position"], "quat": eef["quaternion_wxyz"]})
    if not (math.dist(obj["pos"][:3], tcp) <= HELD_RADIUS_M and eef["gripper_command"] <= HOLD_MAX):
        return False, "the object is not held"
    box = truth["objects"].get("box")
    rest = api._rest_pose(truth, "box")
    if not box or box.get("missing") or rest is None:
        return False, "no box in the truth"
    if geom.tilt_deg(box["quat"], geom.rest_up(rest[1])) > BOX_TILT_MAX_DEG:
        return False, "the box is not upright"
    if api._box_geometry(truth) is None:
        return False, "the host gives no box geometry"
    return True, "object held, box upright"


def _box_run(api, rng, object, arm):
    geo = api._box_geometry(api._poses())
    jitter = rng.uniform(-0.01, 0.01, 4)
    quat = np.asarray(api._state()["eef"][arm]["quaternion_wxyz"])
    center = np.asarray(geo["center"][:2])
    carry_z = geo["top_z"] + BOX_CLEAR_M + jitter[2]
    tcp = api._tcp(arm)
    legs = []
    # Round 3: the carry height is capped by what an arm was ever seen holding at this (x, y) (REACH_MARGIN_M under the
    # table's maximum); the lateral move toward the box runs first at the current height when the carry height is out of
    # reach here (L3K2 r1/r4/r5: the rise or the lateral leg stalled at x ~ 0.4 with the object held).
    def carry_link_z(xy):  # link z for the carry tool-centre height, capped by the holding-reach table at that xy
        link_z = float(geom.link_for_tcp([xy[0], xy[1], carry_z], quat)[2])
        top = reach_max_z(getattr(api, "reach", None) or {}, float(xy[0]), float(xy[1]))
        return link_z if top is None else min(link_z, top - REACH_MARGIN_M)
    here_z = carry_link_z(tcp[:2])
    box_before = api._poses()["objects"].get("box")
    rise_target = geom.link_for_tcp([tcp[0], tcp[1], carry_z], quat); rise_target[2] = min(rise_target[2], here_z)
    legs.append(api._leg("rise", arm, rise_target, quat, "keep", max_primitives=10))
    _box_watch(api, box_before)
    lid = geo.get("lid_dir")
    waypoints = []
    if lid is not None:
        away = -np.asarray(lid[:2], dtype=float)
        away = away / max(1e-9, float(np.linalg.norm(away)))
        waypoints.append(("outside", center + BOX_OUTSIDE_M * away + jitter[:2]))
    above = center + jitter[:2]
    waypoints.append(("above", above))
    for name, xy in waypoints:
        target = geom.link_for_tcp([xy[0], xy[1], carry_z], quat); target[2] = min(target[2], carry_link_z(xy))
        try:
            legs.append(api._leg(name, arm, target, quat, "keep", max_primitives=16))
        except SkillBlocked:
            # lower by 3 cm once and go on: a blocked lateral leg at the carry height (L3K2 r4/r5)
            target[2] -= 0.03
            legs.append(api._leg(name + "_lower", arm, target, quat, "keep", max_primitives=12))
        _box_watch(api, box_before)
    drop_z = geo["bottom_z"] + BOX_DROP_ABOVE_BOTTOM_M + jitter[3]
    legs.append(api._leg("descend", arm, geom.link_for_tcp([above[0], above[1], drop_z], quat), quat, "keep", max_primitives=8))
    _box_watch(api, box_before)
    api._hold(5, gripper="open", arm=arm)
    api._hold(3)
    legs.append(api._chain_err(arm, geom.link_for_tcp([above[0], above[1], carry_z], quat), quat, "open", max_primitives=8))
    return {"carry_z": round(float(carry_z), 4), "drop_z": round(float(drop_z), 4),
            "above_xy": [round(float(v), 4) for v in above], "lid_dir": lid, "leg_errors": legs}


def _box_check(api, before, after, result, object, arm):
    obj = after["objects"][object]
    inside = None
    for key, value in (obj.get("checks") or {}).items():
        if key.startswith("is_pointA_in_B_functional_bbox"):
            inside = bool(value)
    box_after, box_before = after["objects"]["box"], before["objects"]["box"]
    tilt = geom.tilt_deg(box_after["quat"], geom.rest_up(api._rest_pose(after, "box")[1]))
    shift = math.dist(box_after["pos"][:2], box_before["pos"][:2])
    measures = {"in_box_bottom": inside, "box_tilt_deg": round(tilt, 1), "box_shift_m": round(shift, 4),
                "object_pos": [round(float(v), 4) for v in obj["pos"][:3]], "object_qualifies": obj.get("qualifies")}
    return (inside is True and tilt <= BOX_TILT_MAX_DEG and shift < BOX_SHIFT_MAX_M), measures


# ---------------------------------------------------------------------------------------------- grip_drag (skillsurface 816c8532)
# pushT/port/push_rot.py, renamed: grip the block, drag it flat on the table onto its pad, let go, lift, go home. Each stage
# needs the block's pose once, before the fingers come over it: the drag then follows the gripper. Every reading comes after
# the hand has stopped (_gd_settle). Perturbation (scripted calls only): grip point along the stem +-4 mm, step length x0.8..1.2.

GD_TARGET_PREFIX = "target_"
GD_TOL_XY_M, GD_TOL_DEG = 0.007, 7.0  # the task's own tolerances
GD_RETRY_XY_M, GD_RETRY_DEG = 0.005, 5.0  # after letting go, past these another stage starts
GD_STEP_M, GD_STEP_RAD = 0.02, 0.15
GD_LINK_TO_TIP_M = 0.1576
GD_TIP_ABOVE_TABLE_M = 0.005
GD_HOVER_TIP_ABOVE_TABLE_M = 0.055
GD_BLOCK_HALF_HEIGHT_M = 0.0075
GD_GRIPS = {"stem": {"point": (0.01, 0.0), "turn": 0.0},  # finger line along the block's y axis, the sides of the stem
            "bar": {"point": (-0.03, 0.022), "turn": math.pi / 2}}  # along its x axis, the crossbar's two long faces
GD_BASES = {"left": (-0.3, -0.45), "right": (0.3, -0.45)}  # env_cfg/robot/dual_x5.yml
GD_REACH_M = 0.45
GD_WRIST_MAX_DEG = 118.0  # review.guard.wrist_turn_deg 120
GD_MAX_STAGES = 5
GD_RESERVE_ROWS = 40  # the way home
GD_STAGE_MIN_ROWS = 40
GD_HOLDS = 2  # holds of 5 rows, closing and opening
GD_REGRIP_TURN_RAD = 1.0  # a wrist change above this goes through the start pose
GD_SETTLE_M, GD_SETTLE_RAD = 0.0005, 0.003  # measured change over a hold of 2 rows: the arm has caught up
GD_SETTLE_HOLDS = 3


def _gd_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _gd_rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _gd_tool(psi):
    """The tool straight down, its z axis along the world yaw ``psi``: its y axis, the finger line, is 90 degrees from it."""
    return geom.unit(geom.quat_mul((math.cos(psi / 2), 0.0, 0.0, math.sin(psi / 2)), (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)))


def _gd_pose(xy, link_z, quat):
    position = np.array([xy[0], xy[1], link_z], dtype=float) + geom.rot(quat) @ np.asarray(TCP_OFFSET)
    return {"position": [float(v) for v in position], "quaternion_wxyz": [float(v) for v in quat]}


def _gd_error(block, pad):
    """(position error, yaw error) of the block against the pad; both come from the provider."""
    return float(np.linalg.norm(np.asarray(pad["xy"]) - np.asarray(block["xy"]))), _gd_wrap(pad["yaw"] - block["yaw"])


def _gd_note(provider, pad):
    if not provider.diagnostic:
        return None
    xy, yaw = _gd_error(provider.t_pose(), pad)
    return [round(xy, 4), round(abs(math.degrees(yaw)), 1)]


def _gd_first_arm(block, pad):
    """The arm with the smaller reach to block and pad."""
    return min(GD_BASES, key=lambda arm: max(math.dist(block["xy"], GD_BASES[arm]), math.dist(pad["xy"], GD_BASES[arm])))


def _gd_plan(block, pad, arm_now, refs):
    """(path fraction, arm, grip, flip): what carries the block furthest along the straight path; ties keep the arm, then the stem."""
    best, score = None, -1.0
    t_xy, g_xy = np.asarray(block["xy"]), np.asarray(pad["xy"])
    dyaw = _gd_wrap(pad["yaw"] - block["yaw"])
    for arm, base in GD_BASES.items():
        for name, grip in GD_GRIPS.items():
            for flip in (0.0, math.pi):
                end = -1.0
                for s in np.linspace(0.0, 1.0, 41):
                    yaw = block["yaw"] + s * dyaw
                    at = t_xy + s * (g_xy - t_xy) + _gd_rot2(yaw) @ np.asarray(grip["point"])
                    turn = math.degrees(angle_between(refs[arm], _gd_tool(yaw + grip["turn"] + flip)))
                    if float(np.linalg.norm(at - np.asarray(base))) > GD_REACH_M or turn > GD_WRIST_MAX_DEG:
                        break
                    end = float(s)
                value = end + (0.02 if arm == arm_now else 0.0) + (0.01 if name == "stem" else 0.0)
                if end >= 0.0 and value > score:
                    best, score = (end, arm, name, flip), value
    return best


def _gd_home(api, arm, log):
    start = api._state()["initial_eef"][arm]
    out = api.move_to(arm, _gd_pose(start["position"][:2], start["position"][2], start["quaternion_wxyz"]), "keep", tolerance_m=0.02, max_primitives=16)
    log.append({"home": arm, "reached": out["reached"], "rows": out["rows"], "refused": out["refused"]})


def _gd_settle(api, arm):
    """Hold until the hand has stopped following its last command: what is read or let go of then has stopped too."""
    for _ in range(GD_SETTLE_HOLDS):
        was = api._state()["eef"][arm]
        api._hold(2)
        now = api._state()["eef"][arm]
        if math.dist(was["position"], now["position"]) < GD_SETTLE_M and angle_between(was["quaternion_wxyz"], now["quaternion_wxyz"]) < GD_SETTLE_RAD:
            return


def _gd_stage(api, provider, grip_x, step, block, pad, plan, z, hover_z, log):
    """One grip: over the block, down, close, drag, open, up."""
    end, arm, name, flip = plan
    grip = GD_GRIPS[name]
    point = np.asarray(grip["point"]) + (np.array([grip_x, 0.0]) if name == "stem" else 0.0)
    t_xy, g_xy = np.asarray(block["xy"]), np.asarray(pad["xy"])
    t_yaw, dyaw = block["yaw"], _gd_wrap(pad["yaw"] - block["yaw"])
    psi0 = t_yaw + grip["turn"] + flip
    over = t_xy + _gd_rot2(t_yaw) @ point
    now = api._state()["eef"][arm]
    if now["position"][2] < hover_z - 0.005:
        api.move_to(arm, _gd_pose(now["position"][:2], hover_z, now["quaternion_wxyz"]), "open", tolerance_m=0.01, max_primitives=6)
    api.move_to(arm, _gd_pose(over, hover_z, _gd_tool(psi0)), "open", tolerance_m=0.003, max_primitives=16)
    down = api.move_to(arm, _gd_pose(over, z, _gd_tool(psi0)), "open", tolerance_m=0.002, max_primitives=6)
    for _ in range(GD_HOLDS):
        api._hold(5, gripper="closed", arm=arm)
    closed, opening = _gd_note(provider, pad), api._state()["eef"][arm]["gripper_opening"]
    # Along the path, as far as the plan goes: the grip point keeps its place on the block.
    dist, turn = end * float(np.linalg.norm(g_xy - t_xy)), end * dyaw
    count = max(1, math.ceil(max(dist / (step * GD_STEP_M), abs(turn) / (step * GD_STEP_RAD))))
    stop = "there"
    for i in range(1, count + 1):
        s = end * i / count
        yaw = t_yaw + s * dyaw
        target = t_xy + s * (g_xy - t_xy) + _gd_rot2(yaw) @ point
        last = i == count
        out = api.move_to(arm, _gd_pose(target, z, _gd_tool(yaw + grip["turn"] + flip)), "keep", tolerance_m=0.001 if last else 0.002, max_primitives=6 if last else 2)
        if out["refused"] or out["blocked"]:
            stop = "refused: " + str(out["refused"])[:120] if out["refused"] else "blocked"
            break
    _gd_settle(api, arm)
    held = _gd_note(provider, pad)
    for _ in range(GD_HOLDS):
        api._hold(5, gripper="open", arm=arm)
    opened = _gd_note(provider, pad)
    here = api._state()["eef"][arm]
    api.move_to(arm, _gd_pose(here["position"][:2], hover_z, here["quaternion_wxyz"]), "open", tolerance_m=0.01, max_primitives=6)
    log.append({"stage": name, "arm": arm, "flip": flip != 0.0, "path_fraction": round(end, 3), "drag_steps": count, "stop": stop,
                "opening_held": round(float(opening), 3), "descent_reached": down["reached"], "rows_left": api._state()["remaining_rows"],
                "block": {"closed": closed, "before_open": held, "opened": opened}})


def _gd_precondition(api, object, arm):
    provider = SkillPoses(api, object)
    xy, yaw = _gd_error(provider.t_pose(), provider.target_pose())
    if xy < GD_TOL_XY_M and abs(math.degrees(yaw)) < GD_TOL_DEG:
        return False, "already within tolerance"
    return True, f"xy error {xy:.3f} m, yaw error {math.degrees(yaw):.1f} deg"


def _gd_run(api, rng, object, arm):
    provider = SkillPoses(api, object)
    grip_x = float(rng.uniform(-0.004, 0.004))
    step = float(rng.uniform(0.8, 1.2)) or 1.0
    log = []
    state = api._state()
    refs = {a: state["eef"][a]["quaternion_wxyz"] for a in GD_BASES}
    pad = provider.target_pose()  # it stays put, and later the block covers it
    block = provider.t_pose()
    table_z = block["z"] - GD_BLOCK_HALF_HEIGHT_M
    z, hover_z = table_z + GD_TIP_ABOVE_TABLE_M + GD_LINK_TO_TIP_M, table_z + GD_HOVER_TIP_ABOVE_TABLE_M + GD_LINK_TO_TIP_M
    current, stop, stages = arm, "stages", 0
    try:
        for stages in range(1, GD_MAX_STAGES + 1):
            if stages > 1 and provider.hand_hides_block:
                _gd_home(api, current, log)
            _gd_settle(api, current)
            block = provider.t_pose()
            xy, yaw = _gd_error(block, pad)
            log.append({"read": [round(xy, 4), round(abs(math.degrees(yaw)), 1)], "rows_left": api._state()["remaining_rows"]})
            if xy < GD_RETRY_XY_M and abs(math.degrees(yaw)) < GD_RETRY_DEG:
                stop = "there"
                break
            if api._state()["remaining_rows"] < GD_RESERVE_ROWS + GD_STAGE_MIN_ROWS:
                stop = "budget"
                break
            plan = _gd_plan(block, pad, current, refs)
            if plan is None or plan[0] <= 0.0:
                stop = "no_grip"
                break
            wrist = angle_between(api._state()["eef"][plan[1]]["quaternion_wxyz"], _gd_tool(block["yaw"] + GD_GRIPS[plan[2]]["turn"] + plan[3]))
            if plan[1] != current or (wrist > GD_REGRIP_TURN_RAD and stages > 1):
                _gd_home(api, current, log)
            current = plan[1]
            _gd_stage(api, provider, grip_x, step, block, pad, plan, z, hover_z, log)
        else:
            _gd_home(api, current, log)
            _gd_settle(api, current)
            xy, yaw = _gd_error(provider.t_pose(), pad)
            stop = "there" if xy < GD_RETRY_XY_M and abs(math.degrees(yaw)) < GD_RETRY_DEG else "stages"
        _gd_home(api, current, log)
        api._hold(2)
    except (BudgetExhausted, SkillRefused) as exc:
        log.append({"cut_short": f"{type(exc).__name__}: {exc}"[:200]})
        stop = "cut_short"
    return {"stop": stop, "stages": stages, "grip_x_m": round(grip_x, 4), "step_scale": round(step, 3), "last_arm": current, "log": log}


def _gd_check(api, before, after, result, object, arm):
    provider = SkillPoses(api, object)
    xy, yaw = _gd_error(provider.t_pose(), provider.target_pose())
    return xy < GD_TOL_XY_M and abs(math.degrees(yaw)) < GD_TOL_DEG, {
        "xy_error_m": round(xy, 4), "yaw_error_deg": round(abs(math.degrees(yaw)), 1), "task_success_checks": provider.checks()}


# ---------------------------------------------------------------------------------------------- yaw_gate_place (skillsurface d5401da0)
# pack/port/yaw_gate_place.py: the held item is tightened and turned in hand to an accepted heading, placed in the box from the
# robot side above the rim, released fully open, lifted 2 cm straight up, and the tool leaves along its own axis. The numbers
# come from one start (R08 random g2 i=634, right arm, car); pack/README.md says what that does and does not cover.

YGP_MAX_ROWS = 120
YGP_DEFAULTS = {"front_local": None, "held_turn_deg": 0.0, "grip_command": 0.40, "turn_tcp": None, "segment_deg": 17.0,
                "carry_tilt_deg": 25.0, "carry_clear_m": 0.04, "spare_deg": 20.0}
YGP_HELD_RADIUS_M, YGP_HOLD_MAX = 0.12, 0.75
YGP_DROP_ABOVE_BOTTOM_M = 0.13
YGP_WORLD_LIMIT_DEG, YGP_BOX_LIMIT_DEG = 60.0, 45.0
YGP_TILT_LIMIT_DEG, YGP_BOX_TILT_MAX_DEG, YGP_BOX_SHIFT_MAX_M = 30.0, 15.0, 0.02  # round 7: 45 let L3K6 r1 in at 42 deg, and the tighten took it to 69
YGP_ARM_BASE = {"right": (0.3, -0.45), "left": (-0.3, -0.45)}  # env_cfg/robot/dual_x5.yml default_root_pos
YGP_TURN_TCP = {"right": (0.22, -0.15, 0.93), "left": (-0.22, -0.15, 0.93)}  # right tuned at i=634; left is its mirror, never run
YGP_TURN_RANGE_DEG = (-119.0, 189.0)
YGP_SLIP_M = 0.02


def _ygp_wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _ygp_heading(vector):
    return math.degrees(math.atan2(vector[1], vector[0]))


def _ygp_elevation(vector):
    return math.degrees(math.asin(max(-1.0, min(1.0, float(vector[2]) / max(1e-9, float(np.linalg.norm(vector)))))))


def _ygp_rotvec(a, b):
    """The world-frame rotation vector from quaternion a to quaternion b."""
    w, x, y, z = a
    d = np.asarray(geom.quat_mul(b, [w, -x, -y, -z]), dtype=float)
    d = -d if d[0] < 0 else d
    n = float(np.linalg.norm(d[1:]))
    return np.zeros(3) if n < 1e-12 else d[1:] / n * 2.0 * math.atan2(n, float(d[0]))


def _ygp_rel_ok(h, eps):
    d = abs(_ygp_wrap(h - eps))
    return d < YGP_BOX_LIMIT_DEG or d > 180.0 - YGP_BOX_LIMIT_DEG


def _ygp_box_eps(poses):
    a = _ygp_wrap(_ygp_heading(poses.box_axes()[1]))
    return _ygp_wrap(a - 180.0) if abs(a) > 90.0 else a


def _ygp_options(api):
    options = {**YGP_DEFAULTS, **getattr(api, "_ygp_given", {})}
    if options["front_local"] is None:
        raise ValueError("yaw_gate_place needs front_local: the item's front axis in its own frame")
    return options


def _ygp_tcp(entry):
    return np.asarray(geom.tool_center({"pos": entry["position"], "quat": entry["quaternion_wxyz"]}))


def _ygp_precondition(api, object, arm):
    options = _ygp_options(api)
    poses = SkillPoses(api, object, options["front_local"])
    position = poses.object_position(object)
    if position is None or poses.object_position("box") is None:
        return False, "object or box not located"
    if poses.ambiguous(object):
        return False, "the item's front and back are not told apart"
    eef = api._state()["eef"][arm]
    if math.dist(position, _ygp_tcp(eef)) > YGP_HELD_RADIUS_M or eef["gripper_command"] > YGP_HOLD_MAX:
        return False, "the object is not held"
    tilt = poses.box_tilt_deg()
    if tilt is None or tilt > YGP_BOX_TILT_MAX_DEG:
        return False, "the box is not upright"
    if poses.box_geometry() is None:
        return False, "no box geometry"
    front = poses.front(object)
    h, e = _ygp_heading(front), _ygp_elevation(front)
    if abs(e) > YGP_TILT_LIMIT_DEG:
        return False, f"elevation {e:.0f} deg: regrasp, not a turn"
    if abs(_ygp_wrap(h)) < YGP_WORLD_LIMIT_DEG and _ygp_rel_ok(h, _ygp_box_eps(poses)):
        return False, f"heading {h:.0f} deg is already accepted"
    if not _ygp_slots(api, poses, object, arm):
        # round 7 (L3K6 r2: the right arm was sent to a slot it was never seen at, IK missed by 8-10 cm, the hammer fell)
        return False, f"no slot in the box within the {arm} arm's reach: use the other arm"
    return True, f"heading {h:.0f} deg, elevation {e:.0f} deg"


def _ygp_slots(api, poses, object, arm):
    """The slot candidates inside the box on the arm's side, kept to the cells the arm was ever seen at (reach table); all of
    them when there is no table for the arm."""
    geo = poses.box_geometry()
    if geo is None:
        return []
    center, (ex, ey) = np.asarray(geo["center"][:2]), (a[:2] for a in poses.box_axes())
    arm_base = np.asarray(YGP_ARM_BASE[arm])
    grid = [center + a * ex + b * ey for a in (-0.03, 0.0, 0.03) for b in (-0.05, 0.0, 0.05)]
    near = [g for g in grid if np.linalg.norm(g - arm_base) <= np.linalg.norm(center - arm_base)]
    table = getattr(api, "reach_arms", None) or {}
    if not ((table.get("arms") or {}).get(arm)):
        return near
    return [g for g in near if arm_reaches(table, arm, float(g[0]), float(g[1]))]


def _ygp_step(api, arm, link, quat):
    """One primitive of 5 rows toward (link, quat), clipped to the per-primitive limits from the measured pose. Five rows, not
    move_to's fewest: the turn stays at the 3.4 deg per row it was validated at."""
    now = api._state()["eef"][arm]
    p, q = np.asarray(now["position"]), np.asarray(now["quaternion_wxyz"])
    dp, rv = np.asarray(link) - p, _ygp_rotvec(q, quat)
    dist, ang = float(np.linalg.norm(dp)), float(np.linalg.norm(rv))
    frac = min(1.0, 0.048 / max(dist, 1e-9), 0.33 / max(ang, 1e-9))
    api._eef(arm, p + dp * frac, geom.unit(geom.quat_mul(geom.quat_from_rotvec(rv * frac), q)), "keep", 5)


def _ygp_run(api, rng, object, arm):
    options = _ygp_options(api)
    poses = SkillPoses(api, object, options["front_local"])
    spare = float(options["spare_deg"])
    jitter_xy, jitter_z, jitter_h = rng.uniform(-0.01, 0.01, 2), rng.uniform(-0.01, 0.01, 2), float(rng.uniform(-5.0, 5.0))

    def sample():
        position, now = poses.object_position(object), api._state()["eef"][arm]
        return position, now, math.dist(position, _ygp_tcp(now)), poses.front(object)

    def move(tcp, quat, tolerance, primitives):
        reply = api.move_to(arm, {"position": [float(v) for v in tcp], "quaternion_wxyz": [float(v) for v in quat]}, "keep",
                            tolerance_m=tolerance, max_primitives=primitives)
        return {"reached": reply["reached"], "blocked": reply["blocked"], "m": round(reply["ik_error"]["position_m"], 4)}

    geo = poses.box_geometry()
    # 1 tighten: at 0.578 this item spreads the fingers to about the command itself, so nothing clamps it
    api._set_opening(arm, float(options["grip_command"]), 2)
    # round 7 (L3K6 r1: the tighten turned the hammer 60 deg in the fingers and raised its elevation 42 -> 69 deg; the
    # turn planned from the pre-tighten pose then read "unreachable"): plan from the pose after the tighten, and an item
    # that tilted past the limit in the grip is a regrasp, not a turn
    obj, now, held0, front0 = sample()
    if abs(_ygp_elevation(front0)) > YGP_TILT_LIMIT_DEG:
        out = {"h_start": round(_ygp_heading(front0), 1), "e_start": round(_ygp_elevation(front0), 1), "outcome": "tilted_in_grip", "trace": []}
        api._ygp_out = out
        return out
    q0, tcp0 = np.asarray(now["quaternion_wxyz"]), _ygp_tcp(now)
    r0 = geom.rot(q0)
    carry_z = geo["top_z"] + float(options["carry_clear_m"]) + jitter_z[0]
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(r0[:, 0], down)
    upright = axis / max(1e-9, float(np.linalg.norm(axis))) * math.acos(float(np.clip(r0[:, 0] @ down, -1.0, 1.0)))
    h_now = _ygp_heading(front0)
    h_up = _ygp_heading(geom.rot(geom.quat_from_rotvec(upright)) @ front0)
    eps = _ygp_box_eps(poses)
    lo = max(-YGP_WORLD_LIMIT_DEG + spare, eps - YGP_BOX_LIMIT_DEG + spare)
    hi = min(YGP_WORLD_LIMIT_DEG - spare, eps + YGP_BOX_LIMIT_DEG - spare)
    if lo > hi:  # a box turned near 90 deg leaves less than the margin: the middle of what the two rules leave (never run)
        lo = hi = (max(-YGP_WORLD_LIMIT_DEG, eps - YGP_BOX_LIMIT_DEG) + min(YGP_WORLD_LIMIT_DEG, eps + YGP_BOX_LIMIT_DEG)) / 2.0
    plus, minus = (lo - h_up) % 360.0, (hi - h_up) % 360.0 - 360.0
    base = float(options["held_turn_deg"]) + _ygp_wrap(h_up - h_now)
    turn = min([d for d in (plus, minus) if YGP_TURN_RANGE_DEG[0] <= base + d <= YGP_TURN_RANGE_DEG[1]] or [plus, minus], key=abs)
    target_h = h_up + turn + jitter_h
    turn += jitter_h
    out = {"h_start": round(h_now, 1), "eps": round(eps, 1), "band": [round(lo, 1), round(hi, 1)], "turn_deg": round(turn, 1),
           "target_h": round(_ygp_wrap(target_h), 1), "carry_z": round(carry_z, 4), "outcome": None, "trace": []}
    api._ygp_out = out  # read by _ygp_check when the row budget ends the run

    def note(tag, extra=None):
        position, measured, held, front = sample()
        out["trace"].append({"tag": tag, "row": api._skill_used, "h": round(_ygp_heading(front), 1), "e": round(_ygp_elevation(front), 1),
                             "held_m": round(held, 4), "item_z": round(float(position[2]), 4),
                             "opening": round(float(measured["gripper_opening"]), 3), "extra": extra})

    # the turn, closed on the heading: rotate about world z, tool coming upright, tool centre going to the low outer point
    turn_end = np.array(options["turn_tcp"] if options["turn_tcp"] is not None else YGP_TURN_TCP[arm], dtype=float)
    sign = 1.0 if turn > 0 else -1.0
    commanded, k = 0.0, 0
    while True:
        obj, now, held, front = sample()
        left = (sign * (target_h - _ygp_heading(front))) % 360.0
        if left > 300.0 or left < 6.0 or k >= 20:  # within 6 deg, or past the target
            break
        commanded += sign * min(float(options["segment_deg"]), left)
        k += 1
        s = min(1.0, abs(commanded) / max(1.0, abs(turn)))
        tilt = geom.unit(geom.quat_mul(geom.quat_from_rotvec(upright * s), q0))
        goal_q = geom.unit(geom.quat_mul(geom.quat_from_rotvec(np.array([0.0, 0.0, math.radians(commanded)])), tilt))
        _ygp_step(api, arm, geom.link_for_tcp(tcp0 + (turn_end - tcp0) * s, goal_q), goal_q)
        obj, now, held, front = sample()
        if held > held0 + YGP_SLIP_M or abs(_ygp_elevation(front)) > 60.0:
            out["outcome"] = "slip_in_turn"
            note(f"turn{k}")
            return out
    note("turned", k)
    obj, now, held, front = sample()
    if abs(_ygp_wrap(_ygp_heading(front) - target_h)) > 15.0:
        out["outcome"] = "unreachable_turn"
        return out
    # 2 the slot: inside the box, on the arm's side of it, away from what is there
    others = poses.placed_items(object)
    arm_base = np.asarray(YGP_ARM_BASE[arm])
    near = _ygp_slots(api, poses, object, arm)  # round 7: only cells this arm was ever seen at
    slot = max(near, key=lambda g: min([float(np.linalg.norm(g - o)) for o in others] or [0.0]))
    out["slot"] = [round(float(v), 4) for v in slot]
    robot_edge_y = float(np.asarray(geo["bottom"])[:, 1].min()) - 0.05
    # 3 lean the tool away from the arm's base for the carry, keep the heading, up, in from the robot side above the rim
    quat = np.asarray(now["quaternion_wxyz"])
    if options["carry_tilt_deg"]:
        radial = (slot - arm_base) / max(1e-9, float(np.linalg.norm(slot - arm_base)))
        t = math.radians(float(options["carry_tilt_deg"]))
        lean = np.array([radial[0] * math.sin(t), radial[1] * math.sin(t), -math.cos(t)])
        x_now = geom.rot(quat)[:, 0]
        axis = np.cross(x_now, lean)
        rv = axis / max(1e-9, float(np.linalg.norm(axis))) * math.acos(float(np.clip(x_now @ lean, -1.0, 1.0)))
        leaned = geom.rot(geom.quat_from_rotvec(rv)) @ front
        keep = geom.quat_from_rotvec(np.array([0.0, 0.0, math.radians(_ygp_wrap(_ygp_heading(front) - _ygp_heading(leaned)))]))
        quat = geom.unit(geom.quat_mul(keep, geom.quat_mul(geom.quat_from_rotvec(rv), quat)))
    tcp_now = _ygp_tcp(now)
    up = move([tcp_now[0], tcp_now[1], carry_z], quat, 0.008, 6)
    note("up", up)
    obj, now, held, front = sample()
    tcp_xy = slot - (obj[:2] - _ygp_tcp(now)[:2]) + jitter_xy
    edge = move([tcp_xy[0], robot_edge_y, carry_z], quat, 0.008, 6)
    obj, now, held, front = sample()
    tcp_xy = slot - (obj[:2] - _ygp_tcp(now)[:2]) + jitter_xy
    over = move([tcp_xy[0], tcp_xy[1], carry_z], quat, 0.008, 4)
    note("over", [edge, over])
    obj, now, held, front = sample()
    if held > held0 + YGP_SLIP_M:
        out["outcome"] = "slip_in_transit"
        return out
    # 4 down
    drop_z = geo["bottom_z"] + YGP_DROP_ABOVE_BOTTOM_M + jitter_z[1]
    note("down", move([tcp_xy[0], tcp_xy[1], drop_z], quat, 0.006, 4))
    out["drop_z"] = round(drop_z, 4)
    obj, now, held, front = sample()
    if abs(_ygp_wrap(_ygp_heading(front))) >= YGP_WORLD_LIMIT_DEG:
        out["outcome"] = "heading_off_before_release"
        return out
    # 5 still, open fully, 2 cm straight up, then out along the tool's own axis: an open short of about 0.8 does not let go
    # of this item, and it is carried up on the way out (pack/README.md)
    api._hold(3)
    note("still")
    api._hold(2, gripper="open", arm=arm)
    api._hold(5)
    note("opened")
    tcp_now = _ygp_tcp(api._state()["eef"][arm])
    note("up2cm", move(tcp_now + np.array([0.0, 0.0, 0.02]), quat, 0.004, 2))
    tcp_now = _ygp_tcp(api._state()["eef"][arm])
    leave = tcp_now - geom.rot(quat)[:, 0] * max(0.08, carry_z - float(tcp_now[2]))
    for _ in range(3):
        move(leave, quat, 0.008, 1)
    note("left")
    api._hold(5)
    api._hold(5)
    api._hold(3)
    note("settled")
    out["outcome"] = "done"
    return out


def _ygp_check(api, before, after, result, object, arm):
    """The judge, on the reads ``_run_skill`` took."""
    options = _ygp_options(api)
    item = after["objects"][object]
    box_after, box_before = after["objects"]["box"], before["objects"]["box"]
    shift = math.dist(box_after["pos"][:2], box_before["pos"][:2])
    kept = [label for label, entry in before["objects"].items() if label not in (object, "box") and entry.get("qualifies")]
    lost = [label for label in kept if not after["objects"][label].get("qualifies")]
    front = geom.rot(item["quat"]) @ np.asarray(options["front_local"], dtype=float)
    measures = {"object_qualifies": item.get("qualifies"), "checks": item.get("checks"), "h": round(_ygp_heading(front), 1),
                "e": round(_ygp_elevation(front), 1), "object_pos": [round(float(v), 4) for v in item["pos"][:3]], "kept": kept,
                "lost": lost, "box_shift_m": round(shift, 4), "rows": api._skill_used,
                "run": result or getattr(api, "_ygp_out", None)}
    return bool(item.get("qualifies")) and not lost and shift <= YGP_BOX_SHIFT_MAX_M and api._skill_used <= YGP_MAX_ROWS, measures


# ---------------------------------------------------------------------------------------------- grip_drag_obs (skillsurface 827fe3ed)
# Knows only what it can observe: ``api.locate`` for the block and its pad, ``_state`` for the arms. No ``truth``, no ``_poses``, no task
# checks. Whether it held the block: the opening after closing and before letting go, then the interaction: the first grip of a call drags
# 1 cm and lets go, the next locate says whether the block came along; every later stage answers that over its whole drag. Whether it
# finished: a locate with the hands away, confirmed by a second from another hand position, and the arms back. A reading alone never moves
# the block near its pad: a correction carries a reading's error into the block. A host that stops executing rows ends it with no verdict.
GDO_DONE_XY_M, GDO_DONE_DEG = 0.007, 7.0  # the task's own tolerances, on a reading
GDO_STOP_XY_M, GDO_STOP_DEG = 0.0053, 4.1  # two readings in a row inside this: done. Twice the stub's noise: per axis 2.67 mm and 2.07 degrees; the real locate needs its own
GDO_MOVE_XY_M, GDO_MOVE_DEG = 0.0053, 4.1  # the correction's lower bound: below this nothing moves. Above STOP's line, this would be the band of the hysteresis
GDO_AGREE_XY_M, GDO_AGREE_DEG = 0.0053, 4.1  # two readings further apart than this: at least one is wrong
GDO_SAME_M = 0.0001  # two readings this close are the same picture: no new evidence
GDO_NEAR_XY_M, GDO_NEAR_DEG = 0.03, 15.0  # further than this one reading is enough: its error is put right later
GDO_READS = 5  # readings per look near the pad, or after a miss
GDO_SHIFT_M = 0.03  # the hand moves this much up between them, so the wrist cameras see something else
GDO_CONFIDENCE_MIN, GDO_VIEWS_MIN = 0.5, 1  # H-PT-g: the real T and pad are read from one camera, a known outline against a learned colour; its confidence is the fit's
GDO_CLEAR_M = 0.16  # both hands this far from the block before a reading (0.15 and a margin)
GDO_RAISE_M = 0.05
GDO_RAISES = 2
GDO_HOME_XY_M, GDO_HOME_RAD = 0.15, math.radians(20.0)  # all_robot_back_to_origin, measured on the arms
GDO_GRIP_OPENING = (0.13, 0.19)  # fingers on a 2 cm face read 0.159..0.160
GDO_PROBE_M = 0.01
GDO_CO_MOVE_MIN = 0.5  # of the hand's move, the block's move along it must be at least this, or the hand's move less the allowance if that is less
GDO_CO_MOVE_ALLOWANCE_M = 0.008  # two readings' noise along one line; only when the opening says the fingers are still on the block
GDO_CO_MOVE_FROM_M = 0.005  # a shorter hand move says nothing against the readings' noise
GDO_PROBE_LONGER_M = 0.03  # after a 1 cm drag that did not show: this far, where the noise matters less
GDO_PROBE_TRIES = 2
GDO_MISS_TRIES = 3  # closings in a row on nothing before giving up
GDO_DULL_TRIES = 2  # full drags in a row that did not carry the block
GDO_MAX_STAGES = 6
GDO_RESERVE_ROWS = 45  # the way home and a last reading
GDO_STAGE_MIN_ROWS = 80
GDO_HOME_TRIES = 3
GDO_SETTLE_M, GDO_SETTLE_RAD = 0.0005, 0.003  # measured change over a hold of 2 rows: the arm has caught up
GDO_SETTLE_HOLDS = 3


def _gdo_usable(reading):
    return bool(reading) and reading["confidence"] >= GDO_CONFIDENCE_MIN and reading["views"] >= GDO_VIEWS_MIN


def _gdo_plain(reading):
    """{"xy", "yaw", "z", "confidence"}: the best-scoring yaw. Not the one closest to the pad: that one would pass a block lying the wrong way round."""
    best = max(reading["yaw"], key=lambda solution: solution["score"])
    return {"xy": [float(v) for v in reading["pos"][:2]], "z": float(reading["pos"][2]), "yaw": math.radians(float(best["deg"])),
            "confidence": float(reading["confidence"])}


def _gdo_sure(api, *reads):
    """Every reading is confident enough to call the block there: the provider's line (LOCATE_DONE_CONFIDENCE), else the acting one."""
    line = getattr(api, "_locate_done_confidence", None)
    line = GDO_CONFIDENCE_MIN if line is None else line
    return all(r.get("confidence") is not None and r["confidence"] >= line for r in reads)


def _gdo_within(block, pad, xy_m, deg):
    xy, yaw = _gd_error(block, pad)
    return xy < xy_m and abs(math.degrees(yaw)) < deg


def _gdo_first_arm(block, pad):
    """The arm with the smaller reach to block and pad."""
    return min(GD_BASES, key=lambda arm: max(math.dist(block["xy"], GD_BASES[arm]), math.dist(pad["xy"], GD_BASES[arm])))


def _gdo_plan(block, pad, arm_now, refs):
    """(path fraction, arm, grip, flip): what carries the block furthest along the straight path; ties keep the arm, then the stem."""
    best, score = None, -1.0
    t_xy, g_xy = np.asarray(block["xy"]), np.asarray(pad["xy"])
    dyaw = _gd_wrap(pad["yaw"] - block["yaw"])
    for arm, base in GD_BASES.items():
        for name, grip in GD_GRIPS.items():
            for flip in (0.0, math.pi):
                end = -1.0
                for s in np.linspace(0.0, 1.0, 41):
                    yaw = block["yaw"] + s * dyaw
                    at = t_xy + s * (g_xy - t_xy) + _gd_rot2(yaw) @ np.asarray(grip["point"])
                    turn = math.degrees(angle_between(refs[arm], _gd_tool(yaw + grip["turn"] + flip)))
                    if float(np.linalg.norm(at - np.asarray(base))) > GD_REACH_M or turn > GD_WRIST_MAX_DEG:
                        break
                    end = float(s)
                value = end + (0.02 if arm == arm_now else 0.0) + (0.01 if name == "stem" else 0.0)
                if end >= 0.0 and value > score:
                    best, score = (end, arm, name, flip), value
    return best


class _GdoHostEnded(RuntimeError):
    """A hold ran no rows: the host has stopped the arms. Nothing read from here on says anything about what the skill did."""


def _gdo_settle(api, arm):
    """Hold until the hand has stopped following its last command: what is read or let go of then has stopped too."""
    for _ in range(GDO_SETTLE_HOLDS):
        was, used = api._state()["eef"][arm], api._skill_used
        api._hold(2)
        if api._skill_used == used:
            raise _GdoHostEnded("a hold ran no rows")
        now = api._state()["eef"][arm]
        if math.dist(was["position"], now["position"]) < GDO_SETTLE_M and angle_between(was["quaternion_wxyz"], now["quaternion_wxyz"]) < GDO_SETTLE_RAD:
            return


def _gdo_shift(api, arm, k, log):
    """The hand ``k`` steps above its start pose, still: another view of the same scene."""
    start = api._state()["initial_eef"][arm]
    api.move_to(arm, _gd_pose(start["position"][:2], start["position"][2] + k * GDO_SHIFT_M, start["quaternion_wxyz"]), "keep", tolerance_m=0.005, max_primitives=6)


def _gdo_home(api, arm, log):
    """Back to the arm's start pose. A primitive call moves at most its primitives' worth, so it may take more than one."""
    start = api._state()["initial_eef"][arm]
    out = {"reached": False, "rows": 0}
    for _ in range(GDO_HOME_TRIES):
        out = api.move_to(arm, _gd_pose(start["position"][:2], start["position"][2], start["quaternion_wxyz"]), "keep", tolerance_m=0.02, max_primitives=16)
        if out["reached"] or out["refused"]:
            break
    log.append({"home": arm, "reached": out["reached"], "refused": out["refused"]})


def _gdo_raise(api, arm):
    now = api._state()["eef"][arm]
    api.move_to(arm, _gd_pose(now["position"][:2], now["position"][2] + GDO_RAISE_M, now["quaternion_wxyz"]), "keep", tolerance_m=0.01, max_primitives=6)


def _gdo_read(api, label, near, log):
    """A reading with both hands away and still; a low-confidence one raises the hands and asks again. None if it never improves."""
    if near is not None:
        for arm in GD_BASES:
            if math.dist(api._tcp(arm), near) < GDO_CLEAR_M:
                _gdo_raise(api, arm)
    for arm in GD_BASES:
        _gdo_settle(api, arm)
    for attempt in range(GDO_RAISES + 1):
        reading = api.locate(label)
        if _gdo_usable(reading):
            return reading
        log.append({"low_confidence": label, "confidence": None if not reading else reading["confidence"], "views": None if not reading else reading["views"]})
        if attempt < GDO_RAISES:
            for arm in GD_BASES:
                _gdo_raise(api, arm)
            for arm in GD_BASES:
                _gdo_settle(api, arm)
    return None


def _gdo_apart(a, b):
    return float(np.linalg.norm(np.asarray(a["xy"]) - np.asarray(b["xy"]))), abs(math.degrees(_gd_wrap(a["yaw"] - b["yaw"])))


def _gdo_median(reads):
    yaw0 = reads[0]["yaw"]
    sure = [r["confidence"] for r in reads if r.get("confidence") is not None]  # the hand's last grip point is a witness, not a reading
    return {"xy": [float(v) for v in np.median([r["xy"] for r in reads], axis=0)], "z": reads[0]["z"], "yaw": yaw0 + float(np.median([_gd_wrap(r["yaw"] - yaw0) for r in reads])),
            "confidence": min(sure) if sure else None}


def _gdo_note_look(samples, pad, says):
    return {"look": [[round(_gd_error(r, pad)[0], 4), round(abs(math.degrees(_gd_error(r, pad)[1])), 1)] for r in samples], "says": says}


def _gdo_look(api, object, first, pad, arm, near, left, log):
    """("there" or "go", what to go by). Near the pad: more readings from other hand positions, up to GDO_READS; the same picture again counts for nothing. Two different samples in
    a row inside the stop line stop. Two different samples that agree are believed. Samples that disagree only ask for another; the last word is their median, with where the
    hand left the block (``left``, if the drag carried it) as one more witness."""
    if not _gdo_within(first, pad, GDO_NEAR_XY_M, GDO_NEAR_DEG):
        return "go", first
    samples = [first]
    for k in range(1, GDO_READS):
        _gdo_shift(api, arm, k, log)
        reading = _gdo_read(api, object, near, log)
        if reading is None or _gdo_apart(_gdo_plain(reading), samples[-1])[0] < GDO_SAME_M:
            continue
        samples.append(_gdo_plain(reading))
        a, b = samples[-2], samples[-1]
        if _gdo_within(a, pad, GDO_STOP_XY_M, GDO_STOP_DEG) and _gdo_within(b, pad, GDO_STOP_XY_M, GDO_STOP_DEG) and _gdo_sure(api, a, b):
            log.append(_gdo_note_look(samples, pad, "there"))
            return "there", b
        xy, deg = _gdo_apart(a, b)
        if xy < GDO_AGREE_XY_M and deg < GDO_AGREE_DEG:
            mean = _gdo_median([a, b])
            there = _gdo_within(mean, pad, GDO_MOVE_XY_M, GDO_MOVE_DEG)
            if there and not _gdo_sure(api, a, b):
                continue  # on the pad by readings not sure enough to say so: another sample, not a verdict
            log.append(_gdo_note_look(samples, pad, "agreed"))
            return ("there" if there else "go"), mean
    last = _gdo_median(samples + ([left] if left else []))
    there = _gdo_within(last, pad, GDO_MOVE_XY_M, GDO_MOVE_DEG)
    log.append(_gdo_note_look(samples, pad, "median" if not there or _gdo_sure(api, last) else "unsure"))
    return ("there" if there and _gdo_sure(api, last) else "go"), last


def _gdo_another(api, object, seen, arm, near, log):
    """A different sample than ``seen``, from other hand positions: the fingers just closed on nothing where it said the block was. ``seen`` if none comes."""
    for k in range(1, GDO_READS):
        _gdo_shift(api, arm, k, log)
        reading = _gdo_read(api, object, near, log)
        if reading is not None and _gdo_apart(_gdo_plain(reading), seen)[0] >= GDO_SAME_M:
            return _gdo_plain(reading)
    return seen


def _gdo_co_move(before, after, point, tcp_before, tcp_after, held):
    """(did the block come along, the grip point's move by the readings along the hand's measured move, the hand's move). None for the first when the hand hardly moved.
    ``held`` is the opening's word, at both ends of the drag: with it, the readings only have to not contradict it by more than their noise."""
    hand = np.asarray(tcp_after[:2]) - np.asarray(tcp_before[:2])
    length = float(np.linalg.norm(hand))
    if length < GDO_CO_MOVE_FROM_M:
        return None, None, length
    was = np.asarray(before["xy"]) + _gd_rot2(before["yaw"]) @ point
    now = np.asarray(after["xy"]) + _gd_rot2(after["yaw"]) @ point
    along = float((now - was) @ (hand / length))
    need = min(GDO_CO_MOVE_MIN * length, length - GDO_CO_MOVE_ALLOWANCE_M) if held else GDO_CO_MOVE_MIN * length
    return along >= need, along, length


def _gdo_stage(api, grip_x, step, block, pad, plan, table_z, probe_m, log):
    """One grip: over the block, down, close, check the grip, drag, open, up. Returns what the caller needs to judge the drag once it has read the block again."""
    end, arm, name, flip = plan
    z, hover_z = table_z + GD_TIP_ABOVE_TABLE_M + GD_LINK_TO_TIP_M, table_z + GD_HOVER_TIP_ABOVE_TABLE_M + GD_LINK_TO_TIP_M
    grip = GD_GRIPS[name]
    point = np.asarray(grip["point"]) + (np.array([grip_x, 0.0]) if name == "stem" else 0.0)
    t_xy, g_xy = np.asarray(block["xy"]), np.asarray(pad["xy"])
    t_yaw, dyaw = block["yaw"], _gd_wrap(pad["yaw"] - block["yaw"])
    psi0 = t_yaw + grip["turn"] + flip
    over = t_xy + _gd_rot2(t_yaw) @ point
    now = api._state()["eef"][arm]
    if now["position"][2] < hover_z - 0.005:
        api.move_to(arm, _gd_pose(now["position"][:2], hover_z, now["quaternion_wxyz"]), "open", tolerance_m=0.01, max_primitives=6)
    api.move_to(arm, _gd_pose(over, hover_z, _gd_tool(psi0)), "open", tolerance_m=0.003, max_primitives=16)
    down = api.move_to(arm, _gd_pose(over, z, _gd_tool(psi0)), "open", tolerance_m=0.002, max_primitives=6)
    for _ in range(GD_HOLDS):
        api._hold(5, gripper="closed", arm=arm)
    state = api._state()
    opening = float(state["eef"][arm]["gripper_opening"])
    missed = not GDO_GRIP_OPENING[0] <= opening <= GDO_GRIP_OPENING[1]
    entry = {"stage": name, "arm": arm, "flip": flip != 0.0, "probe_m": probe_m, "opening_held": round(opening, 3), "grip_miss": missed, "descent_reached": down["reached"]}
    stop, count = "grip_miss", 0
    hand_before = api._tcp(arm)
    if not missed:
        whole = t_xy + end * (g_xy - t_xy) + _gd_rot2(t_yaw + end * dyaw) @ point - over
        if probe_m:
            end = end * min(1.0, probe_m / max(float(np.linalg.norm(whole)), probe_m))
        dist, turn = end * float(np.linalg.norm(g_xy - t_xy)), end * dyaw
        count = max(1, math.ceil(max(dist / (step * GD_STEP_M), abs(turn) / (step * GD_STEP_RAD))))
        stop = "there"
        for i in range(1, count + 1):
            s = end * i / count
            yaw = t_yaw + s * dyaw
            target = t_xy + s * (g_xy - t_xy) + _gd_rot2(yaw) @ point
            last = i == count
            out = api.move_to(arm, _gd_pose(target, z, _gd_tool(yaw + grip["turn"] + flip)), "keep", tolerance_m=0.001 if last else 0.002, max_primitives=6 if last else 2)
            if out["refused"] or out["blocked"]:
                stop = "refused: " + str(out["refused"])[:120] if out["refused"] else "blocked"
                break
    _gdo_settle(api, arm)
    hand_after = api._tcp(arm)
    opening_after = float(api._state()["eef"][arm]["gripper_opening"])
    held = not missed and GDO_GRIP_OPENING[0] <= opening_after <= GDO_GRIP_OPENING[1]
    for _ in range(GD_HOLDS):
        api._hold(5, gripper="open", arm=arm)
    here = api._state()["eef"][arm]
    api.move_to(arm, _gd_pose(here["position"][:2], hover_z, here["quaternion_wxyz"]), "open", tolerance_m=0.01, max_primitives=6)
    log.append({**entry, "opening_before_release": round(opening_after, 3), "slipped": not missed and not held, "path_fraction": round(end, 4), "drag_steps": count, "stop": stop, "rows_left": api._state()["remaining_rows"]})
    left = {"xy": [float(v) for v in t_xy + end * (g_xy - t_xy)], "yaw": t_yaw + end * dyaw, "z": block["z"]}  # where the drag leaves the block, if it carried it
    return {"missed": missed, "held": held, "point": point, "before": hand_before, "after": hand_after, "entry": log[-1], "left": left}


def _gdo_home_measured(api):
    """The arms against their start poses, measured: what all_robot_back_to_origin asks."""
    state = api._state()
    out = {}
    for arm in GD_BASES:
        now, start = state["eef"][arm], state["initial_eef"][arm]
        out[arm] = {"m": round(max(abs(a - b) for a, b in zip(now["position"], start["position"])), 4), "rad": round(angle_between(now["quaternion_wxyz"], start["quaternion_wxyz"]), 3)}
    return out


def _gdo_run(api, rng, object):
    grip_x = float(rng.uniform(-0.004, 0.004))
    step = float(rng.uniform(0.8, 1.2)) or 1.0
    log = []
    state = api._state()
    refs = {a: state["eef"][a]["quaternion_wxyz"] for a in GD_BASES}
    current, stop, stages, seen, pad, left = None, "stages", 0, None, None, None
    probe_m, probes, misses, dull = GDO_PROBE_M, 0, 0, 0  # counted apart: a miss is the fingers' word, a probe that did not show is mostly the readings' noise
    try:
        first = _gdo_read(api, GD_TARGET_PREFIX + object, None, log)
        reading = _gdo_read(api, object, None, log) if first else None
        if first is None or reading is None:
            raise SkillRefused("no usable reading of the block or its pad")
        pad, seen = _gdo_plain(first), _gdo_plain(reading)  # the pad stays put, and later the block covers it
        table_z = pad["z"]
        current = _gdo_first_arm(seen, pad)
        for stages in range(1, GDO_MAX_STAGES + 1):
            xy, yaw = _gd_error(seen, pad)
            log.append({"read": [round(xy, 4), round(abs(math.degrees(yaw)), 1)], "rows_left": api._state()["remaining_rows"]})
            says, seen = _gdo_look(api, object, seen, pad, current, [*seen["xy"], seen["z"]], left, log)
            if says == "there":
                stop = "there"
                break
            if _gdo_within(seen, pad, GDO_MOVE_XY_M, GDO_MOVE_DEG):
                stop = "unsure"  # on the pad, but by readings below the provider's line: nothing to correct and no verdict
                break
            _gdo_home(api, current, log)
            if api._state()["remaining_rows"] < GDO_RESERVE_ROWS + GDO_STAGE_MIN_ROWS:
                stop = "budget"
                break
            plan = _gdo_plan(seen, pad, current, refs)
            if plan is None or plan[0] <= 0.0:
                stop = "no_grip"
                break
            if plan[1] != current:
                _gdo_home(api, current, log)
            current = plan[1]
            done = _gdo_stage(api, grip_x, step, seen, pad, plan, table_z, probe_m, log)
            _gdo_home(api, current, log)
            reading = _gdo_read(api, object, [*done["left"]["xy"], seen["z"]], log)
            if reading is None:
                stop, seen = "no_reading", None
                break
            after = _gdo_plain(reading)
            carried, along, hand = (None, None, 0.0) if done["missed"] else _gdo_co_move(seen, after, done["point"], done["before"], done["after"], done["held"])
            done["entry"].update(co_move=carried, along_m=None if along is None else round(along, 4), hand_m=round(hand, 4))
            seen, left = after, done["left"] if carried else None
            if done["missed"]:
                misses += 1
                if misses >= GDO_MISS_TRIES:
                    stop = "grip_lost"
                    break
                seen = _gdo_another(api, object, after, current, [*after["xy"], after["z"]], log)
                continue  # the same grip again, from a new sample
            misses = 0
            if probe_m:
                probes += 1
                if carried is not False or probes >= GDO_PROBE_TRIES:
                    probe_m = 0.0
                else:
                    probe_m = GDO_PROBE_LONGER_M
                continue
            dull = dull + 1 if carried is False else 0
            if dull >= GDO_DULL_TRIES:
                stop = "no_progress"
                break
        else:
            stop = "there" if _gdo_within(seen, pad, GDO_MOVE_XY_M, GDO_MOVE_DEG) and _gdo_sure(api, seen) else "stages"
        for arm in GD_BASES:  # the last reading was taken with the hands away; only the hands move from here
            _gdo_home(api, arm, log)
        api._hold(2)
    except _GdoHostEnded as exc:
        log.append({"host_ended": str(exc)})
        stop, seen = "host_ended", None
    except (BudgetExhausted, SkillRefused) as exc:
        log.append({"cut_short": f"{type(exc).__name__}: {exc}"[:200]})
        stop, seen = "cut_short", None
    return {"stop": stop, "stages": stages, "grip_x_m": round(grip_x, 4), "step_scale": round(step, 3), "last_arm": current, "log": log, "last_reading": seen, "pad": pad}


def _gdo_check(api, result):
    """The observable stand-in for the task's checks: a usable reading with the hand away, within the task's tolerances, arms back."""
    block, pad = result["last_reading"], result["pad"]
    arms = _gdo_home_measured(api)
    home = all(a["m"] <= GDO_HOME_XY_M and a["rad"] <= GDO_HOME_RAD for a in arms.values())
    if block is None or pad is None:
        return False, {"reading": None, "arms": arms}
    xy, yaw = _gd_error(block, pad)
    sure = _gdo_sure(api, block)
    return xy < GDO_DONE_XY_M and abs(math.degrees(yaw)) < GDO_DONE_DEG and home and sure, {
        "xy_read_m": round(xy, 4), "yaw_read_deg": round(abs(math.degrees(yaw)), 1), "confidence_read": block.get("confidence"), "sure": sure, "arms": arms}


def _gdo_call(api, object, seed, budget):
    """What ``SkillMethods.grip_drag_obs`` runs. Not ``_run_skill``: that reads ``_poses`` itself, around the skill."""
    if not isinstance(object, str):
        raise ValueError("grip_drag_obs takes an object label")
    out = {"skill": "grip_drag_obs", "object": object, "status": None, "passed": False, "measures": {}, "rows_used": 0, "primitives": 0, "error": None, "result": None}
    remaining = api._state()["remaining_rows"]
    if remaining < budget:
        return {**out, "status": "refused", "error": f"grip_drag_obs may use {budget} rows; the cell has {remaining} left"}
    rng = _NoJitter() if seed is None else np.random.RandomState(seed)
    used, primitives = api._skill_used, api._skill_primitives
    api._skill_budget, api._skill_used, api._skill_primitives = budget, 0, 0
    api._call("skill_record", {"event": "call", "skill": "grip_drag_obs", "object": object, "seed": seed, "max_rows": budget})
    try:
        try:
            result = _gdo_run(api, rng, object)
            passed, measures = _gdo_check(api, result)
            status = "host_ended" if result["stop"] == "host_ended" else "passed" if passed else "failed"
            out.update(status=status, passed=bool(passed), measures=measures, result=result)
        except Exception:  # noqa: BLE001 - recorded
            out.update(status="error", error=traceback.format_exc()[-MAX_ERROR:])
        out.update(rows_used=api._skill_used, primitives=api._skill_primitives)
        api._call("skill_record", {"event": "check", **out})
        return out
    finally:
        api._skill_budget = None
        api._skill_used += used
        api._skill_primitives += primitives


# ---------------------------------------------------------------------------------------------- yaw_gate_place_obs2 (skillsurface 069d1075, library f1147e31)
# Nothing copied from one episode's truth. Where the item goes down comes from the box it read and the arm's reach; the table is found by touching it; the item is
# picked up from what locate read, front/back by the scores of repeated reads; a move that fails, and an item lost in the hand, stop the skill.
# It reads api.locate and the arm's own state, no truth; its verdict is an observable proxy. L3/skill-merge.md has the decision table and what this does not cover.
YGO_DEFAULTS = {"geometry_box_vote": False, "relay_turn": False, "look_in_box": False, "lift_held": False, "robust_box_vote": False, "fit_held": False, "carry_by_distance": False, "keep_first_box": False, "front_judge": False, "others": (), "prefer": None, "held_by": "reading", "held_min_opening": None, "spare_deg": 30.0, "turn_tcp": None, "segment_deg": 17.0, "carry_tilt_deg": 25.0, "carry_clear_m": 0.04, "grip_tighten": 0.18}
YGO_ACCEPT_MARGIN_DEG = 5.0
YGO_MIN_CONFIDENCE, YGO_CLEAR_M = 0.5, 0.15
# Frozen calibration, none of it from an episode. Arm: env_cfg/robot/dual_x5.yml default_root_pos; the home, reach and turn point are tuned on the right arm, the left is the mirror.
YGO_ARM_HOME = {"right": (0.3, -0.17), "left": (-0.3, -0.17)}
YGO_REACH_M = (0.20, 0.36)
# Tool z headings the arm has not been seen in with the tool down. Right: as yaw_gate_place. Left: rows of 36 pack episodes below 0.95 m, commanded poses (skillsurface 95fa9c56, library 79f75e00).
YGO_ARM_GAP_DEG = {"right": (-90.0, 0.0), "left": (-170.0, -30.0)}
# The public box asset (Rigid/box/00000 metadata): box_bottom corners and height, in the box's root frame.
YGO_BOX_BOTTOM = ((0.086, -0.095), (-0.084, -0.1), (-0.084, 0.095), (0.086, 0.1))
YGO_BOX_BOTTOM_Z, YGO_BOX_TOP_Z = 0.00225, 0.18425
YGO_SPOT_CLEAR_M, YGO_TURN_CLEAR_M = 0.13, 0.14
# Contact and grip, from the spike in results/pilots/spike (4 mm a row; held: the residual goes 0.4 -> 1.0 mm or the opening moves 8 mm; empty: 0.6 -> 3.8 mm; closing on nothing ends at 0.08 or below).
YGO_PROBE_STEP_M, YGO_HELD_JUMP_M, YGO_HELD_OPEN_JUMP, YGO_EMPTY_JUMP_M = 0.004, 0.0005, 0.006, 0.003
YGO_GRASP_ABOVE_TABLE_M = 0.006
YGO_HELD_MIN_OPENING, YGO_DROP_OPENING = 0.15, 0.10
YGO_HELD_OFFSET_M, YGO_MOVE_FAILED_M = 0.045, 0.02
YGO_VOTES, YGO_MAX_VOTES, YGO_SURE_MARGIN = 3, 5, 0.1
# keep_first_box (pack, 2026-11-03): the skill touches nothing near the box between its first reading and the one before the carry, so a
# later reading this far from the first is the reading's error (v4: 1.4 cm first, then 4-9.5 cm at confidence 0.9-1.0; elsewhere <= 0.8 cm)
YGO_BOX_SHIFT_M = 0.02
# carry_by_distance (pack, 2026-11-03): the edge leg of v5 (left arm, 34 cm across) used its 6 primitives at 4.5 cm each and stopped 6.6 cm short,
# neither blocked nor out of reach (CPU IK solves it); a leg's primitives then cover its length at the correction limit, plus this many
YGO_CARRY_SPARE = 2
# fit_held (pack, 2026-11-03, truth_trace of v19): the skill took the held item for a point at the tool. v4: the slot 5.5 cm along the box's long
# side put the toothbrush's end on the wall (it stopped at z 0.936 on the rim); v5: at 35 degrees of lean the shoe hung below the rim and pushed
# the box 19 cm from the edge leg on. Half the longest extent over each class's public assets (perception library points), the item's axis
# lying along the box's y side (the turn plan keeps it within 15 degrees), the floor's half length along y, the wall's margin. Only up and
# the edge go higher: over the slot at that height the CPU IK finds no solution for the shoe (d6, v5) and the hammer (v3).
YGO_HALF_LENGTH_M = {"car": 0.0875, "electric_toothbrush": 0.0875, "hammer": 0.114, "shoe": 0.0945}
YGO_BOX_HALF_Y_M, YGO_WALL_MARGIN_M = 0.095, 0.005


def _ygo_slot_grid(box, half_length):
    """The candidate slots: 3 x 3 about the floor's centre, or with half_length only the offsets along y that keep the item off the walls."""
    along = (-0.05, 0.0, 0.05)
    if half_length is not None:
        room = YGO_BOX_HALF_Y_M - half_length - YGO_WALL_MARGIN_M
        along = tuple(b for b in along if abs(b) <= max(0.0, room))
    return [box["center"] + a * box["ex"] + b * box["ey"] for a in (-0.03, 0.0, 0.03) for b in along]


class _YgoStop(Exception):
    """The skill stops here; the text is the outcome."""


def _ygo_quat_of(m):
    """wxyz of a rotation matrix."""
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2.0
        return geom.unit([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1e-12, 1.0 + m[i, i] - m[j, j] - m[k, k])) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[0], q[i + 1], q[j + 1], q[k + 1] = (m[k, j] - m[j, k]) / s, 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    return geom.unit(q)


def _ygo_down_quat(heading_deg):
    """The tool pointing straight down (its x axis) with its z axis on a heading; its y axis, across the fingers, follows."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg)), 0.0])
    return _ygo_quat_of(np.column_stack([x, np.cross(z, x), z]))


def _ygo_tool_heading(entry):
    return _ygp_heading(geom.rot(entry["quaternion_wxyz"])[:, 2])


def _ygo_arc_clear(arm, start, turn):
    """Whether the tool's z heading stays in the arm's reach on the way: outside the arc the arm has not been seen in (YGO_ARM_GAP_DEG)."""
    lo, hi = YGO_ARM_GAP_DEG[arm]
    for k in range(0, 37):
        h = _ygp_wrap(start + turn * k / 36.0)
        if lo < h < hi:
            return False
    return True


def _ygo_plan_turn(arm, yaw, eps, spare, jitter, prefer=None):
    """(tool heading now, turn): the fingers can hold the item with the tool's z along its axis or against it; the band's nearer end
    or, when the reading is inside the band already, no turn."""
    lo = max(-YGP_WORLD_LIMIT_DEG + spare, eps - YGP_BOX_LIMIT_DEG + spare)
    hi = min(YGP_WORLD_LIMIT_DEG - spare, eps + YGP_BOX_LIMIT_DEG - spare)
    if lo > hi:
        lo = hi = (max(-YGP_WORLD_LIMIT_DEG, eps - YGP_BOX_LIMIT_DEG) + min(YGP_WORLD_LIMIT_DEG, eps + YGP_BOX_LIMIT_DEG)) / 2.0
    now = _ygp_wrap(yaw)
    targets = [now] if lo <= now <= hi else [max(-YGP_WORLD_LIMIT_DEG + 10.0, min(YGP_WORLD_LIMIT_DEG - 10.0, end + jitter)) for end in (lo, hi)]
    options = []
    for against in {"along": (0.0,), "against": (180.0,)}.get(prefer, (0.0, 180.0)):
        tool = _ygp_wrap(now + against)
        for target in targets:
            for way in (_ygp_wrap(target - now), _ygp_wrap(target - now) + (360.0 if _ygp_wrap(target - now) < 0 else -360.0)):
                if _ygo_arc_clear(arm, tool, way):
                    options.append((abs(way), tool, way, target))
    if not options:
        return None
    # along first: that way round is the only one run from a real reading; against is what a swapped reading asks for
    _, tool, way, target = min(options, key=lambda o: (abs(_ygp_wrap(o[1] - now)) > 90.0, o[0]))
    return tool, way, target, abs(_ygp_wrap(tool - now)) > 90.0


YGO_RELAY_SLACK_DEG = 10.0  # the middle heading must leave a second turn this far either side


def _ygo_relay_turn(arm, yaw, eps, spare, jitter):
    """For relay_turn: (tool, turn, middle heading, against) of a first grasp that turns the item to a middle heading from which
    _ygo_plan_turn finds a second grasp's turn; the shortest two turns together, or None."""
    now, best = _ygp_wrap(yaw), None
    for middle in np.arange(-180.0, 180.0, 5.0):
        second = _ygo_plan_turn(arm, float(middle), eps, spare, jitter)
        # the first turn may land a few degrees off (pack v26 v4: planned -30, read -35, where no second turn exists)
        if second is None or any(_ygo_plan_turn(arm, float(middle) + d, eps, spare, jitter) is None
                                 for d in (-YGO_RELAY_SLACK_DEG, YGO_RELAY_SLACK_DEG)):
            continue
        for against in (0.0, 180.0):
            tool = _ygp_wrap(now + against)
            for way in (_ygp_wrap(middle - now), _ygp_wrap(middle - now) + (360.0 if _ygp_wrap(middle - now) < 0 else -360.0)):
                if abs(way) >= 6.0 and _ygo_arc_clear(arm, tool, way):
                    cost = abs(way) + abs(second[1])
                    if best is None or cost < best[0]:
                        best = (cost, (tool, float(way), float(middle), against > 0.0))
    return None if best is None else best[1]


def _ygo_box(reading):
    """Floor polygon, centre, heights and y-axis fold from a reading of the box and the public asset."""
    p, y_axis = np.asarray(reading["pos"], dtype=float), float(reading["yaw"][0]["deg"])
    a = math.radians(y_axis - 90.0)  # the root's x axis
    ex, ey = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    corners = [p[:2] + cx * ex + cy * ey for cx, cy in YGO_BOX_BOTTOM]
    fold = _ygp_wrap(y_axis)
    fold = _ygp_wrap(fold - 180.0) if abs(fold) > 90.0 else fold
    return {"corners": corners, "center": np.mean(corners, axis=0), "ex": ex, "ey": ey, "eps": fold,
            "bottom_z": float(p[2]) + YGO_BOX_BOTTOM_Z, "top_z": float(p[2]) + YGO_BOX_TOP_Z}


def _ygo_inside(point, corners, margin):
    """Inside the convex polygon, at least margin from every edge."""
    centre = np.mean(corners, axis=0)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        edge = np.asarray(b) - np.asarray(a)
        normal = np.array([-edge[1], edge[0]]) / max(1e-9, float(np.linalg.norm(edge)))
        normal = normal if normal @ (centre - np.asarray(a)) > 0 else -normal
        if normal @ (np.asarray(point) - np.asarray(a)) < margin:
            return False
    return True


def _ygo_accepted(yaw, eps):
    d = abs(_ygp_wrap(yaw - eps))
    return abs(_ygp_wrap(yaw)) < YGP_WORLD_LIMIT_DEG - YGO_ACCEPT_MARGIN_DEG and (d < YGP_BOX_LIMIT_DEG - YGO_ACCEPT_MARGIN_DEG or d > 180.0 - YGP_BOX_LIMIT_DEG + YGO_ACCEPT_MARGIN_DEG)


def _ygo_options(api):
    return {**YGO_DEFAULTS, **getattr(api, "_ygo_given", {})}


def _ygo_clearance(point, corners):
    """Distance from a point to the polygon, 0 inside it."""
    if _ygo_inside(point, corners, 0.0):
        return 0.0
    best = 1e9
    for a, b in zip(corners, corners[1:] + corners[:1]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        s = float(np.clip((np.asarray(point) - a) @ (b - a) / max(1e-9, float((b - a) @ (b - a))), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(np.asarray(point) - a - s * (b - a))))
    return best


def _ygo_set_down_spot(arm, box, seen):
    """The free table point nearest the arm's home: in reach, clear of the box and of everything read."""
    base, home = np.asarray(YGP_ARM_BASE[arm], dtype=float), np.asarray(YGO_ARM_HOME[arm], dtype=float)
    best = None
    for dx in np.arange(-0.2, 0.2001, 0.01):
        for dy in np.arange(-0.2, 0.2001, 0.01):
            p = home + np.array([dx, dy])
            if not YGO_REACH_M[0] <= float(np.linalg.norm(p - base)) <= YGO_REACH_M[1]:
                continue
            if _ygo_clearance(p, box["corners"]) < YGO_SPOT_CLEAR_M or any(float(np.linalg.norm(p - o)) < YGO_SPOT_CLEAR_M for o in seen):
                continue
            d = float(np.linalg.norm(p - home))
            if best is None or d < best[0]:
                best = (d, p)
    return None if best is None else best[1]


def _ygo_vote(readings):
    """Readings of one thing into one: position averaged, the yaw's two directions weighed by every reading's scores."""
    anchor = float(readings[0]["yaw"][0]["deg"])
    weight = [0.0, 0.0]
    vectors = [np.zeros(2), np.zeros(2)]
    for r in readings:
        for hypothesis in r["yaw"]:
            side = 0 if abs(_ygp_wrap(float(hypothesis["deg"]) - anchor)) < 90.0 else 1
            weight[side] += float(hypothesis["score"])
            vectors[side] += np.array([math.cos(math.radians(hypothesis["deg"])), math.sin(math.radians(hypothesis["deg"]))])
    side = 0 if weight[0] >= weight[1] else 1
    deg = math.degrees(math.atan2(vectors[side][1], vectors[side][0]))
    margin = abs(weight[0] - weight[1]) / len(readings)
    return {"pos": [float(v) for v in np.mean([r["pos"] for r in readings], axis=0)], "confidence": float(min(r["confidence"] for r in readings)), "margin": margin,
            "yaw": [{"deg": deg, "score": weight[side] / len(readings)}, {"deg": _ygp_wrap(deg + 180.0), "score": weight[1 - side] / len(readings)}], "n": len(readings)}


# robust_box_vote (pack, 2026-11-03, d4 in v18): four of five box readings within 1.7 cm at confidence 0.62-1.0, one 28 cm off at 0.277; the
# mean took the stray in and the minimum confidence (0.277) refused the box. Readings this far from the median position are dropped.
YGO_VOTE_STRAY_M = 0.03
YGO_RELAY_ROWS = 140  # relay_turn: rows added to the budget when a relay is planned
YGO_IN_BOX_MIN_CONFIDENCE = 0.5  # look_in_box: a read of an item inside the box below this does not take the slot away


def _ygo_vote_robust(readings):
    """As _ygo_vote over the readings near the median position, the confidence their median; None when fewer than half stay."""
    middle = np.median([r["pos"][:2] for r in readings], axis=0)
    kept = [r for r in readings if float(np.linalg.norm(np.asarray(r["pos"][:2], dtype=float) - middle)) <= YGO_VOTE_STRAY_M]
    if 2 * len(kept) < len(readings):
        return None
    vote = _ygo_vote(kept)
    vote.update(confidence=float(np.median([r["confidence"] for r in kept])), dropped=len(readings) - len(kept))
    return vote


# geometry_box_vote (pack, 2026-11-03): v2 (box turned ~47 degrees) gave one footprint fit right to 6 mm and 5 degrees beside four template
# fits 13 cm and 43 degrees off; d4 in v26 gave two template fits right at 0.64-0.70 beside three 17 cm off at 0.1. Over the 215 recorded box
# read sets of v22-v26 this rule rights 5 and makes none wrong (L3/pack-obs/box_vote_check.py).
YGO_GEOMETRY_NOTES = ("near wall", "box footprint fitted")


def _ygo_spread(readings):
    return max((float(np.linalg.norm(np.asarray(a["pos"][:2], dtype=float) - np.asarray(b["pos"][:2], dtype=float)))
                for a in readings for b in readings), default=0.0)


def _ygo_vote_geometry(readings):
    geometric = [r for r in readings if str(r.get("note") or "").startswith(YGO_GEOMETRY_NOTES)]
    if geometric and _ygo_spread(geometric) <= YGO_VOTE_STRAY_M and (
            len(geometric) >= 2 or str(geometric[0].get("note")).startswith("box footprint fitted")):
        return _ygo_vote_robust(geometric)
    top = max(float(r["confidence"]) for r in readings)
    sure = [r for r in readings if float(r["confidence"]) >= 0.5 * top]
    if len(sure) >= 2 and _ygo_spread(sure) <= YGO_VOTE_STRAY_M:
        return _ygo_vote_robust(sure)
    return _ygo_vote_robust(readings)


def _ygo_held_min(api):
    given = _ygo_options(api)["held_min_opening"]
    return YGO_HELD_MIN_OPENING if given is None else given


def _ygo_precondition(api, object, arm):
    eef = api._state()["eef"][arm]
    if eef["gripper_command"] > 0.75 or eef["gripper_opening"] < _ygo_held_min(api):
        return False, "this arm's fingers are not on anything"
    return True, "command closed, the fingers held apart"


def _ygo_run(api, rng, object, arm):
    out = {"outcome": None, "reads": [], "trace": []}
    api._ygo_out = out
    try:
        _ygo_body(api, rng, object, arm, out)
    except _YgoStop as stop:
        out["outcome"] = str(stop)
    return out


def _ygo_body(api, rng, object, arm, out):
    options = _ygo_options(api)
    jitter_xy, jitter_z, jitter_h = rng.uniform(-0.01, 0.01, 2), rng.uniform(-0.01, 0.01, 2), float(rng.uniform(-5.0, 5.0))
    jitter_spot = rng.uniform(-0.01, 0.01, 2)
    last_seen = {}

    def state():
        return api._state()["eef"][arm]

    def move(tag, tcp, quat, tolerance=0.008, primitives=8):
        """Every move answers: blocked, or far from where it was sent, stops the skill."""
        reply = api.move_to(arm, {"position": [float(v) for v in tcp], "quaternion_wxyz": [float(v) for v in quat]}, "keep", tolerance_m=tolerance, max_primitives=primitives)
        result = {"reached": reply["reached"], "blocked": reply["blocked"], "m": round(reply["ik_error"]["position_m"], 4)}
        note(tag, result)
        if reply["refused"] or reply["blocked"] or reply["ik_error"]["position_m"] > YGO_MOVE_FAILED_M:
            raise _YgoStop("move_failed:" + tag)

    def note(tag, extra=None):
        now = state()
        out["trace"].append({"tag": tag, "row": api._skill_used, "tcp": [round(float(v), 3) for v in _ygp_tcp(now)], "tool_h": round(_ygo_tool_heading(now), 1),
                             "opening": round(float(now["gripper_opening"]), 3), "extra": extra})

    def read(label, tag, settle=True, votes=1, near=None):
        """Everything still, then one locate, or several weighed together; more of them while the two directions stay close. ``near`` is what the
        skill remembers (the perception line: without it a mask can land on another object): where it let go or the tool centre, else its last reading of this label."""
        if settle:
            api._hold(3)
        near = last_seen.get(label) if near is None else near
        readings = []
        while len(readings) < (YGO_MAX_VOTES if votes > 1 else 1):
            seen = api.locate(label, near=near)
            if seen is None:
                break
            readings.append(seen)
            if len(readings) >= votes and (votes == 1 or _ygo_vote(readings)["margin"] >= YGO_SURE_MARGIN):
                break
        reading = _ygo_vote(readings) if readings else None
        if readings and label == "box" and options["robust_box_vote"]:
            reading = _ygo_vote_robust(readings)
        if readings and label == "box" and options["geometry_box_vote"]:
            reading = _ygo_vote_geometry(readings)
        if reading is not None:
            last_seen[label] = reading["pos"]
        distance = None if reading is None else round(math.dist(reading["pos"], _ygp_tcp(state())), 3)
        out["reads"].append({"tag": tag, "label": label, "row": api._skill_used, "tcp_distance_m": distance, "pos": None if reading is None else [round(float(v), 4) for v in reading["pos"]],
                             "yaw": None if reading is None else round(float(reading["yaw"][0]["deg"]), 1), "confidence": None if reading is None else reading["confidence"],
                             "margin": None if reading is None else round(reading["margin"], 3), "n": None if reading is None else reading["n"]})
        return reading

    def read_scene(tag, settle):
        box_reading = read("box", tag, settle, YGO_VOTES)
        if box_reading is None or box_reading["confidence"] < YGO_MIN_CONFIDENCE:
            raise _YgoStop("box_not_located")
        box = _ygo_box(box_reading)
        seen = [read(label, "other", settle=False) for label in options["others"]]
        if options["look_in_box"]:
            # v5 (v22, v23): the hammer lay in the box and was read twice outside it (once where the toothbrush is); the shoe went down on it.
            # A second read of each starting at the box's floor; one read outside the box is kept as it was, never overrides this.
            floor = [float(box["center"][0]), float(box["center"][1]), box["bottom_z"]]
            for label in options["others"]:
                kept = last_seen.get(label)
                inner = read(label, "in_box", settle=False, near=floor)
                if kept is not None:
                    last_seen[label] = kept
                if inner is not None and inner["confidence"] >= YGO_IN_BOX_MIN_CONFIDENCE and _ygo_inside(np.asarray(inner["pos"][:2], dtype=float), box["corners"], 0.0):
                    seen.append(inner)
        return box, float(box_reading["pos"][2]), [np.asarray(s["pos"][:2], dtype=float) for s in seen if s is not None]

    def probe_down(xy, quat, z_from, z_floor, jump, open_jump=None):
        """Down a row at a time until the arm shows it has touched: the height the tool stopped at, or None at the floor."""
        z, k, residuals, openings = z_from, 0, [], []
        while z > z_floor:
            z -= YGO_PROBE_STEP_M
            api._eef(arm, geom.link_for_tcp([float(xy[0]), float(xy[1]), z], quat), quat, "keep", 1)
            now = state()
            residual, opening = float(_ygp_tcp(now)[2]) - z, float(now["gripper_opening"])
            k += 1
            if k <= 3:
                residuals.append(residual)
                openings.append(opening)
                continue
            r0, o0 = float(np.median(residuals)), float(np.median(openings))
            if residual - r0 >= jump or (open_jump is not None and abs(opening - o0) >= open_jump):
                return float(_ygp_tcp(now)[2]), {"rows": k, "residual_mm": round(1000 * residual, 2), "base_mm": round(1000 * r0, 2), "opening": round(opening, 3), "base_opening": round(o0, 3)}
        return None, {"rows": k}

    # 0 in this hand? It cannot be read well there; near the fingers and the fingers apart is what the reading can say
    held = read(object, "held", near=_ygp_tcp(state()))
    # held_by "grip": the reading of a held item is no evidence either way (pack v12-r7: read 13-15 cm from the tool, or not at all)
    if options["held_by"] != "grip" and (held is None or math.dist(held["pos"], _ygp_tcp(state())) > YGP_HELD_RADIUS_M):
        raise _YgoStop("not_in_hand")
    # 1 the box and everything else; where the item can go down follows from them
    box, box_z, others = read_scene("box", settle=False)
    first_box, first_box_z = box, box_z
    spot = _ygo_set_down_spot(arm, box, others)
    if spot is None:
        raise _YgoStop("no_free_spot")
    spot = spot + jitter_spot
    out["spot"] = [round(float(v), 3) for v in spot]
    for relay_round in range(2):
        # 2 tighter than the spread, tool upright, down until the table answers; an item in the hand cannot be read
        api._set_opening(arm, max(0.0, float(state()["gripper_opening"]) - float(options["grip_tighten"])), 2)
        upright = _ygo_down_quat(_ygo_tool_heading(state()))
        note("start")
        move("over_spot", [spot[0], spot[1], box_z + 0.12], upright, 0.006, 10)
        api._hold(3)
        touched, how = probe_down(spot, upright, box_z + 0.12, box_z + 0.005, YGO_HELD_JUMP_M, YGO_HELD_OPEN_JUMP)
        note("down_spot", {"touched": touched, **how})
        api._hold(3)
        api._hold(2, gripper="open", arm=arm)
        api._hold(5)
        note("set_down")
        let_go = _ygp_tcp(state())
        move("clear", _ygp_tcp(state()) + np.array([0.0, 0.0, YGO_CLEAR_M + 0.02]), upright, 0.008, 6)
        # 3 read it, front/back by the scores of several reads
        reading = read(object, "free", votes=YGO_VOTES, near=let_go)
        if reading is None or reading["confidence"] < YGO_MIN_CONFIDENCE:
            raise _YgoStop("item_not_located")
        if float(reading["pos"][2]) > box_z + 0.10:
            raise _YgoStop("not_released")
        yaw = float(reading["yaw"][0]["deg"])
        if options["front_judge"]:
            # pack 2026-11-02 (pose points d1, d2: margin 0.015 and 0.005 after five reads, the car went in back to front): one more reading,
            # same place, with Codex's word on which way round; its heading takes the nearer of the reading's two ways
            judged = api.locate(object, near=let_go, judge=True)
            verdict = (judged or {}).get("judge") or {}
            out["judge"] = {k: verdict.get(k) for k in ("rule_heading", "arrow", "confidence", "account", "wall_s", "error")}
            if verdict.get("rule_heading") is not None:
                flip = abs(_ygp_wrap(float(verdict["rule_heading"]) - yaw)) > 90.0
                yaw = _ygp_wrap(yaw + 180.0) if flip else yaw
                out["judge"]["flipped"] = flip
        plan = _ygo_plan_turn(arm, yaw, box["eps"], float(options["spare_deg"]), jitter_h, options["prefer"])
        relaying = False
        if plan is None and options["relay_turn"] and relay_round == 0:
            # relay_turn (pack v24 v4: the toothbrush at -118 wants 41; the left arm cannot hold the tool between -170 and -30, one grasp
            # cannot turn it there): turn it to a heading from which one more grasp can, set it down there, and go round once more
            plan = _ygo_relay_turn(arm, yaw, box["eps"], float(options["spare_deg"]), jitter_h)
            relaying = plan is not None
            if relaying:
                out["relay"] = {"from": round(yaw, 1), "via": round(plan[2], 1)}
                api._skill_budget += YGO_RELAY_ROWS  # a second set-down, grasp and turn (the fake world ran out at 259 of 260 without it)
        if plan is None:
            raise _YgoStop("no_reachable_turn")
        tool, turn, target, against = plan
        out.update(yaw_read=round(yaw, 1), margin=round(reading["margin"], 3), ambiguous=reading["margin"] < YGO_SURE_MARGIN, eps=round(box["eps"], 1), tool_at_grasp=round(tool, 1), turn_deg=round(turn, 1), target=round(target, 1), against=against)
        # 4 from above, fingers across the width, down until the fingers touch the table, a little back up; the opening says whether it closed on anything
        item = np.asarray(reading["pos"], dtype=float)
        grasp_q = _ygo_down_quat(tool)
        move("over_item", [item[0], item[1], float(_ygp_tcp(state())[2])], grasp_q)
        move("near_item", [item[0], item[1], float(item[2]) + 0.03], grasp_q, 0.005, 6)
        api._hold(2)
        touched, how = probe_down(item[:2], grasp_q, float(_ygp_tcp(state())[2]), box_z - 0.005, YGO_EMPTY_JUMP_M)
        note("down_item", {"touched": touched, **how})
        bottom = float(_ygp_tcp(state())[2]) if touched is None else touched + YGO_GRASP_ABOVE_TABLE_M
        api._eef(arm, geom.link_for_tcp([float(item[0]), float(item[1]), bottom], grasp_q), grasp_q, "keep", 1)
        api._hold(5, gripper="closed", arm=arm)
        api._hold(2)
        grip = float(state()["gripper_opening"])
        note("closed")
        if grip < _ygo_held_min(api):
            raise _YgoStop("closed_on_nothing")
        # 5 lifted with the fingers? z must rise with the tool, and the opening must stay
        start_tcp = _ygp_tcp(state())
        if options["held_by"] == "grip":
            move("lift4", start_tcp + np.array([0.0, 0.0, 0.04]), grasp_q, 0.004, 2)
            held = float(state()["gripper_opening"])
            out["rise_m"], out["grip_after_lift"] = None, round(held, 3)
            if held < _ygo_held_min(api) or held < grip - YGO_DROP_OPENING:
                raise _YgoStop("grasp_not_confirmed")
            offset = None
        else:
            move("lift2", start_tcp + np.array([0.0, 0.0, 0.02]), grasp_q, 0.004, 2)
            after = read(object, "lift2", votes=YGO_VOTES, near=_ygp_tcp(state()))
            rise = None if after is None else float(after["pos"][2]) - float(reading["pos"][2])
            if rise is None or rise < 0.01:
                move("lift4", start_tcp + np.array([0.0, 0.0, 0.04]), grasp_q, 0.004, 2)
                after = read(object, "lift4", votes=YGO_VOTES, near=_ygp_tcp(state()))
                rise = None if after is None else float(after["pos"][2]) - float(reading["pos"][2])
                if rise is None or rise < 0.02:
                    out["rise_m"] = None if rise is None else round(rise, 4)
                    raise _YgoStop("grasp_not_confirmed")
            out["rise_m"] = round(rise, 4)
            offset = np.asarray(after["pos"], dtype=float) - _ygp_tcp(state())
        # 6 the turn, on the tool's own heading: the tool stays down, its centre going to a low outer point clear of the box; the opening is read every segment
        now = state()
        tcp0, h0 = _ygp_tcp(now), _ygo_tool_heading(now)
        turn_end = np.array(options["turn_tcp"] if options["turn_tcp"] is not None else YGP_TURN_TCP[arm], dtype=float)
        base = np.asarray(YGP_ARM_BASE[arm], dtype=float)
        for _ in range(30):
            if _ygo_clearance(turn_end[:2], box["corners"]) >= YGO_TURN_CLEAR_M:
                break
            turn_end[:2] += 0.01 * (base - turn_end[:2]) / max(1e-9, float(np.linalg.norm(base - turn_end[:2])))
        sign = 1.0 if turn > 0 else -1.0
        commanded, k = 0.0, 0
        goal = h0 + turn
        while True:
            h = _ygo_tool_heading(state())
            left = (sign * (goal - h)) % 360.0
            if left > 300.0 or left < 6.0 or k >= 20 or abs(turn) < 6.0:
                break
            commanded += sign * min(float(options["segment_deg"]), left)
            k += 1
            s = min(1.0, abs(commanded) / max(1.0, abs(turn)))
            goal_q = _ygo_down_quat(h0 + commanded)
            goal_link = geom.link_for_tcp(tcp0 + (turn_end - tcp0) * s, goal_q)
            now = state()
            p, q = np.asarray(now["position"]), np.asarray(now["quaternion_wxyz"])
            dp, rv = np.asarray(goal_link) - p, _ygp_rotvec(q, goal_q)
            frac = min(1.0, 0.048 / max(float(np.linalg.norm(dp)), 1e-9), 0.33 / max(float(np.linalg.norm(rv)), 1e-9))
            api._eef(arm, p + dp * frac, geom.unit(geom.quat_mul(geom.quat_from_rotvec(rv * frac), q)), "keep", 5)
            if float(state()["gripper_opening"]) < grip - YGO_DROP_OPENING:
                note("lost_in_turn", k)
                raise _YgoStop("lost_in_turn")
        note("turned", k)
        if abs(_ygp_wrap(_ygo_tool_heading(state()) - goal)) > 15.0:
            raise _YgoStop("unreachable_turn")
        if not relaying:
            break
    # 7 still in the hand, and where the box is now: the item must keep its place at the tool, and the plan takes the box as it reads here
    carried = read(object, "transit", votes=YGO_VOTES, near=_ygp_tcp(state()))
    lost = float(state()["gripper_opening"]) < grip - YGO_DROP_OPENING
    if offset is not None:  # held_by "reading": the item must also be read at its place at the tool
        lost = lost or carried is None or float(np.linalg.norm(np.asarray(carried["pos"], dtype=float) - _ygp_tcp(state()) - offset)) > YGO_HELD_OFFSET_M
    if lost:
        raise _YgoStop("lost_before_carry")
    box, box_z, others = read_scene("box_transit", settle=False)
    if options["keep_first_box"]:
        shift = float(np.linalg.norm(np.asarray(box["center"]) - np.asarray(first_box["center"])))
        out["box_shift_m"] = round(shift, 4)
        if shift > YGO_BOX_SHIFT_M:
            box, box_z = first_box, first_box_z
    others = [o for o in others if _ygo_inside(o, box["corners"], 0.0)]
    # 8 the slot, the lean, up, in from the robot side, down
    arm_base = np.asarray(YGP_ARM_BASE[arm])
    half = YGO_HALF_LENGTH_M.get(object, max(YGO_HALF_LENGTH_M.values())) if options["fit_held"] or options["lift_held"] else None
    grid = _ygo_slot_grid(box, half if options["fit_held"] else None)
    near = [g for g in grid if np.linalg.norm(g - arm_base) <= np.linalg.norm(box["center"] - arm_base)]
    slot = max(near, key=lambda g: min([float(np.linalg.norm(g - o)) for o in others] or [0.0]))
    out["slot"] = [round(float(v), 4) for v in slot]
    robot_edge_y = float(np.min([c[1] for c in box["corners"]])) - 0.05
    carry_z = box["top_z"] + float(options["carry_clear_m"]) + jitter_z[0]
    high_z = carry_z
    if half is not None and options["carry_tilt_deg"]:
        # the lean drops the item's far end below the tool by up to this much: up and to the edge that much higher, then on a slant down to
        # the height over the slot, where the item lies inside the walls (the part over the rim keeps the clearance on the way)
        high_z = carry_z + half * math.sin(math.radians(float(options["carry_tilt_deg"])))
        out["carry_z"] = [round(float(high_z), 4), round(float(carry_z), 4)]
    quat = np.asarray(state()["quaternion_wxyz"])
    if options["carry_tilt_deg"]:
        radial = (slot - arm_base) / max(1e-9, float(np.linalg.norm(slot - arm_base)))
        t = math.radians(float(options["carry_tilt_deg"]))
        lean = np.array([radial[0] * math.sin(t), radial[1] * math.sin(t), -math.cos(t)])
        x_now, z_now = geom.rot(quat)[:, 0], geom.rot(quat)[:, 2]
        axis = np.cross(x_now, lean)
        rv = axis / max(1e-9, float(np.linalg.norm(axis))) * math.acos(float(np.clip(x_now @ lean, -1.0, 1.0)))
        keep = geom.quat_from_rotvec(np.array([0.0, 0.0, math.radians(_ygp_wrap(_ygp_heading(z_now) - _ygp_heading(geom.rot(geom.quat_from_rotvec(rv)) @ z_now)))]))
        quat = geom.unit(geom.quat_mul(keep, geom.quat_mul(geom.quat_from_rotvec(rv), quat)))
    tcp_now = _ygp_tcp(state())
    tcp_xy = slot + jitter_xy
    step_m = api.limits["correction_max_translation_m"] - 0.002

    def carry(tag, tcp, tolerance, primitives):
        if options["carry_by_distance"]:
            primitives = max(primitives, math.ceil(float(np.linalg.norm(np.asarray(tcp, dtype=float) - _ygp_tcp(state()))) / step_m) + YGO_CARRY_SPARE)
        move(tag, tcp, quat, tolerance, primitives)

    carry("up", [tcp_now[0], tcp_now[1], high_z], 0.008, 6)
    carry("edge", [tcp_xy[0], robot_edge_y, high_z], 0.008, 6)
    carry("over", [tcp_xy[0], tcp_xy[1], carry_z], 0.008, 4)
    carry("down", [tcp_xy[0], tcp_xy[1], box["bottom_z"] + YGP_DROP_ABOVE_BOTTOM_M + jitter_z[1]], 0.006, 4)
    if float(state()["gripper_opening"]) < grip - YGO_DROP_OPENING:
        raise _YgoStop("lost_in_carry")
    # 9 release, 2 cm up, out along the tool's axis
    api._hold(3)
    api._hold(2, gripper="open", arm=arm)
    api._hold(5)
    note("opened")
    let_go = _ygp_tcp(state())
    tcp_now = let_go
    move("up2", tcp_now + np.array([0.0, 0.0, 0.02]), quat, 0.004, 2)
    tcp_now = _ygp_tcp(state())
    leave = tcp_now - geom.rot(quat)[:, 0] * max(0.08, carry_z - float(tcp_now[2]))
    for _ in range(3):
        reply = api.move_to(arm, {"position": [float(v) for v in leave], "quaternion_wxyz": [float(v) for v in quat]}, "keep", tolerance_m=0.008, max_primitives=1)
        if reply["refused"]:
            raise _YgoStop("move_failed:left")
    note("left")
    api._hold(5)
    api._hold(5)
    # 10 the observable proxy: arm away, still, read: it stayed behind when the hand left, inside the box, on an accepted heading
    last = read(object, "placed", votes=YGO_VOTES, near=let_go)
    distance = out["reads"][-1]["tcp_distance_m"]
    if distance is not None and distance < YGO_CLEAR_M:
        move("away", _ygp_tcp(state()) + np.array([0.0, 0.0, YGO_CLEAR_M - distance + 0.02]), quat, 0.008, 3)
        last = read(object, "placed_again", votes=YGO_VOTES, near=let_go)
        distance = out["reads"][-1]["tcp_distance_m"]
    box_reading = read("box", "box_after", settle=False, votes=YGO_VOTES)
    box_ok = box_reading is not None and box_reading["confidence"] >= YGO_MIN_CONFIDENCE
    box_after = _ygo_box(box_reading) if box_ok else box
    proxy = {"located": last is not None and last["confidence"] >= YGO_MIN_CONFIDENCE, "box_reread": box_ok}
    if proxy["located"]:
        proxy["released"] = distance >= YGO_CLEAR_M and float(last["pos"][2]) < box_after["top_z"]
        proxy["in_box"] = _ygo_inside(last["pos"][:2], box_after["corners"], 0.01)
        proxy["yaw"] = round(float(last["yaw"][0]["deg"]), 1)
        proxy["margin"] = round(last["margin"], 3)
        proxy["heading_ok"] = _ygo_accepted(float(last["yaw"][0]["deg"]), box_after["eps"])
    proxy["accepted"] = bool(proxy["located"] and proxy["released"] and proxy["in_box"] and proxy["heading_ok"])
    out["proxy"] = proxy
    out["outcome"] = "done" if proxy["accepted"] else "proxy_rejected"


def _ygo_call(api, object, arm, seed, budget):
    """What ``SkillMethods.yaw_gate_place_obs2`` runs. Not ``_run_skill``: that reads ``_poses`` itself, around the skill. ``passed`` is the skill's own word,
    the observable proxy; whether the item really qualifies is for whoever holds the truth to say (L3/skill-merge-trial/deploy.py)."""
    if not isinstance(object, str) or arm not in ("left", "right"):
        raise ValueError("yaw_gate_place_obs2 takes an object label and left or right")
    out = {"skill": "yaw_gate_place_obs2", "object": object, "arm": arm, "status": None, "passed": False, "measures": {}, "rows_used": 0, "primitives": 0, "error": None, "result": None, "precondition": None}
    remaining = api._state()["remaining_rows"]
    if remaining < budget:
        return {**out, "status": "refused", "error": f"yaw_gate_place_obs2 may use {budget} rows; the cell has {remaining} left"}
    rng = _NoJitter() if seed is None else np.random.RandomState(seed)
    used, primitives = api._skill_used, api._skill_primitives
    api._skill_budget, api._skill_used, api._skill_primitives = budget, 0, 0
    try:
        ok, reason = _ygo_precondition(api, object, arm)
        out["precondition"] = reason
        api._call("skill_record", {"event": "call", "skill": "yaw_gate_place_obs2", "object": object, "arm": arm, "seed": seed, "max_rows": budget, "precondition": {"ok": bool(ok), "reason": reason}})
        status, error = "precondition_failed", None
        if ok:
            try:
                _ygo_run(api, rng, object, arm)
                status = "passed" if api._ygo_out["outcome"] == "done" else "failed"
            except BudgetExhausted as exc:
                status, error = "budget_exhausted", str(exc)
            except SkillRefused as exc:
                status, error = "refused", str(exc)[:MAX_ERROR]
            except Exception:  # noqa: BLE001 - recorded
                status, error = "error", traceback.format_exc()[-MAX_ERROR:]
        result = getattr(api, "_ygo_out", None) if ok else None
        out.update(status=status, passed=status == "passed", error=error, result=result, measures=(result or {}).get("proxy") or {}, rows_used=api._skill_used, primitives=api._skill_primitives)
        api._call("skill_record", {"event": "check", **out})
        return out
    finally:
        api._skill_budget = None
        api._skill_used += used
        api._skill_primitives += primitives


SKILLS = {"regrasp": (_regrasp_run, _regrasp_check, _regrasp_precondition),
          "box_approach": (_box_run, _box_check, _box_precondition),
          "grip_drag": (_gd_run, _gd_check, _gd_precondition),
          "yaw_gate_place": (_ygp_run, _ygp_check, _ygp_precondition)}
