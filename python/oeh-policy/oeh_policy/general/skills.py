"""The general profile's primitives on a program's api (``review.rescue_skills`` under ``review.profile: general``).

Four primitives, the same for every task, with every argument given by the model at run time:

``api.move_to(arm, pose, gripper='keep', path=None)``   one arm's reported end-effector pose to an absolute target
``api.move_both(poses, gripper=None)``                  both arms in the same rows
``api.set_opening(arm, command, rows=1)``               one gripper command, any value of the command range
``api.locate(text, cameras=None)``                      where the cameras see what ``text`` names (general.locate)

beside the sandbox's own ``api.state()``, ``api.eef_target(arm, pose, gripper)`` and ``api.hold(n)``. The poses are
the ones the environment reports and commands (the arm's end-effector link); no tool-centre offset, grasp template,
reach table, object label or scene constant exists in this module. (Every row is still admitted against the policy
configuration's workspace box, a gross-error gate made from the robot's and the platform's public configuration.) A primitive is a chain of the review mode's ordinary bounded
steps: each is one decision through the same validation, guard and Kernel admission as a step the model sends
itself, so the worker gains computation and no motion authority (as oeh_policy.review_rescue_cell describes).

The numbers below are control design (how the chain steps and when it gives up); none describes the world. Each is
registered in docs/general-trunk/provenance-ledger.md.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

PROVIDER = "general"
KEYS = {"enabled", "primitives", "truth_in_cell", "model_cells", "locate"}
PRIMITIVES = ("move_to", "move_both", "set_opening", "locate")
MAX_CELL_ROWS = 400            # rows one program may use: the sandbox's own ceiling (control design)
RPC_METHODS = ("skill_eef", "skill_eef2", "skill_hold", "skill_opening", "skill_locate")
# -- the chain (control design) ------------------------------------------------------------------------------------
STEP_FRACTION = 0.9            # of the per-decision correction limits one chained step asks for (clear of the limit)
ARRIVE_FRACTION = 0.5          # of one row's largest step: within this of the target, the arm has arrived
STILL_FRACTION = 0.1           # of one row's largest step: a step that moved less than this did not move
BLOCKED_AFTER = 2              # steps in a row that did not move: blocked
NO_GAIN_AFTER = 2              # steps in a row that came no nearer the target: the chain ends
MAX_PRIMITIVES = 24            # steps of one leg; a longer way is another call
MAX_WAYPOINTS = 8              # points of a path
MAX_ERROR = 400                # characters of a refusal a program is shown

TOOL_TEXT = (
    " This program's api: api.state() -> {native_step, eef: {left|right: {position, quaternion_wxyz, gripper_command, "
    "gripper_state}}, start_eef, cell_start_eef, remaining_rows, scope}. position (metres) and quaternion_wxyz are the "
    "arm's end-effector pose as the environment reports it, in the frame of the packet's poses; gripper_command is the "
    "last command sent (1 fully open, 0 fully closed); gripper_state is the gripper value the environment reports; "
    "start_eef is each arm's pose at the episode's first observation. api.move_to(arm, {'position': [x, y, z], "
    "'quaternion_wxyz': [w, x, y, z]}, gripper='keep'|'open'|'closed', path=None) moves that arm's end-effector pose to "
    "an absolute target of any distance in bounded steps and returns {reached, error: {position_m, rotation_rad}, "
    "blocked, refused, rows, primitives, pose}; path is an optional list of [x, y, z] points to pass through first. "
    "api.move_both({'left': pose, 'right': pose}, gripper={'left': 'keep', ...}) moves both arms in the same rows and "
    "returns the same per arm. api.set_opening(arm, command, rows=1) sends one gripper command between 0 and 1. "
    "api.locate(text, cameras=None) asks the cameras where they see what text names and returns {views: {camera: "
    "{found, score, center_px, box_px, ray}}, position, residual_m, camera_parameters, note}. camera_parameters says "
    "whether camera parameters were available for this reading: when it is 'absent', position is null in every "
    "reading of this episode and each camera's center_px and box_px (pixels in that camera's image) are all there is; "
    "otherwise position is a point in the poses' frame when two cameras both see the thing, else null. A reading is "
    "an estimate from images, never a verified state. api.eef_target(arm, pose, gripper) is one row within the cell's envelope "
    "and api.hold(n) holds for n rows. A program sees no images. reached says the commanded pose was met, not that "
    "the task advanced: check with api.state(), api.locate and the next packet's views.")


def validate(value) -> dict:
    """``review.rescue_skills`` under the profile: exactly the four primitives, model cells, no truth, the general locate."""
    from . import locate
    if not isinstance(value, Mapping) or set(value) != KEYS:
        raise ValueError(f"review.rescue_skills under the general profile takes exactly {sorted(KEYS)}")
    if value["enabled"] is not True or value["model_cells"] is not True or value["truth_in_cell"] is not False:
        raise ValueError("review.rescue_skills under the general profile: enabled and model_cells true, truth_in_cell false")
    if list(value["primitives"]) != list(PRIMITIVES):
        raise ValueError(f"review.rescue_skills.primitives under the general profile is exactly {list(PRIMITIVES)}")
    return {"enabled": True, "primitives": list(PRIMITIVES), "truth_in_cell": False, "model_cells": True,
            "locate": locate.validate_spec(value["locate"])}


def config(cfg: Mapping) -> dict | None:
    value = cfg.get("review", {}).get("rescue_skills")
    return value if value and value.get("enabled") is True else None


def for_model(cfg: Mapping) -> bool:
    return config(cfg) is not None


def cell_row_limit(cfg: Mapping, default: int) -> tuple[int, int]:
    return 1, MAX_CELL_ROWS


def source_methods(cfg: Mapping, model: bool) -> list[str]:
    return list(PRIMITIVES)


def tool_text(cfg: Mapping) -> str:
    return TOOL_TEXT


def worker_config(cfg: Mapping, model: bool, limits: Mapping) -> dict:
    """What the program's worker gets: the names its source may use, what it may ask the host, and the step limits."""
    return {"profile": PROVIDER, "source_methods": source_methods(cfg, model), "rpc_methods": list(RPC_METHODS),
            "limits": {key: limits[key] for key in ("correction_max_translation_m", "correction_max_rotation_rad",
                                                    "row_max_translation_m", "row_max_rotation_rad",
                                                    "correction_max_steps")}}


# ---------------------------------------------------------------------------------------------- the worker's api

def _api_base():
    from ..code_execution.planner_cells import _RescueApi
    return _RescueApi


def make_api(pipe, skills):
    """The ``api`` of ``rescue(api)`` in the worker (code_execution.planner_cells._worker)."""
    from ..review import _unit, angle_between, quat_from_rotvec, quat_mul, rotvec_between
    import numpy as np

    class GeneralApi(_api_base()):
        """Names a program may use are the public ones; the private ones are the chain's and cannot be named in a
        program's source (planner_cells.validate_source)."""

        def __init__(self, pipe, skills):
            super().__init__(pipe)
            self._limits = dict(skills["limits"])
            self._rows = self._primitives = 0

        # -- one bounded step ----------------------------------------------------------------------------------
        def _motion(self, method, params):
            try:
                reply = self._call(method, params)
            except RuntimeError as exc:
                raise _Refused(str(exc)) from exc
            self._rows += reply["executed_rows"]
            self._primitives += 1
            return reply

        def _eef(self, arm):
            now = self.state()["eef"][arm]
            return np.asarray(now["position"], dtype=float), np.asarray(now["quaternion_wxyz"], dtype=float)

        def _plan(self, track, p, q, goal_p, goal_q):
            """One arm's next step toward its goal, or None when it is done: (position, quaternion, rows)."""
            limits = self._limits
            row_t, row_r = limits["row_max_translation_m"], limits["row_max_rotation_rad"]
            if track["before"] is not None:
                moved = (float(np.linalg.norm(p - track["before"][0])) >= STILL_FRACTION * row_t
                         or angle_between(track["before"][1], q) >= STILL_FRACTION * row_r)
                track["still"] = 0 if moved else track["still"] + 1
            track["before"] = (p, q)
            delta = goal_p - p
            dist = float(np.linalg.norm(delta))
            rv = rotvec_between(q, goal_q)
            ang = float(np.linalg.norm(rv))
            track["error"] = (dist, ang)
            if dist <= ARRIVE_FRACTION * row_t and ang <= ARRIVE_FRACTION * row_r:
                track["reached"] = True
                return None
            if track["still"] >= BLOCKED_AFTER:
                track["blocked"] = True
                return None
            best = track["best"]
            gained = best is None or best[0] - dist >= STILL_FRACTION * row_t or best[1] - ang >= STILL_FRACTION * row_r
            track["no_gain"] = 0 if gained else track["no_gain"] + 1
            track["best"] = (dist, ang) if best is None else (min(best[0], dist), min(best[1], ang))
            if track["no_gain"] >= NO_GAIN_AFTER:
                return None
            frac = min(1.0, STEP_FRACTION * limits["correction_max_translation_m"] / max(dist, 1e-9),
                       STEP_FRACTION * limits["correction_max_rotation_rad"] / max(ang, 1e-9))
            rows = max(1, min(limits["correction_max_steps"], math.ceil(max(dist * frac / row_t, ang * frac / row_r) - 1e-9)))
            return p + delta * frac, _unit(quat_mul(quat_from_rotvec(rv * frac), q)), rows

        @staticmethod
        def _track():
            return {"before": None, "still": 0, "best": None, "no_gain": 0, "reached": False, "blocked": False,
                    "error": None}

        @staticmethod
        def _target(pose):
            if not isinstance(pose, Mapping) or set(pose) != {"position", "quaternion_wxyz"}:
                raise ValueError('a pose is {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}')
            position = np.asarray(pose["position"], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("pose.position must be three finite numbers")
            return position, _unit(pose["quaternion_wxyz"])

        def _report(self, arm, track, goal_p, goal_q):
            p, q = self._eef(arm)
            return {"reached": bool(track["reached"]), "blocked": bool(track["blocked"]),
                    "error": {"position_m": float(np.linalg.norm(goal_p - p)), "rotation_rad": float(angle_between(q, goal_q))},
                    "pose": {"position": [float(v) for v in p], "quaternion_wxyz": [float(v) for v in q]}}

        # -- the primitives ------------------------------------------------------------------------------------
        def move_to(self, arm, pose, gripper="keep", path=None):
            goal_p, goal_q = self._target(pose)
            points = [np.asarray(point, dtype=float) for point in (path or [])]
            if len(points) > MAX_WAYPOINTS or any(point.shape != (3,) or not np.isfinite(point).all() for point in points):
                raise ValueError(f"path is at most {MAX_WAYPOINTS} points [x, y, z]")
            rows, primitives, refused = self._rows, self._primitives, None
            track = self._track()
            try:
                for point in (*points, goal_p):
                    track = self._track()
                    for _ in range(MAX_PRIMITIVES):
                        step = self._plan(track, *self._eef(arm), point, goal_q)
                        if step is None:
                            break
                        self._motion("skill_eef", {"arm": arm, "position": [float(v) for v in step[0]],
                                                   "quaternion_wxyz": [float(v) for v in step[1]], "gripper": gripper,
                                                   "steps": step[2]})
                    if track["blocked"]:
                        break
            except _Refused as exc:
                refused = str(exc)[:MAX_ERROR]
            return {**self._report(arm, track, goal_p, goal_q), "refused": refused, "rows": self._rows - rows,
                    "primitives": self._primitives - primitives}

        def move_both(self, poses, gripper=None):
            if not isinstance(poses, Mapping) or not poses or set(poses) - {"left", "right"}:
                raise ValueError("poses is {arm: pose} for left and/or right")
            grippers = dict(gripper or {})
            goals = {arm: self._target(pose) for arm, pose in poses.items()}
            tracks = {arm: self._track() for arm in goals}
            done = {arm: False for arm in goals}
            rows, primitives, refused = self._rows, self._primitives, None
            try:
                for _ in range(MAX_PRIMITIVES):
                    eef = self.state()["eef"]
                    targets, count = {}, 1
                    for arm, (goal_p, goal_q) in goals.items():
                        p = np.asarray(eef[arm]["position"], dtype=float)
                        q = np.asarray(eef[arm]["quaternion_wxyz"], dtype=float)
                        step = None if done[arm] else self._plan(tracks[arm], p, q, goal_p, goal_q)
                        if step is None:
                            done[arm] = True
                            targets[arm] = {"position": [float(v) for v in p], "quaternion_wxyz": [float(v) for v in q],
                                            "gripper": "keep"}
                            continue
                        targets[arm] = {"position": [float(v) for v in step[0]],
                                        "quaternion_wxyz": [float(v) for v in step[1]],
                                        "gripper": grippers.get(arm, "keep")}
                        count = max(count, step[2])
                    if all(done.values()):
                        break
                    self._motion("skill_eef2", {"targets": targets, "steps": count})
            except _Refused as exc:
                refused = str(exc)[:MAX_ERROR]
            out = {"rows": self._rows - rows, "primitives": self._primitives - primitives, "refused": refused}
            for arm, (goal_p, goal_q) in goals.items():
                out[arm] = self._report(arm, tracks[arm], goal_p, goal_q)
            return out

        def set_opening(self, arm, command, rows=1):
            try:
                reply = self._motion("skill_opening", {"arm": arm, "command": float(command), "steps": rows})
            except _Refused as exc:
                return {"rows": 0, "refused": str(exc)[:MAX_ERROR]}
            return {"rows": reply["executed_rows"], "refused": None}

        def locate(self, text, cameras=None):
            try:
                return self._call("skill_locate", {"text": text, "cameras": None if cameras is None else list(cameras)})
            except RuntimeError as exc:
                return {"views": {}, "position": None, "note": str(exc)[:MAX_ERROR], "refused": True}

    return GeneralApi(pipe, skills)


class _Refused(RuntimeError):
    """The host refused one step: nothing moved."""
