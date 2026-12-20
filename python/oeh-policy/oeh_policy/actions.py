"""Native EE action validation and bounded analytic primitives.

Model actions already went through the official OpenWAM coordinate conversion.
This layer never re-normalizes, reorders or silently clips the fast condition.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .contracts import PHASES, STATE, project_state


# Phase checkpoints shared by the dual- and single-arm methods.
TRANSITIONS = {
    "grasp": {"grasp", "verify_grasp", "home"},
    "verify_grasp": {"verify_grasp", "grasp", "carry", "home"},
    "carry": {"carry", "place", "verify_grasp", "home"},
    "place": {"place", "verify_place", "carry", "home"},
    "verify_place": {"verify_place", "place", "retreat", "home"},
    "retreat": {"retreat", "grasp", "home"}, "home": {"home"},
}


# The fields each mode adds to the common ones. check_intent requires exactly these, and the schema the brain is
# shown states them: the kernel's schema subset (type, properties, required, additionalProperties) cannot express a
# per-mode field set, so it is written into descriptions, which the kernel ignores. On the pod (2026-09-25) the flat
# schema let Codex send `arm` with a vla intent, schema-valid and refused here.
MODE_FIELDS = {"vla": ("subgoal",), "move_relative": ("arm", "delta_xyz"), "gripper": ("arm", "opening"),
               "wait": (), "home": ()}


def mode_rules(mode_fields) -> tuple[str, dict[str, str]]:
    """The schema's description of the per-mode field sets, and each mode-specific field's own description."""
    rule = "; ".join(f"{mode}: {', '.join(fields) or 'no other field'}" for mode, fields in mode_fields.items())
    users: dict[str, list[str]] = {}
    for mode, fields in mode_fields.items():
        for field in fields:
            users.setdefault(field, []).append(mode)
    return (f"The mode decides the fields besides the common ones ({rule}). An intent with a field its mode does "
            "not use, or without one it needs, is refused.",
            {field: f"Only with mode {' or '.join(modes)}." for field, modes in users.items()})


def intent_schema(max_steps: int) -> dict:
    rule, only = mode_rules(MODE_FIELDS)
    return {"type": "object", "additionalProperties": False, "description": rule,
            "required": ["observation_id", "mode", "phase", "target", "execute_steps"],
            "properties": {
                "observation_id": {"type": "string", "minLength": 1, "maxLength": 128},
                "mode": {"type": "string", "enum": list(MODE_FIELDS)},
                "phase": {"type": "string", "enum": list(PHASES)},
                "target": {"type": "string", "minLength": 1, "maxLength": 128},
                "execute_steps": {"type": "integer", "minimum": 1, "maximum": max_steps},
                "subgoal": {"type": "string", "minLength": 1, "maxLength": 512, "description": only["subgoal"]},
                "arm": {"type": "string", "enum": ["left", "right"], "description": only["arm"]},
                "delta_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                              "description": only["delta_xyz"]},
                "opening": {"type": "number", "minimum": 0, "maximum": 1, "description": only["opening"]}}}


def validate_action(action: dict, limits: dict) -> dict:
    if not isinstance(action, dict) or set(action) != set(STATE):
        raise ValueError("native EE action requires exactly the four arm fields")
    result = project_state(action)
    for arm in ("left", "right"):
        pose = result[arm + "_ee_pose"]
        bounds = np.asarray(limits[arm + "_xyz_bounds"])
        if np.any(pose[:3] < bounds[:, 0]) or np.any(pose[:3] > bounds[:, 1]):
            raise ValueError("native action outside frozen workspace bounds")
        if abs(np.linalg.norm(pose[3:]) - 1) > 1e-3:
            raise ValueError("native action needs a unit wxyz quaternion")
        opening = result[arm + "_ee_joint_state"][0]
        if not 0 <= opening <= 1:
            raise ValueError("native gripper action outside [0,1]")
    return result


class Method:
    def __init__(self, config: dict):
        self.config = config
        self.phase = "grasp"
        self.target = "unspecified"
        self.home = None
        self.gripper_commands = {}
        # In hybrid mode every slow intent answers an escalation, itself an observation checkpoint, and the
        # fast path never advances the phase: the brain may name any phase there (the runtime logs it).
        self.any_phase = config.get("mode") == "hybrid"

    def seed(self, state: dict):
        # Only the first observation, with explicit previous-command semantics,
        # initializes the command ledger. Later measurements never overwrite it.
        if self.home is None:
            self.home = project_state(state)
            self.gripper_commands = {arm: float(state[arm + "_ee_joint_state"][0])
                                     for arm in ("left", "right")}

    def acknowledged(self, action: dict):
        for arm in ("left", "right"):
            self.gripper_commands[arm] = float(action[arm + "_ee_joint_state"][0])

    def check_intent(self, params: dict):
        allowed = intent_schema(self.config["max_chunk_steps"])["properties"]
        required = {"observation_id", "mode", "phase", "target", "execute_steps"}
        if set(params) - allowed.keys() or required - params.keys():
            raise ValueError("unexpected or missing intent fields")
        if params["phase"] not in PHASES or params["mode"] not in allowed["mode"]["enum"]:
            raise ValueError("unknown phase or capability mode")
        if type(params["execute_steps"]) is not int or not 1 <= params["execute_steps"] <= self.config["max_chunk_steps"]:
            raise ValueError("invalid execution prefix")
        for key in ("observation_id", "target"):
            if not isinstance(params[key], str) or not 0 < len(params[key]) <= 128:
                raise ValueError("invalid intent identity")
        if set(params) != required | set(MODE_FIELDS[params["mode"]]):
            raise ValueError("parameters do not match selected capability")
        if not self.any_phase and params["phase"] not in TRANSITIONS[self.phase]:
            raise ValueError("phase transition skips an observation checkpoint")
        if params["mode"] == "vla" and (not isinstance(params["subgoal"], str) or
                                         not 0 < len(params["subgoal"]) <= 512):
            raise ValueError("invalid VLA subgoal")

    def primitives(self, params: dict, state: dict) -> list[dict]:
        self.check_intent(params)
        if self.home is None or len(self.gripper_commands) != 2:
            raise ValueError("command ledger has not been initialized")
        current = project_state(state)
        for arm in ("left", "right"):
            current[arm + "_ee_pose"] = current[arm + "_ee_pose"].astype(float)
        for arm in ("left", "right"):
            current[arm + "_ee_joint_state"] = np.array([self.gripper_commands[arm]], dtype=np.float32)
        goal = copy.deepcopy(current)
        mode, count = params["mode"], params["execute_steps"]
        if mode == "move_relative":
            arm = params["arm"]
            if arm not in ("left", "right"):
                raise ValueError("invalid arm")
            delta = np.asarray(params["delta_xyz"], dtype=float)
            if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .030000001:
                raise ValueError("relative transport must be finite and at most 3 cm")
            goal[arm + "_ee_pose"][:3] += delta
        elif mode == "gripper":
            arm, opening = params["arm"], params["opening"]
            if arm not in ("left", "right") or isinstance(opening, bool) or not isinstance(opening, (int, float)) or not 0 <= opening <= 1:
                raise ValueError("invalid gripper command")
            goal[arm + "_ee_joint_state"] = np.array([opening], dtype=np.float32)
        elif mode == "home":
            if any(command < .8 for command in self.gripper_commands.values()):
                raise ValueError("open grippers after placement before returning home")
            for arm in ("left", "right"):
                goal[arm + "_ee_pose"] = self.home[arm + "_ee_pose"].copy()
        elif mode != "wait":
            raise ValueError("VLA inference belongs to the model adapter")
        # Cartesian interpolation is a new EE implementation, not the source
        # joint-speed interpolation. Its fixed bounds are part of method identity.
        required_steps = 1
        for arm in ("left", "right"):
            a, b = current[arm + "_ee_pose"], goal[arm + "_ee_pose"]
            angle = 2 * math.acos(float(np.clip(abs(np.dot(a[3:], b[3:])), 0, 1)))
            required_steps = max(required_steps, math.ceil(float(np.linalg.norm(b[:3] - a[:3])) / .005),
                                 math.ceil(angle / .025))
        horizon = max(count, required_steps)
        rows = []
        for step in range(1, count + 1):
            fraction = step / horizon
            row = {}
            for arm in ("left", "right"):
                key = arm + "_ee_pose"
                a, b = current[key].astype(float), goal[key].astype(float)
                if np.dot(a[3:], b[3:]) < 0:
                    b[3:] *= -1
                pose = a + fraction * (b - a)
                pose[3:] /= np.linalg.norm(pose[3:])
                row[key] = pose.astype(np.float32)
                grip = arm + "_ee_joint_state"
                # Speed limits apply to pose; explicit gripper ramps use their
                # requested duration and held channels retain exact commands.
                row[grip] = (current[grip] + step / count * (goal[grip] - current[grip])).astype(np.float32)
            rows.append(validate_action(row, self.config["action_limits"]))
        return rows
