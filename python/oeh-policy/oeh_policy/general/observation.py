"""What the general profile reads from the official observation beyond the pinned RGB / end-effector contract.

Three things, all named by the benchmark's Agent Track rule as permitted per-episode inputs:

- ``obs["extra_info"]["detailed_instruction"]``: the task's official detailed description;
- ``obs["vision"][camera]["intrinsic_matrix"]`` and ``["extrinsic_matrix"]``: each camera's parameters, present
  only when the environment's configuration emits them;
- ``obs["state"]["left_arm_joint_state"]`` and ``["right_arm_joint_state"]``: the arms' joint angles (proprioceptive
  state), for the locate component only (where an arm is in a camera's view, where a link is).

Nothing else of ``extra_info``, of a camera entry or of the state passes. They are kept apart from the pinned
observation: the base policy's input and the model's packet do not change. Matrices and joint angles travel as plain
lists so that every record of an observation stays JSON. No value here is a constant of this package: all of it is
the episode's own observation.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..contracts import CAMERAS

EXTRA_FIELD, DESCRIPTION_KEY = "extra_info", "detailed_instruction"
PERMITTED_DESCRIPTION, PERMITTED_CAMERAS, PERMITTED_JOINTS = "extra_info", "camera_parameters", "joint_state"
JOINT_FIELD = "joint_state"
JOINT_KEYS = ("left_arm_joint_state", "right_arm_joint_state")
JOINTS_MAX = 16                # joint values per arm the harness accepts (control design: a bound on input size)
CAMERA_KEYS = {"intrinsic_matrix": (3, 3), "extrinsic_matrix": (4, 4)}
DESCRIPTION_MAX = 20000        # characters of a description the harness accepts (control design: a bound on input size)


def detailed_instruction(obs) -> str | None:
    """The observation's official detailed description, or None when the environment gives none."""
    extra = obs.get(EXTRA_FIELD) if isinstance(obs, Mapping) else None
    text = extra.get(DESCRIPTION_KEY) if isinstance(extra, Mapping) else None
    if text is None:
        return None
    if not isinstance(text, str) or not text.strip() or len(text) > DESCRIPTION_MAX:
        raise ValueError(f"extra_info.detailed_instruction must be a non-empty text of at most {DESCRIPTION_MAX} characters")
    return text


def camera_parameters(view) -> dict:
    """One camera entry's matrices as nested lists; empty when the entry carries none. Malformed ones are refused."""
    out = {}
    for key, shape in CAMERA_KEYS.items():
        value = view.get(key) if isinstance(view, Mapping) else None
        if value is None:
            continue
        raw = value.detach().cpu().numpy() if hasattr(value, "detach") else value
        array = np.asarray(raw, dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"camera {key} must be a finite {shape[0]}x{shape[1]} matrix")
        out[key] = array.tolist()
    return out


def joint_state(obs) -> dict:
    """The arms' joint angles as plain lists, from an official observation (``state``) or from one already projected
    (``joint_state``); empty when the observation carries none. Malformed ones are refused."""
    source = obs.get(JOINT_FIELD) if isinstance(obs, Mapping) and isinstance(obs.get(JOINT_FIELD), Mapping) else \
        (obs.get("state") if isinstance(obs, Mapping) else None)
    out = {}
    for key in JOINT_KEYS:
        value = source.get(key) if isinstance(source, Mapping) else None
        if value is None:
            continue
        raw = value.detach().cpu().numpy() if hasattr(value, "detach") else value
        array = np.asarray(raw, dtype=float).reshape(-1)
        if not 1 <= array.size <= JOINTS_MAX or not np.isfinite(array).all():
            raise ValueError(f"{key} must be 1..{JOINTS_MAX} finite joint values")
        out[key] = array.tolist()
    return out


def extras(obs: Mapping) -> dict:
    """The permitted extras of ``obs`` alone, apart from the pinned observation the base policy is given:
    ``{"vision": {camera: {matrices}}}`` plus ``extra_info`` when the environment gives a description and
    ``joint_state`` when it gives the arms' joint angles."""
    return copy_into({"vision": {camera: {} for camera in CAMERAS}}, obs)


def with_cameras(observation: Mapping, extra: Mapping | None) -> dict:
    """The pinned observation with each camera's parameters beside its image and the arms' joint angles, for the
    locate component."""
    views = (extra or {}).get("vision") or {}
    joints = (extra or {}).get(JOINT_FIELD)
    return {**observation, "vision": {camera: {**view, **views.get(camera, {})}
                                      for camera, view in observation["vision"].items()},
            **({JOINT_FIELD: joints} if joints else {})}


def copy_into(projected: dict, obs: Mapping, *, description: bool = True, cameras: bool = True,
              joints: bool = True) -> dict:
    """Add the permitted extras of ``obs`` to an already projected observation, in place; returns it."""
    if joints:
        angles = joint_state(obs)
        if angles:
            projected[JOINT_FIELD] = angles
    if description:
        text = detailed_instruction(obs)
        if text is not None:
            projected[EXTRA_FIELD] = {DESCRIPTION_KEY: text}
    if cameras:
        for camera in CAMERAS:
            extra = camera_parameters((obs.get("vision") or {}).get(camera))
            if extra:
                projected["vision"][camera].update(extra)
    return projected
