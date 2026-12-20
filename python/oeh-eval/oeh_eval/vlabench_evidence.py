"""What a VLABench agent is given and gives back, recorded identically for every condition.

The released OpenWAM VLABench client reads three of the four RGB views of VLABench's observation (``rgb[2]``, the
``forward`` camera; ``rgb[3]``, the wrist camera; ``rgb[0]``, the ``right`` camera), ``ee_state``, the evaluator's
``robot_frame`` and the instruction, nothing else. This module keeps exactly that projection of each observation the
Evaluator hands the agent's ``predict``, plus the two finger joints the evaluator measures beside it (the OEH runtime
reads the measured opening from them), and the native row each ``predict`` returned, as policy event sidecar rows in
the schema the campaign importer checks. Camera frames are stored as lossless PNG (record.lossless_png). It never
changes an observation or an action and never reads success.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from .record import encoded, lossless_png, npy_bytes, sha_bytes

# (the teacher's and the record's name, index in VLABench's obs["rgb"]): OpenWAM fa431ec
# benchmarks/vlabench/policy_config.yml head_camera_index 2, left_wrist_camera_index 3, right_wrist_camera_index 0.
CAMERAS = (("forward", 2), ("wrist", 3), ("right", 0))
NATIVE_CAMERAS = 4
FIELDS = ("instruction", "state", "vision")


def plain(value: Any) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        return plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _array(value: Any, size: int, name: str):
    import numpy as np
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be {size} finite values")
    return array.copy()


def _rgb(value: Any, name: str):
    import numpy as np
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{name} must be nonempty uint8 RGB")
    return np.ascontiguousarray(image).copy()


def project(observation: Mapping[str, Any], finger_qpos: Any) -> dict[str, Any]:
    """The released client's inputs from one native observation, plus the measured finger positions.

    Same values, dtypes and shapes as `oeh_policy.vlabench.project_observation`, so the OEH runtime's
    `policy_input` hash and this record agree when they saw the same thing.
    """
    import numpy as np
    instruction = observation.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("native VLABench instruction required")
    frames = np.asarray(observation["rgb"])
    if frames.ndim != 4 or frames.shape[0] != NATIVE_CAMERAS or frames.shape[-1] != 3:
        raise ValueError(f"VLABench obs['rgb'] must hold {NATIVE_CAMERAS} RGB views, got {frames.shape}")
    vision = {name: {"color": _rgb(frames[index], name)} for name, index in CAMERAS}
    state = {"ee_state": _array(observation["ee_state"], 8, "ee_state"),
             "finger_qpos": _array(finger_qpos, 2, "finger_qpos"),
             "robot_frame": _array(observation["robot_frame"], 3, "robot_frame")}
    return {"vision": vision, "state": state, "instruction": instruction}


def policy_input_digest(projected: Mapping[str, Any]) -> str:
    """`oeh_policy.contracts.observation_digest`: raw array bytes with shape and dtype, never JSON pixels."""
    import numpy as np

    def walk(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return {"sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                    "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        return value
    return sha_bytes(encoded(walk(projected)))


def action_value(action: Any) -> Any:
    """A native vector as JSON; a non-finite value is kept visible rather than dropped."""
    value = plain(action)
    flat = value if isinstance(value, list) else [value]
    if all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in flat):
        return value
    return {"nonfinite_action": [repr(item) for item in flat]}


def native_row(result: Any) -> Any:
    """What a ``predict`` returned, ``(target_pos, target_euler, gripper_state)``, as one JSON row of 8 values
    [x, y, z, roll, pitch, yaw, finger1, finger2] in float64 (the OEH gate's digest of the same row matches), or the
    returned value itself when it is not that shape (kept visible; the official loop decides what it does with it)."""
    import numpy as np
    try:
        pos, euler, gripper = result
        row = np.concatenate([np.asarray(part, dtype=np.float64).reshape(-1) for part in (pos, euler, gripper)])
    except (TypeError, ValueError):
        return {"unexpected_predict_result": repr(result)[:400]}
    if row.shape != (8,):
        return {"unexpected_predict_result": action_value(row)}
    return action_value(row)


class EvidenceLog:
    """The attempt's policy event sidecar. The VLABench client creates it before any policy code runs."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8"):  # one sidecar per attempt; an existing file means a reused attempt
            pass
        self.directory = self.path.parent / "policy-observations"
        self.directory.mkdir(exist_ok=False)
        self.observations = 0
        self.proposals = 0

    def append(self, kind: str, payload: Mapping[str, Any]) -> None:
        row = {"kind": kind, "payload": plain(payload), "mono_ns": time.monotonic_ns()}
        with self.path.open("ab") as stream:
            stream.write(encoded(row))
            stream.flush()
            os.fsync(stream.fileno())

    def _store(self, value: Any, index: int, slot: int, label: str) -> dict[str, Any]:
        """One array on disk: a camera frame as lossless PNG, anything else as .npy; the identity is the .npy bytes'
        sha256 either way (record.lossless_png), written before the event that names it."""
        identity = npy_bytes(value)
        png = lossless_png(value, identity)
        file = self.directory / f"{index:07d}-{slot:03d}.{'npy' if png is None else 'png'}"
        with file.open("xb") as stream:
            stream.write(identity if png is None else png)
            stream.flush()
            os.fsync(stream.fileno())
        item = {"path": str(file.relative_to(self.path.parent)), "sha256": sha_bytes(identity),
                "shape": list(value.shape), "dtype": str(value.dtype), "label": label}
        if png is not None:
            item.update(format="png", file_sha256=sha_bytes(png), bytes=len(png))
        return item

    def observation(self, projected: Mapping[str, Any], *, native_step: int,
                    bind_policy_input: bool) -> tuple[str, str]:
        """Materialize every array, hash the descriptor; bind it to the OEH `policy_input` when asked."""
        import numpy as np
        index = self.observations
        files: list[dict[str, Any]] = []

        def save(value: Any, label: str) -> Any:
            if isinstance(value, np.ndarray):
                item = self._store(value, index, len(files), label)
                files.append(item)
                return {"array_sha256": item["sha256"], "shape": item["shape"], "dtype": item["dtype"]}
            if isinstance(value, Mapping):
                return {str(k): save(v, f"{label}/{k}") for k, v in value.items()}
            return plain(value)

        descriptor = save(projected, "obs")
        digest = sha_bytes(encoded(descriptor))
        bound = policy_input_digest(projected)
        payload = {"index": index, "sha256": digest, "fields": sorted(projected), "descriptor": descriptor,
                   "files": files, "native_step": native_step}
        if bind_policy_input:
            payload["policy_input_sha256"] = bound
        self.append("observation", payload)
        self.observations += 1
        return digest, bound

    def initial_layout(self, physics: Any, *, case: Mapping[str, Any], episode_config_sha256: str,
                       policy_input_sha256: str) -> str | None:
        """Evaluator-only fingerprint of the scene at the policy episode's first observation; never a policy input:
        every joint position and every geom's and material's texture, material and colour assignment (a track's
        texture randomness changes those)."""
        import numpy as np
        try:
            model, data = physics.model, physics.data
            arrays = {"qpos": np.asarray(data.qpos, dtype=np.float64)}
            for name in ("geom_matid", "geom_rgba", "mat_texid", "mat_rgba", "geom_size"):
                if hasattr(model, name):
                    arrays[name] = np.asarray(getattr(model, name))
            if arrays["qpos"].size == 0:
                raise ValueError("native scene exposes no joint positions")
            fingerprint = sha_bytes(encoded({name: {"sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes())
                                                    .hexdigest(), "shape": list(value.shape),
                                                    "dtype": str(value.dtype)}
                                             for name, value in sorted(arrays.items())}))
            self.append("initial_layout", {**dict(case), "episode_config_sha256": episode_config_sha256,
                                           "scene_sha256": fingerprint, "fields": sorted(arrays),
                                           "initial_policy_observation_sha256": policy_input_sha256})
            return fingerprint
        except Exception as exc:  # the fingerprint is evidence only; its absence is recorded, not fatal
            self.append("initial_layout_incomplete", {**dict(case), "reason": type(exc).__name__,
                                                      "episode_config_sha256": episode_config_sha256,
                                                      "initial_policy_observation_sha256": policy_input_sha256})
            return None

    def proposed(self, value: Any, digest: str) -> int:
        index = self.proposals
        self.append("action_proposed", {"index": index, "sha256": digest, "action": value})
        self.proposals += 1
        return index
