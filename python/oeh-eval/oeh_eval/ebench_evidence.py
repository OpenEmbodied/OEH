"""What an EBench policy driver is given and gives back, recorded identically for every condition.

OpenWAM's released EBench bridge reads, from each GenManip observation, the three RGB views, the measured state
(``state.ee_pose``, ``state.gripper``, ``state.base``) and the instruction, nothing else. This module keeps exactly
that projection of each observation handed to the driver's ``act``, and each action dict handed to the client's
``step``, as policy event sidecar rows in the schema the campaign importer checks. It never changes an observation or
an action and never reads success.

The camera frames are stored as GenManip sent them: JPEG bytes (``genmanip/core/evaluator/env.py`` ``get_obs`` encodes
each view with TurboJPEG at quality 85, and the client decodes them). The descriptor names each file's sha256 and the
identity of the decoded array the driver received (the sha256 of its ``.npy`` serialization, as every other
benchmark's record names arrays), so a frame is reproducible from its file with the same decoder. A view the server
sent as a raw array is stored as ``.npy``.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from .record import encoded, npy_bytes, sha_bytes

CAMERAS = (("video.overlook_camera_view", "cam_overlook"), ("video.left_camera_view", "cam_left_wrist"),
           ("video.right_camera_view", "cam_right_wrist"))
FIELDS = ("instruction", "state", "vision")
ARMS = ("left", "right")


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


def _rgb(value: Any, name: str):
    import numpy as np
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{name} must be nonempty uint8 RGB")
    return image.copy()


def _floats(value: Any, size: int, name: str):
    import numpy as np

    def leaves(node):
        if isinstance(node, (list, tuple)):
            for item in node:
                yield from leaves(item)
        else:
            yield np.asarray(node, dtype=np.float64).reshape(-1)
    try:
        array = np.concatenate(list(leaves(value))) if isinstance(value, (list, tuple)) else \
            np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold {size} finite numbers") from None
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must hold {size} finite numbers")
    return array.copy()


def project(observation: Mapping[str, Any]) -> dict[str, Any]:
    """The released driver's inputs from one GenManip observation.

    Same values, dtypes and shapes as ``oeh_policy.ebench.project``, so the OEH runtime's ``policy_input`` hash and
    this record agree when they saw the same thing."""
    instruction = observation.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("native EBench instruction required")
    vision = {name: {"color": _rgb(observation[key], key)} for key, name in CAMERAS}
    poses = _floats(observation["state.ee_pose"], 14, "state.ee_pose")
    state = {"left_ee_pose": poses[:7], "right_ee_pose": poses[7:],
             "gripper": _floats(observation["state.gripper"], 4, "state.gripper"),
             "base": _floats(observation["state.base"], 3, "state.base")}
    return {"vision": vision, "state": state, "instruction": instruction}


def policy_input_digest(projected: Mapping[str, Any]) -> str:
    """``oeh_policy.contracts.observation_digest``: raw array bytes with shape and dtype, never JSON pixels."""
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
    """The submitted native action as JSON; a non-finite number is kept visible rather than dropped."""
    value = plain(action)

    def finite(item: Any) -> bool:
        if isinstance(item, dict):
            return all(finite(v) for v in item.values())
        if isinstance(item, list):
            return all(finite(v) for v in item)
        return not isinstance(item, float) or math.isfinite(item)
    return value if finite(value) else {"nonfinite_action": repr(value)}


class EvidenceLog:
    """The attempt's policy event sidecar. The EBench client creates it before any policy code runs."""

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

    def _write(self, name: str, data: bytes) -> str:
        file = self.directory / name
        with file.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return str(file.relative_to(self.path.parent))

    def observation(self, projected: Mapping[str, Any], encoded_views: Mapping[str, Any], *, native_step: Any,
                    bind_policy_input: bool) -> tuple[str, str]:
        """Store the views (JPEG as received, else .npy), keep the state and instruction in the descriptor, hash the
        descriptor; bind it to the OEH ``policy_input`` when asked. ``encoded_views``: camera name -> the JPEG bytes
        GenManip sent for it (absent when it sent an array)."""
        index = self.observations
        files: list[dict[str, Any]] = []
        vision = {}
        for slot, (_, name) in enumerate(CAMERAS):
            array = projected["vision"][name]["color"]
            identity = npy_bytes(array)
            data = encoded_views.get(name)
            if isinstance(data, (bytes, bytearray)) and data:
                path = self._write(f"{index:07d}-{slot:03d}.jpg", bytes(data))
                item = {"path": path, "sha256": sha_bytes(bytes(data)), "kind": "encoded_bytes",
                        "format": "jpeg", "size": len(data), "decoded_array_sha256": sha_bytes(identity),
                        "label": f"obs/vision/{name}/color"}
                vision[name] = {"color": {"jpeg_sha256": item["sha256"], "size": len(data),
                                          "array_sha256": sha_bytes(identity), "shape": list(array.shape),
                                          "dtype": str(array.dtype)}}
            else:
                path = self._write(f"{index:07d}-{slot:03d}.npy", identity)
                item = {"path": path, "sha256": sha_bytes(identity), "shape": list(array.shape),
                        "dtype": str(array.dtype), "label": f"obs/vision/{name}/color"}
                vision[name] = {"color": {"array_sha256": item["sha256"], "shape": list(array.shape),
                                          "dtype": str(array.dtype)}}
            files.append(item)
        descriptor = {"instruction": projected["instruction"], "state": plain(projected["state"]), "vision": vision}
        digest = sha_bytes(encoded(descriptor))
        bound = policy_input_digest(projected)
        payload = {"index": index, "sha256": digest, "fields": sorted(descriptor), "descriptor": descriptor,
                   "files": files, "native_step": native_step}
        if bind_policy_input:
            payload["policy_input_sha256"] = bound
        self.append("observation", payload)
        self.observations += 1
        return digest, bound

    def proposed(self, value: Any, digest: str) -> int:
        index = self.proposals
        self.append("action_proposed", {"index": index, "sha256": digest, "action": value})
        self.proposals += 1
        return index
