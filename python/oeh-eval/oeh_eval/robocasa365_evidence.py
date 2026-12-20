"""What a RoboCasa365 policy is given and gives back, recorded identically for every condition.

The released OpenWAM RoboCasa365 client (``openwam2robocasa365_interface.OpenWAMRoboCasa365Policy.act``) reads three
of the gym wrapper's views, five state arrays and the task instruction the official loop hands it, nothing else. This
module keeps exactly that projection of each observation handed to the policy's ``act`` and each native action dict
handed to ``env.step``, as policy event sidecar rows in the schema the campaign importer checks. Camera frames are
stored as lossless PNG on worker threads (``oeh_eval.record.lossless_png``: the identity stays the ``.npy`` bytes'
sha256), the state arrays as ``.npy``. It never changes an observation or an action and never reads success.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from .record import encoded, lossless_png, npy_bytes, sha_bytes

# The gym wrapper's views (PandaOmronKeyConverter, 256x256, flipped upright) -> their names in the record, in the order
# of OpenWAM's slots (head, left wrist, right); oeh_policy.robocasa365.CAMERAS is the same table.
CAMERAS = (("video.robot0_agentview_left", "robot0_agentview_left"),
           ("video.robot0_eye_in_hand", "robot0_eye_in_hand"),
           ("video.robot0_agentview_right", "robot0_agentview_right"))
# The released client's DEFAULT_STATE_KEYS -> their names in the record (oeh_policy.robocasa365.STATE_KEYS).
STATE_KEYS = tuple((f"state.{key}", key) for key in ("base_position", "base_rotation", "end_effector_position_relative",
                                                    "end_effector_rotation_relative", "gripper_qpos"))
STATE_SIZES = {"base_position": 3, "base_rotation": 4, "end_effector_position_relative": 3,
               "end_effector_rotation_relative": 4, "gripper_qpos": 2}
FIELDS = ("instruction", "state", "vision")
# The released client's ACTION_SLICES, in the flat action12 order (checked against the loaded client by the runner).
ACTION_SLICES = (("action.end_effector_position", 0, 3), ("action.end_effector_rotation", 3, 6),
                 ("action.gripper_close", 6, 7), ("action.base_motion", 7, 11), ("action.control_mode", 11, 12))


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


def jsonable(value: Any) -> Any:
    """``plain``, with whatever JSON cannot hold named instead (a non-finite float, an object): for fingerprints of
    the simulator's episode metadata, never for policy input."""
    value = plain(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return f"<{type(value).__name__}>"


def _rgb(value: Any, name: str):
    import numpy as np
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{name} must be nonempty uint8 RGB")
    return image.copy()


def project(observation: Mapping[str, Any], instruction: Any) -> dict[str, Any]:
    """The released client's inputs from one gym-wrapper observation and the loop's instruction.

    Same values, dtypes and shapes as ``oeh_policy.robocasa365.RoboCasa365Contract.project_observation``, so the OEH
    runtime's ``policy_input`` hash and this record agree when they saw the same thing."""
    import numpy as np
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("native RoboCasa365 instruction required")
    vision = {name: {"color": _rgb(observation[key], key)} for key, name in CAMERAS}
    state = {}
    for key, name in STATE_KEYS:
        value = np.asarray(observation[key], dtype=np.float32).reshape(-1).copy()
        if value.shape != (STATE_SIZES[name],) or not np.isfinite(value).all():
            raise ValueError(f"RoboCasa365 state {name} must be {STATE_SIZES[name]} finite numbers")
        state[name] = value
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


def flat(sliced: Mapping[str, Any]) -> Any:
    """The action dict the official loop hands ``env.step`` as the 12-vector it was sliced from (float32)."""
    import numpy as np
    if not isinstance(sliced, Mapping) or set(sliced) != {key for key, _, _ in ACTION_SLICES}:
        raise ValueError(f"a RoboCasa365 action dict has exactly {[key for key, _, _ in ACTION_SLICES]}")
    vector = np.zeros(12, dtype=np.float32)
    for key, start, end in ACTION_SLICES:
        part = np.asarray(sliced[key], dtype=np.float32).reshape(-1)
        if part.shape != (end - start,):
            raise ValueError(f"RoboCasa365 {key} needs {end - start} values")
        vector[start:end] = part
    return vector


def action_value(action: Any) -> Any:
    """The submitted native vector as JSON; a non-finite value is kept visible rather than dropped."""
    value = plain(action)
    items = value if isinstance(value, list) else [value]
    if all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in items):
        return value
    return {"nonfinite_action": [repr(item) for item in items]}


class EvidenceLog:
    """The attempt's policy event sidecar. The RoboCasa365 client creates it before any policy code runs."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8"):  # one sidecar per attempt; an existing file means a reused attempt
            pass
        self.directory = self.path.parent / "policy-observations"
        self.directory.mkdir(exist_ok=False)
        self.observations = 0
        self.proposals = 0
        # Frames are encoded (lossless PNG) and written on worker threads; the observation event is appended only once
        # every file of the observation is on disk (as oeh_eval.direct_bridge.BridgeLog).
        self.writers = ThreadPoolExecutor(max_workers=len(CAMERAS), thread_name_prefix="oeh-evidence")

    def append(self, kind: str, payload: Mapping[str, Any]) -> None:
        row = {"kind": kind, "payload": plain(payload), "mono_ns": time.monotonic_ns()}
        with self.path.open("ab") as stream:
            stream.write(encoded(row))
            stream.flush()
            os.fsync(stream.fileno())

    def _store(self, value: Any, identity: bytes, index: int, slot: int, item: dict) -> None:
        png = lossless_png(value, identity)
        file = self.directory / f"{index:07d}-{slot:03d}.{'npy' if png is None else 'png'}"
        with file.open("xb") as stream:
            stream.write(identity if png is None else png)
            stream.flush()
            os.fsync(stream.fileno())
        item["path"] = str(file.relative_to(self.path.parent))
        if png is not None:
            item.update(format="png", file_sha256=sha_bytes(png), bytes=len(png))

    def observation(self, projected: Mapping[str, Any], *, native_step: int,
                    bind_policy_input: bool) -> tuple[str, str]:
        """Materialize every array, hash the descriptor; bind it to the OEH ``policy_input`` when asked."""
        import numpy as np
        index = self.observations
        files: list[dict[str, Any]] = []
        pending = []

        def save(value: Any, label: str) -> Any:
            if isinstance(value, np.ndarray):
                identity = npy_bytes(value)
                item = {"path": None, "sha256": sha_bytes(identity), "shape": list(value.shape),
                        "dtype": str(value.dtype), "label": label}
                pending.append(self.writers.submit(self._store, value, identity, index, len(files), item))
                files.append(item)
                return {"array_sha256": item["sha256"], "shape": item["shape"], "dtype": item["dtype"]}
            if isinstance(value, Mapping):
                return {str(k): save(v, f"{label}/{k}") for k, v in value.items()}
            return plain(value)

        descriptor = save(projected, "obs")
        for job in pending:
            job.result()  # every file written (or the exception that stopped it) before the event names them
        digest = sha_bytes(encoded(descriptor))
        bound = policy_input_digest(projected)
        payload = {"index": index, "sha256": digest, "fields": sorted(projected), "descriptor": descriptor,
                   "files": files, "native_step": native_step}
        if bind_policy_input:
            payload["policy_input_sha256"] = bound
        self.append("observation", payload)
        self.observations += 1
        return digest, bound

    def initial_layout(self, env: Any, *, actual_seed: Any, policy_input_sha256: str) -> dict[str, Any] | None:
        """Evaluator-only fingerprint of the kitchen the policy episode starts in (the layout and style RoboCasa drew
        from the seed, its episode metadata and the initial joint state); never a policy input."""
        import numpy as np
        try:
            kitchen = kitchen_env(env)
            meta = kitchen.get_ep_meta()
            qpos = np.asarray(kitchen.sim.data.qpos, dtype=np.float64)
            payload = {"actual_seed": actual_seed, "layout_id": jsonable(meta.get("layout_id")),
                       "style_id": jsonable(meta.get("style_id")),
                       "ep_meta_sha256": sha_bytes(encoded(jsonable(meta))),
                       "qpos_sha256": hashlib.sha256(qpos.tobytes()).hexdigest(), "qpos_size": int(qpos.size),
                       "initial_policy_observation_sha256": policy_input_sha256}
            self.append("initial_layout", payload)
            return payload
        except Exception as exc:  # the fingerprint is evidence only; its absence is recorded, not fatal
            self.append("initial_layout_incomplete", {"reason": type(exc).__name__, "actual_seed": actual_seed,
                                                      "initial_policy_observation_sha256": policy_input_sha256})
            return None

    def proposed(self, value: Any, digest: str) -> int:
        index = self.proposals
        self.append("action_proposed", {"index": index, "sha256": digest, "action": value})
        self.proposals += 1
        return index

    def close(self) -> None:
        self.writers.shutdown(wait=True)


def kitchen_env(env: Any) -> Any:
    """RoboCasa's Kitchen environment under the gym environment the official loop made: gymnasium's wrappers forward
    no attributes, so ``unwrapped`` (robocasa's ``RoboCasaGymEnv``), then its ``env``."""
    unwrapped = getattr(env, "unwrapped", env)
    return getattr(unwrapped, "env", unwrapped)
