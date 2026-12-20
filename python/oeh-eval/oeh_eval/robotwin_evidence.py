"""What a RoboTwin policy module is given and gives back, recorded identically for every condition.

The released OpenWAM RoboTwin client reads the head and wrist RGB images, the native
`endpose` and the task instruction, nothing else. This module keeps exactly that projection
of each observation handed to the policy module's `eval` callback, and each EE16 vector handed
to `TASK_ENV.take_action`, as policy event sidecar rows in the schema the campaign importer
checks. It never changes an observation or an action and never reads success.
"""

from __future__ import annotations

from typing import Any, Mapping

# The sidecar and its row helpers, shared with RoboCasa GR1's evidence, moved to the bench.adapter common layer (plugin
# protocol R1.3); re-exported here. RoboTwin's projection and its actor-pose initial layout stay in this module.
from .bench_common.evidence import EvidenceLog as _EvidenceLog
from .bench_common.evidence import action_value, plain, policy_input_digest  # noqa: F401
from .record import encoded, sha_bytes

CAMERAS = (("head_camera", "cam_head"), ("left_camera", "cam_left_wrist"), ("right_camera", "cam_right_wrist"))
FIELDS = ("instruction", "state", "vision")


def _rgb(value: Any, name: str):
    import numpy as np
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{name} must be nonempty uint8 RGB")
    return image.copy()


def _pose(value: Any, name: str):
    import numpy as np
    pose = np.asarray(value, dtype=np.float32).reshape(-1)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"{name} must be finite xyz+quaternion")
    return pose.copy()


def project(observation: Mapping[str, Any], instruction: Any) -> dict[str, Any]:
    """The released client's inputs from one native observation.

    Same values, dtypes and shapes as `oeh_policy.robotwin.RoboTwinContract.project_observation`,
    so the OEH runtime's `policy_input` hash and this record agree when they saw the same thing.
    """
    import numpy as np
    instruction = str(instruction)
    if not instruction.strip():
        raise ValueError("native RoboTwin instruction required")
    cameras = observation["observation"]
    vision = {}
    for native, name in CAMERAS:
        if native == "head_camera" or native in cameras:
            vision[name] = {"color": _rgb(cameras[native]["rgb"], native)}
    endpose = observation["endpose"]
    state = {}
    for arm in ("left", "right"):
        state[arm + "_endpose"] = _pose(endpose[arm + "_endpose"], arm + "_endpose")
        grip = np.asarray(endpose[arm + "_gripper"], dtype=np.float32).reshape(-1)
        if grip.shape != (1,) or not np.isfinite(grip).all():
            raise ValueError(f"{arm} gripper must be one finite scalar")
        state[arm + "_gripper"] = grip.copy()
    return {"vision": vision, "state": state, "instruction": instruction}


class EvidenceLog(_EvidenceLog):
    """The attempt's policy event sidecar. The RoboTwin client creates it before any policy code runs."""

    def initial_layout(self, env: Any, *, actual_seed: Any, policy_input_sha256: str) -> str | None:
        """Evaluator-only actor pose fingerprint of the policy episode's first observation; never a policy input."""
        import numpy as np
        try:
            actors = []
            for actor in env.scene.get_all_actors():
                pose = actor.get_pose()
                actors.append({"name": str(actor.get_name()),
                               "position": plain(np.asarray(pose.p, dtype=np.float64)),
                               "quaternion": plain(np.asarray(pose.q, dtype=np.float64))})
            actors.sort(key=lambda item: (item["name"], item["position"], item["quaternion"]))
            if not actors:
                raise ValueError("native scene exposes no actors")
            fingerprint = sha_bytes(encoded(actors))
            self.append("initial_layout", {"actual_seed": actual_seed, "actor_pose_sha256": fingerprint,
                                           "actor_count": len(actors),
                                           "initial_policy_observation_sha256": policy_input_sha256})
            return fingerprint
        except Exception as exc:  # the fingerprint is evidence only; its absence is recorded, not fatal
            self.append("initial_layout_incomplete", {"reason": type(exc).__name__, "actual_seed": actual_seed,
                                                      "initial_policy_observation_sha256": policy_input_sha256})
            return None
