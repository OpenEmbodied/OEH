"""What a RoboCasa GR1 policy is given and gives back, recorded identically for every condition.

The released OpenWAM GR1 client reads the head camera image, the EEF33 state it computes from the live simulation and
the prompt, nothing else. This module keeps exactly that projection of each observation handed to the policy's
``act``, and each EEF33 row an env action was solved from, as policy event sidecar rows in the schema the campaign
importer checks (the common evidence log, ``bench_common.evidence``, with GR1's own initial-layout fingerprint). It never
changes an observation or an action and never reads success.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .record import encoded, sha_bytes
from .bench_common.evidence import EvidenceLog, action_value, plain, policy_input_digest

CAMERA = "ego_view"
FIELDS = ("instruction", "state", "vision")
STATE_DIM = 33

__all__ = ["CAMERA", "FIELDS", "GR1EvidenceLog", "action_value", "eef33_value", "plain", "policy_input_digest",
           "project", "prompt_of", "scene_fingerprint"]


def prompt_of(obs: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    """The prompt the released client sends for ``obs``: its ``act``'s own expression on the keys the loop gave it
    (``openwam2robocasa_gr1_interface.py``: ``prompt_key``, then ``fallback_prompt_key``, then ``language``)."""
    prompt_key = cfg.get("prompt_key", "annotation.human.coarse_action")
    fallback = cfg.get("fallback_prompt_key", "annotation.human.action.task_description")
    return str(obs.get(prompt_key) or obs.get(fallback) or obs.get("language", ""))


def eef33_value(value: Any):
    import numpy as np
    row = np.asarray(value, dtype=np.float32).reshape(-1)
    if row.shape != (STATE_DIM,) or not np.isfinite(row).all():
        raise ValueError("RoboCasa GR1 EEF33 must contain 33 finite scalars")
    return row.copy()


def project(obs: Mapping[str, Any], eef33: Any, instruction: Any, head_camera_key: str) -> dict[str, Any]:
    """The released client's inputs from one native observation.

    Same values, dtypes and shapes as ``oeh_policy.robocasa_gr1.RoboCasaGR1Contract.project_observation``, so the OEH
    runtime's ``policy_input`` hash and this record agree when they saw the same thing."""
    import numpy as np
    instruction = str(instruction)
    if not instruction.strip():
        raise ValueError("native RoboCasa GR1 instruction required")
    image = np.asarray(obs[head_camera_key])
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"{head_camera_key} must be nonempty uint8 RGB")
    return {"vision": {CAMERA: {"color": image.copy()}}, "state": {"eef33": eef33_value(eef33)},
            "instruction": instruction}


def _canonical(value: Any) -> Any:
    """JSON-ready and the same in every process: arrays and scalars as numbers, anything else as its type's name
    (never a repr, which can carry a memory address)."""
    if hasattr(value, "tolist") and callable(value.tolist):
        return _canonical(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return f"<{type(value).__name__}>"


def scene_fingerprint(env: Any) -> dict[str, Any]:
    """The robosuite scene the episode starts in, as the evaluator sees it (never a policy input): the simulation's
    joint positions after the reset and robocasa's episode metadata (layout, style, objects and their placement)."""
    import numpy as np
    wrapper = getattr(env, "unwrapped", env)
    sim_env = getattr(wrapper, "env", wrapper)
    qpos = np.asarray(sim_env.sim.data.qpos, dtype=np.float64)
    meta = _canonical(sim_env.get_ep_meta())
    scene = {"qpos": qpos.tolist(), "ep_meta": meta}
    return {"sha256": sha_bytes(encoded(scene)), "qpos_size": int(qpos.size),
            "layout_id": meta.get("layout_id") if isinstance(meta, dict) else None,
            "style_id": meta.get("style_id") if isinstance(meta, dict) else None}


class GR1EvidenceLog(EvidenceLog):
    """The attempt's policy event sidecar, with GR1's scene fingerprint as the initial layout."""

    def initial_layout(self, env: Any, *, actual_seed: Any, policy_input_sha256: str) -> str | None:
        try:
            scene = scene_fingerprint(env)
            self.append("initial_layout", {"actual_seed": actual_seed, "scene_sha256": scene["sha256"],
                                           "qpos_size": scene["qpos_size"], "layout_id": scene["layout_id"],
                                           "style_id": scene["style_id"],
                                           "initial_policy_observation_sha256": policy_input_sha256})
            return scene["sha256"]
        except Exception as exc:  # the fingerprint is evidence only; its absence is recorded, not fatal
            self.append("initial_layout_incomplete", {"reason": type(exc).__name__, "actual_seed": actual_seed,
                                                      "initial_policy_observation_sha256": policy_input_sha256})
            return None
