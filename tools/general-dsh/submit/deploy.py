"""XPolicyLab policy entry (``policy/<POLICY>/deploy.py``): the official episode loop through the frozen
``oeh_policy.deploy``. The frozen loop writes one evidence sidecar per episode at ``$OEH_EVAL_EVENTS`` and refuses a
file that already exists. The official client runs every episode in one process, so from the second call on this
entry points ``OEH_EVAL_EVENTS`` at ``<original dir>/episode-000N/<original name>`` (the policy server's front end
uses the same naming). Without ``OEH_EVAL_EVENTS`` nothing changes and the frozen code reports it as before.
Known consequence: a client that re-enters an episode after a failure lands in the next directory and is recorded as
a new episode, where the frozen code alone refused the re-entry.

Encoded-image compatibility (``DEBUG_OBS_ENCODED=1``): when an environment emits encoded camera buffers (1-D uint8
arrays, bytes/bytearray/memoryview, or S/U/O arrays) instead of 3-D RGB arrays, ``_DecodedObsEnv`` decodes them to
``(H, W, 3)`` uint8 RGB arrays before handing the observation to the frozen ``oeh_policy.deploy``. Raw 3-D numeric
arrays pass through untouched without copying."""
from collections.abc import Mapping
import io
import os
from pathlib import Path

from oeh_policy.deploy import eval_one_episode as oeh_episode

EVENTS_ENV = "OEH_EVAL_EVENTS"
_BASE = os.environ.get(EVENTS_ENV) or None
_CALLS = 0


def _events_for_this_episode():
    global _CALLS
    _CALLS += 1
    if _BASE and _CALLS > 1:
        base = Path(_BASE)
        here = base.parent / f"episode-{_CALLS:04d}"
        here.mkdir(parents=True, exist_ok=True)
        os.environ[EVENTS_ENV] = str(here / base.name)


def _is_raw_rgb_array(color) -> bool:
    try:
        import numpy as np
    except ImportError:
        return False
    return isinstance(color, np.ndarray) and color.ndim == 3 and color.dtype.kind in "biuf"


def _decode_color(color):
    """Decode an encoded camera frame (e.g. DEBUG_OBS_ENCODED=1) to an (H, W, 3) uint8 RGB ndarray."""
    try:
        from XPolicyLab.utils.process_data import decode_image_bit
        return decode_image_bit(color)
    except ImportError:
        pass
    import numpy as np
    if isinstance(color, np.ndarray):
        if color.dtype == np.uint8 and color.ndim == 1:
            raw = color.tobytes()
        elif color.dtype.kind in {"S", "U", "O"} and color.ndim == 0:
            raw = color.item()
        else:
            return color
    else:
        raw = color
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    elif isinstance(raw, bytearray):
        raw = bytes(raw)
    elif isinstance(raw, str):
        raw = raw.encode("latin1")
    if not isinstance(raw, bytes) or not raw:
        return color
    try:
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    except ImportError:
        import cv2
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError("failed to decode encoded camera image")
        return arr[:, :, ::-1].copy()


def _normalize_obs(obs):
    if not isinstance(obs, Mapping):
        return obs
    vision = obs.get("vision")
    if not isinstance(vision, Mapping):
        return obs
    decoded_vision = None
    for cam, entry in vision.items():
        if not isinstance(entry, Mapping) or "color" not in entry:
            continue
        color = entry["color"]
        if _is_raw_rgb_array(color):
            continue
        decoded = _decode_color(color)
        if decoded is color:
            continue
        if decoded_vision is None:
            decoded_vision = dict(vision)
        new_entry = dict(entry)
        new_entry["color"] = decoded
        decoded_vision[cam] = new_entry
    if decoded_vision is None:
        return obs
    out = dict(obs)
    out["vision"] = decoded_vision
    return out


class _DecodedObsEnv:
    """Thin proxy over TASK_ENV that decodes encoded vision frames only when needed."""

    def __init__(self, env):
        self._env = env

    def get_obs(self):
        return _normalize_obs(self._env.get_obs())

    def __getattr__(self, name):
        return getattr(self._env, name)


def eval_one_episode(TASK_ENV, model_client):
    _events_for_this_episode()
    env = None if TASK_ENV is None else _DecodedObsEnv(TASK_ENV)
    return oeh_episode(env, model_client)
