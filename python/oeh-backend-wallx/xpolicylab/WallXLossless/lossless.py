"""Lossless transport for WallX keyframe-memory frames (node -> H100 link, ~1.4 MB/s).

The raw head frames in kfmem_client_state_v1 (ring, mem) and kfmem_history are the bulk of a request (a select-frame
request carries ~16 MB of them). Two transport-only changes, both undone on the server before the model sees the
observation, so every frame it reads is byte-identical to the uncompressed one:

* each frame travels as PNG (lossless) with the sha256 of its raw bytes, checked after decoding;
* a frame this server already received (same sha256) travels as a reference only. The server keeps decoded frames in
  an LRU cache; a reference it no longer holds raises RefMiss, and the client resends that request without references.

The camera images under `vision` are untouched (the upstream client's own encoding, as on the leaderboard).
Used by the OEH plugin (client), XPolicyLab policy/WallXLossless (server wrapper and official-loop client).
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io

import numpy as np

MARK = "__wallx_png__"
REF = "__wallx_ref__"
MISS = "wallx_ref_miss"
STATE_KEYS = ("ring", "mem")


class RefMiss(KeyError):
    pass


def _sha(image: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(repr((image.shape, str(image.dtype))).encode())
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def _png(image: np.ndarray) -> bytes:
    try:
        from PIL import Image
        out = io.BytesIO()
        Image.fromarray(image).save(out, format="PNG", compress_level=1)
        return out.getvalue()
    except ImportError:  # pragma: no cover - envs without Pillow
        import cv2
        ok, data = cv2.imencode(".png", image[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("PNG encoding failed")
        return data.tobytes()


def _unpng(data: bytes) -> np.ndarray:
    try:
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    except ImportError:  # pragma: no cover
        import cv2
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


def _frames(obs):
    """Every {"sim_frame", "face_view"} entry of a request, in place."""
    state = obs.get("kfmem_client_state_v1") or {}
    for key in STATE_KEYS:
        yield from state.get(key) or []
    yield from obs.get("kfmem_history") or []


class Encoder:
    """Client side, one per server connection (it remembers what that server has been sent)."""

    def __init__(self, dedup=True):
        self.dedup = dedup
        self.sent: set[str] = set()

    def encode(self, obs, refs=True):
        out = dict(obs)
        if "kfmem_client_state_v1" in obs:
            out["kfmem_client_state_v1"] = state = dict(obs["kfmem_client_state_v1"])
            for key in STATE_KEYS:
                state[key] = [dict(e) for e in state.get(key) or []]
        out["kfmem_history"] = [dict(e) for e in obs.get("kfmem_history") or []]
        for entry in _frames(out):
            image = entry["face_view"]
            if isinstance(image, dict):
                continue
            image = np.asarray(image)
            sha = _sha(image)
            if refs and self.dedup and sha in self.sent:
                entry["face_view"] = {REF: sha}
            else:
                entry["face_view"] = {MARK: _png(image), "sha256": sha, "shape": list(image.shape)}
                self.sent.add(sha)
        return out

    def forget(self):
        self.sent.clear()


class Decoder:
    """Server side: restores every frame to the raw uint8 array and checks its sha256."""

    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _keep(self, sha, image):
        self.cache[sha] = image
        self.cache.move_to_end(sha)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def decode(self, obs):
        if not any(isinstance(e.get("face_view"), dict) for e in _frames(obs)):
            return obs  # an uncompressed request passes through untouched
        out = dict(obs)
        if "kfmem_client_state_v1" in obs:
            out["kfmem_client_state_v1"] = state = dict(obs["kfmem_client_state_v1"])
            for key in STATE_KEYS:
                state[key] = [dict(e) for e in state.get(key) or []]
        out["kfmem_history"] = [dict(e) for e in obs.get("kfmem_history") or []]
        for entry in _frames(out):
            value = entry["face_view"]
            if not isinstance(value, dict):
                continue
            if REF in value:
                image = self.cache.get(value[REF])
                if image is None:
                    raise RefMiss(f"{MISS}:{value[REF]}")
                self.cache.move_to_end(value[REF])
            else:
                image = np.ascontiguousarray(_unpng(value[MARK]), dtype=np.uint8)
                if list(image.shape) != list(value["shape"]) or _sha(image) != value["sha256"]:
                    raise ValueError("lossless frame does not match its sha256")
                self._keep(value["sha256"], image)
            entry["face_view"] = image
        return out


def call(client, encoder, func_name, obs):
    """client.call with encoded frames; one resend without references after a server-side RefMiss."""
    batch = isinstance(obs, list)
    items = obs if batch else [obs]
    try:
        payload = [encoder.encode(o) for o in items]
        return client.call(func_name=func_name, obs=payload if batch else payload[0])
    except Exception as exc:  # noqa: BLE001 - the transport reports server errors as exceptions or text
        if MISS not in str(exc):
            raise
    encoder.forget()
    payload = [encoder.encode(o, refs=False) for o in items]
    return client.call(func_name=func_name, obs=payload if batch else payload[0])
