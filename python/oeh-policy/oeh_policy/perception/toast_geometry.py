"""make_toast's published geometry without images (no cv2): the toasters' outlines and openings, the slice's size (toast_assets.json, from
the public asset meshes: experiments/review-ladder/toast/tools/assets.py), and the few rotations the skill needs. The skill
(rescue_toast) and the locate (toast_locate) share it; the policy's environment has no cv2, so the skill imports only this."""
from __future__ import annotations

import json
import math
import os

import numpy as np

ASSETS = os.path.join(os.path.dirname(__file__), "toast_assets.json")
TABLE_Z = 0.765  # as pose_geometry.TABLE_Z
TCP_OFFSET = np.array((0.15, 0.0, 0.0))  # as oeh_policy.sim_truth.TCP_OFFSET
SLOT_BELOW_M, SLOT_ABOVE_M = 0.04, 0.09  # the sight plane of an opening: from this far under the rim to this far over it
SLOT_SAMPLES = (24, 12)  # along the opening, up its sight plane


def rz(deg) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def quat_matrix(quat) -> np.ndarray:
    """wxyz -> 3x3 (pose_geometry.quat_matrix)."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_quat(r) -> list:
    """3x3 -> wxyz, w >= 0 (pose_geometry.matrix_quat)."""
    r = np.asarray(r, dtype=float)
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
        q = [0.0] * 4
        q[0] = (r[k, j] - r[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (r[j, i] + r[i, j]) / s
        q[k + 1] = (r[k, i] + r[i, k]) / s
    return [-v for v in q] if q[0] < 0 else q


def load_assets(path=ASSETS):
    with open(path) as f:
        raw = json.load(f)
    toasters = {}
    for name, t in raw["toasters"].items():
        slots = []
        for s in t["slots"]:
            axis = np.array([math.cos(math.radians(s["axis_deg"])), math.sin(math.radians(s["axis_deg"]))])
            slots.append(dict(name=s["name"], centre=np.asarray(s["centre"][:2], dtype=float), axis=axis, length=float(s["length"]),
                              width=float(s["width"]), rim_z=float(s["top_z"]), floor_z=float(s["floor_z"])))
        toasters[name] = dict(points=np.asarray(t["points"], dtype=float), slots=slots, top_z=float(t["top_z"]), extents=t["extents"],
                              z_min=float(np.asarray(t["points"])[:, 2].min()))
    bread = next(iter(raw["bread"].values()))
    ext = sorted(float(v) for v in bread["extents"])
    return toasters, dict(thick=ext[0], w=ext[2], h=ext[1])


_ASSETS = None


def assets():
    global _ASSETS
    if _ASSETS is None:
        _ASSETS = load_assets()
    return _ASSETS


def pose_of(model, pos, yaw):
    """A toaster model's world points' transform: world = rz(yaw) @ p + pos."""
    return rz(yaw), np.asarray(pos, dtype=float)


def slots_of(toaster, pos, yaw):
    """The two openings in the world, right (larger world x) first."""
    rot = rz(yaw)
    out = []
    for s in toaster["slots"]:
        c = rot[:2, :2] @ s["centre"] + np.asarray(pos[:2])
        axis = rot[:2, :2] @ s["axis"]
        out.append(dict(name=s["name"], centre=np.array([c[0], c[1], s["rim_z"] + pos[2]]), axis=axis / np.linalg.norm(axis),
                        length=s["length"], width=s["width"], rim_z=s["rim_z"] + float(pos[2]), floor_z=s["floor_z"] + float(pos[2])))
    out.sort(key=lambda s: -s["centre"][0])
    for s, side in zip(out, ("right", "left")):
        s["side"] = side
    return out


def sight_plane(slot, n=SLOT_SAMPLES):
    """Points on an opening's middle plane: along its length (inside its ends by 1 cm), from under its rim to over it."""
    half = slot["length"] / 2.0 - 0.01
    a = np.linspace(-half, half, n[0])
    z = np.linspace(slot["rim_z"] - SLOT_BELOW_M, slot["rim_z"] + SLOT_ABOVE_M, n[1])
    aa, zz = np.meshgrid(a, z)
    xy = slot["centre"][:2][None, :] + aa.reshape(-1, 1) * slot["axis"][None, :]
    return np.column_stack([xy, zz.reshape(-1)]), zz.reshape(-1)


def opening_lines(slot):
    """Points at an opening's rim: its middle line, its two long rims and the top just past its two ends (for the dark-line read)."""
    across = np.array([-slot["axis"][1], slot["axis"][0]])
    half = slot["length"] / 2.0 - 0.008
    a = np.linspace(-half, half, 20)
    mid = slot["centre"][:2][None, :] + a[:, None] * slot["axis"][None, :]
    z = np.full(len(a), slot["rim_z"] - 0.003)
    out = {"mid": np.column_stack([mid, z])}
    off = slot["width"] / 2.0 + 0.006
    out["rim"] = np.vstack([np.column_stack([mid + s * off * across, z + 0.003]) for s in (-1, 1)])
    c = np.linspace(-slot["width"] / 4.0, slot["width"] / 4.0, 4)
    ends = [slot["centre"][:2] + s * (slot["length"] / 2.0 + 0.007) * slot["axis"] + k * across for s in (-1, 1) for k in c]
    out["ends"] = np.column_stack([np.array(ends), np.full(len(ends), slot["rim_z"])])
    return out


