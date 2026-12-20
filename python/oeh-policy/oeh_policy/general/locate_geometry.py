"""General locate geometry: pixel rays, triangulation and projection from the camera matrices an observation carries.

Pure numpy. Every camera fact used here arrives in the observation: ``intrinsic_matrix`` (3x3, pixels) and
``extrinsic_matrix`` (4x4, camera to world, metres). This file holds no camera pose, no focal length and no size or
height of anything. A camera entry without both matrices is no camera here (None), and the caller reports that 3D is
unavailable; nothing falls back to a constant.

Pixels: u to the right (column), v down (row), the origin at the centre of the top-left pixel.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping

import numpy as np

# The axes of the camera frame that the extrinsic matrix maps to the world. "usd": +X right, +Y up, the camera looks
# along -Z. "opencv": +X right, +Y down, the camera looks along +Z. "usd" comes from reading the official camera
# manager at commit fbfbbcb (read 2026-11-16) and must be confirmed on the running simulator. This constant is the
# single switch: camera_from_observation stamps it on every camera, and the functions below read the stamp.
EXTRINSIC_CAMERA_AXES = "usd"

MATRIX_TOLERANCE = 1e-4  # largest deviation accepted in a matrix's fixed entries and a rotation's orthonormality; a control-design choice
MIN_CROSSING_DEG = 3.0  # crossing-angle floor in degrees: under it triangulation is refused as near-parallel; a control-design choice

# camera axes <- optical axes (+X right, +Y down, +Z forward) for each convention name: definitions, not measurements
_CAMERA_FROM_OPTICAL = {"usd": np.diag([1.0, -1.0, -1.0]), "opencv": np.eye(3)}


def _matrix(value, shape, name):
    raw = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    try:
        matrix = np.array(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric") from exc
    if matrix.shape != shape:
        raise ValueError(f"{name} has shape {matrix.shape}, not {shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} is not finite")
    return matrix


def camera_from_observation(view):
    """One camera's parameters, validated and copied from its observation entry; None when either matrix is missing.

    Returns ``{"K": 3x3 list, "world_from_camera": 4x4 list, "axes": EXTRINSIC_CAMERA_AXES}``. ValueError when a
    matrix is present but malformed: wrong shape, not finite, a focal length that is not positive, fixed entries
    that are not 0 or 1, or a rotation that is not orthonormal and right-handed within MATRIX_TOLERANCE.
    """
    if not isinstance(view, Mapping):
        raise ValueError("a camera entry is a mapping")
    if view.get("intrinsic_matrix") is None or view.get("extrinsic_matrix") is None:
        return None
    if EXTRINSIC_CAMERA_AXES not in _CAMERA_FROM_OPTICAL:
        raise ValueError(f"unknown camera axes {EXTRINSIC_CAMERA_AXES!r}")
    K = _matrix(view["intrinsic_matrix"], (3, 3), "intrinsic_matrix")
    pose = _matrix(view["extrinsic_matrix"], (4, 4), "extrinsic_matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("intrinsic_matrix has a focal length that is not positive")
    if np.abs(K[2] - [0.0, 0.0, 1.0]).max() > MATRIX_TOLERANCE or abs(K[1, 0]) > MATRIX_TOLERANCE:
        raise ValueError("intrinsic_matrix is not [[fx, s, cx], [0, fy, cy], [0, 0, 1]]")
    if np.abs(pose[3] - [0.0, 0.0, 0.0, 1.0]).max() > MATRIX_TOLERANCE:
        raise ValueError("extrinsic_matrix's bottom row is not [0, 0, 0, 1]")
    rotation = pose[:3, :3]
    if np.abs(rotation.T @ rotation - np.eye(3)).max() > MATRIX_TOLERANCE or np.linalg.det(rotation) < 0:
        raise ValueError("extrinsic_matrix's rotation is not orthonormal and right-handed")
    return {"K": K.tolist(), "world_from_camera": pose.tolist(), "axes": EXTRINSIC_CAMERA_AXES}


def _parts(camera):
    """(K, world_from_camera, camera_from_optical) of a camera made by camera_from_observation."""
    if camera["axes"] not in _CAMERA_FROM_OPTICAL:
        raise ValueError(f"unknown camera axes {camera['axes']!r}")
    return (np.asarray(camera["K"], dtype=float), np.asarray(camera["world_from_camera"], dtype=float),
            _CAMERA_FROM_OPTICAL[camera["axes"]])


def pixel_ray(camera, u, v):
    """The world-frame ray through pixel (u, v): (origin xyz, unit direction xyz), two float arrays."""
    K, pose, camera_from_optical = _parts(camera)
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError("a pixel is two finite numbers")
    optical = np.linalg.solve(K, np.array([float(u), float(v), 1.0]))  # at depth 1 along the view direction
    direction = pose[:3, :3] @ (camera_from_optical @ optical)
    return pose[:3, 3].copy(), direction / np.linalg.norm(direction)


def project(camera, xyz):
    """The pixel (u, v) a world point falls on, without regard to the image's edges; None when it is behind the camera."""
    K, pose, camera_from_optical = _parts(camera)
    point = np.asarray(xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("a point is three finite numbers")
    optical = camera_from_optical.T @ (pose[:3, :3].T @ (point - pose[:3, 3]))
    if optical[2] <= 0:
        return None
    u, v, w = K @ optical
    return float(u / w), float(v / w)


def _rays(rays):
    origins, directions = [], []
    for ray in rays:
        origin, direction = (np.asarray(part, dtype=float) for part in ray)
        norm = np.linalg.norm(direction) if direction.shape == (3,) else 0.0
        if origin.shape != (3,) or not np.isfinite(origin).all() or not math.isfinite(norm) or norm == 0:
            raise ValueError("a ray is a finite origin and a non-zero direction, three numbers each")
        origins.append(origin)
        directions.append(direction / norm)
    return np.array(origins).reshape(-1, 3), np.array(directions).reshape(-1, 3)


def _crossing_deg(a, b):
    """The angle between the lines of two unit directions, 0 (parallel either way) to 90 degrees."""
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), abs(float(a @ b))))


def triangulate(rays):
    """The point closest, in least squares, to two or more rays ``[(origin, direction), ...]`` of one frame.

    Returns ``{"position", "residuals_m", "depths_m", "crossing_deg", "reason"}``: the point, each ray's distance to
    it, its distance along each ray, and the largest crossing angle between any two rays. ``position`` is None, with
    the reason in words, when there are fewer than two rays, when the rays are close to parallel (largest crossing
    angle under MIN_CROSSING_DEG) or when the point lies behind the origin of any ray.
    """
    origins, directions = _rays(rays)
    result = {"position": None, "residuals_m": None, "depths_m": None, "crossing_deg": None, "reason": ""}
    if len(origins) < 2:
        return {**result, "reason": "triangulation needs two or more rays"}
    crossing = max(_crossing_deg(a, b) for a, b in itertools.combinations(directions, 2))
    result["crossing_deg"] = crossing
    if crossing < MIN_CROSSING_DEG:
        return {**result, "reason": f"the rays are close to parallel (largest crossing angle {crossing:.2f} deg, "
                                    f"floor {MIN_CROSSING_DEG:g} deg)"}
    across = np.eye(3) - np.einsum("ni,nj->nij", directions, directions)  # per ray, what is left of a vector off the ray
    point = np.linalg.solve(across.sum(axis=0), np.einsum("nij,nj->i", across, origins))
    offsets = point - origins
    depths = np.einsum("ni,ni->n", offsets, directions)
    residuals = np.linalg.norm(offsets - depths[:, None] * directions, axis=1)
    if (depths <= 0).any():
        behind = ", ".join(str(index) for index in np.nonzero(depths <= 0)[0])
        return {**result, "reason": f"the closest point lies behind the camera of ray {behind}"}
    return {**result, "position": point.tolist(), "residuals_m": residuals.tolist(), "depths_m": depths.tolist()}
