"""Public, synchronous RGB/calibration captures and conservative depth fusion.

No simulator depth, object state, reward, model calls or robot actions here.
Pixel coordinates follow the existing OpenCV/DA3 K convention.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .stmem_calibration import project_calibration

CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def make_capture(vision, calibrations, cameras, *, capture_id, episode_id, sim_time_s):
    if (not isinstance(cameras, list) or len(cameras) not in (2, 3)
            or len(set(cameras)) != len(cameras) or not set(cameras) <= CAMERAS):
        raise ValueError("multiview needs two or three distinct public cameras")
    if not capture_id or not episode_id or not np.isfinite(sim_time_s):
        raise ValueError("capture identity and finite simulation time are required")
    views, stamps = [], []
    for camera in cameras:
        rgb = np.array(vision[camera]["color"], copy=True)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("multiview requires native uint8 RGB")
        meta = project_calibration({"color": rgb, "stmem_calibration": calibrations[camera]})
        # A trusted adapter declares the projection; missing distortion is NOT zero.
        if meta.get("distortion") != {"model": "none", "coefficients": []}:
            raise ValueError("multiview v1 requires explicitly calibrated pinhole RGB")
        if not isinstance(meta.get("capture_sequence"), int) or not meta.get("capture_session"):
            raise ValueError("multiview requires native capture session/sequence")
        if not meta.get("calibration_revision"):
            raise ValueError("multiview requires calibration revision")
        stamps.append((meta["capture_session"], meta["capture_sequence"]))
        views.append({"camera": camera, "rgb": rgb, "calibration": meta,
                      "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
    if len(set(stamps)) != 1:
        raise ValueError("mixed native captures cannot be fused")
    return {"schema": "oeh.perception.capture.v1", "capture_id": str(capture_id),
            "episode_id": str(episode_id), "sim_time_s": float(sim_time_s),
            "time_domain": "simulation", "views": views}


def manifest(capture):
    return {**{k: v for k, v in capture.items() if k != "views"},
            "views": [{k: v for k, v in view.items() if k != "rgb"}
                      for view in capture["views"]]}


def save_capture(path, capture):
    np.savez(path, manifest=json.dumps(manifest(capture), allow_nan=False),
             **{f"rgb_{i}": view["rgb"] for i, view in enumerate(capture["views"])})


def load_capture(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["manifest"]))
        if meta.get("schema") != "oeh.perception.capture.v1" or meta.get("time_domain") != "simulation":
            raise ValueError("unsupported capture schema/time domain")
        cameras = [v["camera"] for v in meta["views"]]
        capture = make_capture(
            {c: {"color": data[f"rgb_{i}"]} for i, c in enumerate(cameras)},
            {v["camera"]: v["calibration"] for v in meta["views"]}, cameras,
            capture_id=meta["capture_id"], episode_id=meta["episode_id"], sim_time_s=meta["sim_time_s"])
    if manifest(capture) != meta:
        raise ValueError("capture metadata or RGB hash mismatch")
    return capture


def prepare_views(capture, max_edge):
    """Explicit resize then center crop, so DA3 cannot silently change lattices."""
    sizes = []
    for view in capture["views"]:
        h, w = view["rgb"].shape[:2]
        scale = min(1., max_edge / max(h, w))
        sizes.append((max(14, round(w * scale / 14) * 14),
                      max(14, round(h * scale / 14) * 14)))
    width, height = min(w for w, h in sizes), min(h for w, h in sizes)
    result = []
    for view, (w, h) in zip(capture["views"], sizes):
        raw_h, raw_w = view["rgb"].shape[:2]
        x, y = (w - width) // 2, (h - height) // 2
        image = Image.fromarray(view["rgb"]).resize((w, h), Image.Resampling.BILINEAR)
        image = np.asarray(image.crop((x, y, x + width, y + height))).copy()
        affine = np.array([[w / raw_w, 0, -x], [0, h / raw_h, -y], [0, 0, 1.]])
        result.append({"camera": view["camera"], "image": image,
                       "K": affine @ np.asarray(view["calibration"]["K"]),
                       "world_from_camera": np.asarray(view["calibration"]["world_from_camera"]),
                       "pixel_from_original": affine.tolist(), "original_shape": [raw_h, raw_w]})
    return result


def baseline_scale(predicted_extrinsics, known_extrinsics, *, min_baseline_m, max_relative_spread):
    """Metric/predicted pair-baseline ratio; no 2-view rank-deficient Sim(3) fit.

    Rotation/translation stay the public calibration. Ratios are consistency
    checks, not depth error bounds. Two views provide no redundant scale check.
    """
    def centers(extrinsics):
        ext = np.asarray(extrinsics, float)
        if ext.ndim != 3 or ext.shape[1:] not in ((3, 4), (4, 4)) or not np.isfinite(ext).all():
            raise ValueError("invalid depth-model extrinsics")
        r, t = ext[:, :3, :3], ext[:, :3, 3]
        if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3) or not np.allclose(np.linalg.det(r), 1, atol=1e-3):
            raise ValueError("nonrigid depth-model extrinsics")
        return -np.einsum("nji,nj->ni", r, t)
    pred, known = centers(predicted_extrinsics), centers(known_extrinsics)
    if pred.shape != known.shape or len(pred) not in (2, 3):
        raise ValueError("scale recovery requires two or three matched cameras")
    ratios = []
    for i in range(len(pred)):
        for j in range(i):
            actual, estimated = np.linalg.norm(known[i] - known[j]), np.linalg.norm(pred[i] - pred[j])
            if actual < min_baseline_m or estimated < 1e-8:
                raise ValueError("degenerate camera baseline")
            ratios.append(float(actual / estimated))
    scale = float(np.median(ratios))
    spread = float(max(abs(r / scale - 1) for r in ratios))
    if not np.isfinite(scale) or scale <= 0 or spread > max_relative_spread:
        from .errors import MetricScaleUnavailable
        raise MetricScaleUnavailable({"pair_scale_ratios": ratios,
            "relative_spread": spread, "max_relative_spread": max_relative_spread})
    return scale, {"method": "known_to_predicted_pair_baseline", "factor": scale,
                   "relative_spread": spread, "redundant_check": len(ratios) > 1}


def triangulate_pixels(capture, pixels, *, min_crossing_sine=.05,
                       max_ray_residual_m=.003, max_reprojection_px=1.):
    """Independent geometry check for caller-selected same-point correspondences.

    Uses original pixel coordinates and same-capture calibration; no learned
    depth or horizontal-plane assumption. Correspondence remains an unverified
    caller claim. Not a registered LLM action or a motion planner.
    """
    if not isinstance(pixels, dict) or len(pixels) not in (2, 3):
        raise ValueError("triangulation needs 2/3 named camera pixels")
    if not 0 < min_crossing_sine <= 1 or not np.isfinite([max_ray_residual_m, max_reprojection_px]).all() or min(max_ray_residual_m, max_reprojection_px) <= 0:
        raise ValueError("invalid triangulation thresholds")
    available = {view["camera"]: view for view in capture["views"]}
    origins, directions, rows = [], [], []
    for camera, pixel in pixels.items():
        if camera not in available:
            raise ValueError("pixel camera not in capture")
        view = available[camera]
        uv = np.asarray(pixel, float)
        h, w = view["rgb"].shape[:2]
        if uv.shape != (2,) or not np.isfinite(uv).all() or not (0 <= uv[0] < w and 0 <= uv[1] < h):
            raise ValueError("pixel outside original image")
        k, t = np.asarray(view["calibration"]["K"]), np.asarray(view["calibration"]["world_from_camera"])
        ray = t[:3, :3] @ np.linalg.solve(k, np.r_[uv, 1.])
        origins.append(t[:3, 3]); directions.append(ray / np.linalg.norm(ray))
        rows.append((k, t, uv))
    origins, directions = np.asarray(origins), np.asarray(directions)
    crossing = max(np.linalg.norm(np.cross(directions[i], directions[j]))
                   for i in range(len(rows)) for j in range(i))
    if crossing < min_crossing_sine:
        raise ValueError("nearly parallel rays: insufficient parallax")
    projectors = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    a = projectors.sum(axis=0)
    if np.linalg.cond(a) > 1e8:
        raise ValueError("ill-conditioned triangulation")
    point = np.linalg.solve(a, np.einsum("nij,nj->i", projectors, origins))
    residual = np.linalg.norm(np.einsum("nij,nj->ni", projectors, point - origins), axis=1)
    reprojection = []
    for k, t, uv in rows:
        camera_point = t[:3, :3].T @ (point - t[:3, 3])
        if camera_point[2] <= 0:
            raise ValueError("triangulated point behind camera")
        projected = k @ camera_point
        reprojection.append(float(np.linalg.norm(projected[:2] / projected[2] - uv)))
    if max(residual) > max_ray_residual_m or max(reprojection) > max_reprojection_px:
        raise ValueError("inconsistent pixel correspondences")
    return {"method": "calibrated_ray_least_squares", "point_world": point.tolist(),
            "frame_id": "env_relative_world", "units": "m", "capture_id": capture["capture_id"],
            "cameras": list(pixels), "max_ray_residual_m": float(max(residual)),
            "max_reprojection_px": max(reprojection), "crossing_sine": float(crossing),
            "correspondence_verified": False, "accuracy": "uncalibrated"}


def fuse_reference(views, reference, *, abs_tolerance_m, rel_tolerance, min_support, mode):
    """Reproject source depths to reference rays; agree before averaging.

    No hole filling, cross-time fusion or object association. Front surfaces
    occluding a reference point are unknown,
    not a vote for its depth. Conflicting visible depths never get averaged.
    """
    ref = views[reference]
    depth = np.asarray(ref["depth"], float)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 20)
    support = np.zeros(depth.shape, np.uint8)
    conflict = np.zeros(depth.shape, bool)
    total, weight = np.where(valid, depth, 0.), valid.astype(float)
    pair_stats = []
    yy, xx = np.indices(depth.shape)
    ref_rays = np.linalg.solve(ref["K"], np.stack([xx.ravel(), yy.ravel(), np.ones(depth.size)]))
    ref_points = ref_rays * np.where(valid, depth, 0).ravel()
    for i, src in enumerate(views):
        if i == reference:
            continue
        src_from_ref = np.linalg.inv(src["world_from_camera"]) @ ref["world_from_camera"]
        projected = src_from_ref[:3, :3] @ ref_points + src_from_ref[:3, 3:4]
        pixels = src["K"] @ projected
        front = projected[2] > 1e-8
        u, v = np.rint(pixels[:2] / np.where(front, pixels[2], 1)).astype(int)
        sh, sw = src["depth"].shape
        inside = front & valid.ravel() & (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
        index = np.flatnonzero(inside)
        d = src["depth"][v[index], u[index]]
        finite = np.isfinite(d) & (d > 0) & (d < 20)
        index, d = index[finite], d[finite]
        expected = projected[2, index]
        tol = abs_tolerance_m + rel_tolerance * expected
        agree = abs(d - expected) <= tol
        # Source sees something nearer: occluded. Something farther: conflict.
        conflict.ravel()[index[d > expected + tol]] = True
        accepted = index[agree]
        # Backproject sampled source points, and check round-trip pixels.
        rays = np.linalg.solve(src["K"], np.stack([u[accepted], v[accepted], np.ones(len(accepted))]))
        source_points = rays * d[agree]
        ref_from_src = np.linalg.inv(src_from_ref)
        back = ref_from_src[:3, :3] @ source_points + ref_from_src[:3, 3:4]
        p = ref["K"] @ back
        reproj = np.linalg.norm(p[:2] / np.maximum(p[2], 1e-8) - np.stack([xx.ravel()[accepted], yy.ravel()[accepted]]), axis=0)
        keep = (back[2] > 0) & (reproj <= 1.)
        accepted, z = accepted[keep], back[2, keep]
        support.ravel()[accepted] += 1
        total.ravel()[accepted] += z
        weight.ravel()[accepted] += 1
        pair_stats.append({"camera": src["camera"], "comparable_pixels": int(len(index)),
                           "agree_pixels": int(len(accepted)),
                           "occluded_pixels": int(np.sum(d < expected - tol)),
                           "conflict_pixels": int(np.sum(d > expected + tol))})
    eligible = valid & (support >= min_support) & ~conflict
    fused = depth.copy()
    if mode == "consistent_only":
        fused[:] = np.nan
        fused[eligible] = total[eligible] / weight[eligible]
    elif mode != "diagnostic":
        raise ValueError("unsupported multiview fusion mode")
    return fused, support, {"mode": mode, "valid_fraction": float(valid.mean()),
            "supported_fraction": float(eligible.sum() / max(1, valid.sum())),
            "conflict_fraction": float((conflict & valid).sum() / max(1, valid.sum())),
            "output_fraction": float((np.isfinite(fused) & (fused > 0)).mean()), "pairs": pair_stats,
            "accuracy": "uncalibrated_consistency_only"}
