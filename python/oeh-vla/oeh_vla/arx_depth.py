"""Depth back-projection for the ARX X5 perception queries. Pure functions, no I/O.

Ported from the RPent robot extension (``rpent_robot/robodojo/tools.py``), which is the
implementation the organize_table successes were measured with. Everything here is a
pure function over numpy arrays and plain mappings: nothing reads a file, opens a
socket, or touches the simulator. The capability bodies in :mod:`oeh_vla.arx_query`
supply the artifacts and turn the results into wire dicts.

Two conventions are load-bearing and neither is guessable from the data:

* **Metric z-depth, not range.** ``depth[r, c]`` is the distance to the image *plane*,
  which is what Isaac's ``distance_to_image_plane`` annotator produces. Treating it as
  a ray length would bend the table.
* **GL/USD camera frame is the default** (``+x`` right, ``+y`` up, looking down ``-z``),
  because that is what the USD cameras in the paper's Isaac scene use. The OpenCV
  frame (``+y`` down, looking down ``+z``) is supported for completeness, and picking
  the wrong one puts every point on the far side of the camera — a failure that looks
  like a plausible point cloud, which is why ``test_arx_query`` pins both.

Every number that leaves this module is a plain Python ``float``/``int``: a numpy
scalar would fail ``oeh_vla.contracts.finite``'s exact type check and would not
serialise with ``allow_nan=False`` (CONTRACT section 7.8).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

#: The three planner-visible views and the observation camera each one reads.
VIEWS = ("head", "left_wrist", "right_wrist")
CAMERA_OF_VIEW = {"head": "cam_high", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}

#: Depth outside this window is sensor noise or the skybox, never a surface.
MIN_VALID_DEPTH_M = 0.01
MAX_VALID_DEPTH_M = 5.0

#: Metres are reported to 0.1 mm. The solver's own step bound is 2 cm, so more digits
#: would be false precision, and fewer would quantise a 5 cm keep-out check.
ROUND_M = 4


def tool_error(code: str, message: str, **details: Any) -> dict[str, Any]:
    """The one error envelope every perception capability answers with.

    A refusal is a *result*, not an exception: the brain has to be able to read the
    code and choose a different pixel, view or step, and an exception out of a
    capability body would come back as ``act/result{ok: false}`` with a repr instead.
    """
    return {"success": False, "error": {"code": str(code), "message": str(message), **details}}


def world_from_depth(
    depth: Any, camera_meta: Mapping[str, Any], convention: str = "gl"
) -> np.ndarray | None:
    """Back-project metric z-depth ``[H, W]`` into the environment frame.

    Returns ``float32 [H, W, 3]`` with ``NaN`` wherever the depth is outside the
    validity window, or ``None`` when the calibration cannot be used at all. ``None``
    is deliberately distinct from an all-``NaN`` array: the first is "this view has no
    usable intrinsics/extrinsics" (``no_calibration``), the second is "this region has
    no surface" (``no_valid_world_points``), and a brain acts differently on each.

    ``np.allclose(K, eye(3))`` is the identity-matrix placeholder some recorders write
    when calibration is missing. Accepting it would back-project with ``fx = fy = 1``
    and produce a point cloud that is confidently wrong, so it is refused.
    """
    try:
        K = np.asarray(camera_meta.get("intrinsic_matrix"), float)
        T = np.asarray(camera_meta.get("cam2world"), float)
        depth = np.asarray(depth, np.float64)
    except (TypeError, ValueError):
        return None
    if K.shape != (3, 3) or T.shape != (4, 4) or depth.ndim != 2:
        return None
    if not np.isfinite(K).all() or not np.isfinite(T).all():
        return None
    if np.allclose(K, np.eye(3)):
        return None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fx <= 0 or fy <= 0:
        return None
    h, w = depth.shape
    if camera_meta.get("height") not in (None, h) or camera_meta.get("width") not in (None, w):
        return None
    rows, cols = np.mgrid[0:h, 0:w]
    x = (cols - cx) * depth / fx
    y = (rows - cy) * depth / fy
    if convention == "gl":  # USD/Isaac camera: +x right, +y up, looks down -z
        cam = np.stack([x, -y, -depth], axis=-1)
    else:  # OpenCV: +x right, +y down, looks down +z
        cam = np.stack([x, y, depth], axis=-1)
    world = cam @ T[:3, :3].T + T[:3, 3]
    valid = np.isfinite(depth) & (depth > MIN_VALID_DEPTH_M) & (depth < MAX_VALID_DEPTH_M)
    world[~valid] = np.nan
    return world.astype(np.float32)


def preview_to_full(
    view_specs: Mapping[str, Any] | None, view: str, pixel: Sequence[int]
) -> tuple[int, int]:
    """Map a ``[row, col]`` of the PREVIEW image the brain saw to full resolution.

    The brain only ever sees the downscaled preview, so every pixel it names is in
    preview coordinates; the depth buffer is full resolution. Endpoints map to
    endpoints (``0 -> 0`` and ``preview - 1 -> full - 1``), so a click on the last row
    of the preview does not fall one pixel short of the image edge.
    """
    spec = (view_specs or {}).get(view) or {}
    full = spec.get("image_shape")
    preview = spec.get("preview_shape") or full
    row, col = int(pixel[0]), int(pixel[1])
    if not full or not preview:
        return row, col
    return (
        int(round(row * (int(full[0]) - 1) / max(1, int(preview[0]) - 1))),
        int(round(col * (int(full[1]) - 1) / max(1, int(preview[1]) - 1))),
    )


def sample_points(
    world: np.ndarray, pixels_full: Sequence[Sequence[int]], radius: int
) -> list[dict[str, Any]]:
    """Median environment-frame xyz in a ``radius`` neighbourhood of each full pixel.

    The median, not the mean: a neighbourhood straddling an object edge contains
    points from two surfaces metres apart, and a mean of those is a point in mid-air.
    Neighbourhoods that contain no finite point come back ``valid: False`` rather than
    ``NaN``, so the brain can tell "no surface here" from "surface at NaN".
    """
    h, w = world.shape[:2]
    radius = int(radius)
    samples: list[dict[str, Any]] = []
    for pixel in pixels_full:
        fr, fc = int(pixel[0]), int(pixel[1])
        region = world[
            max(0, fr - radius) : min(h, fr + radius + 1),
            max(0, fc - radius) : min(w, fc + radius + 1),
        ].reshape(-1, 3)
        finite = np.isfinite(region).all(axis=1)
        if not finite.any():
            samples.append({"pixel": [fr, fc], "valid": False})
            continue
        xyz = np.nanmedian(region[finite], axis=0)
        samples.append(
            {
                "pixel": [fr, fc],
                "valid": True,
                "xyz": [round(float(v), ROUND_M) for v in xyz],
                "valid_points": int(finite.sum()),
            }
        )
    return samples


def map_region(
    world: np.ndarray, bbox_full: Sequence[int], max_points: int
) -> dict[str, Any]:
    """Statistics of the surface inside an inclusive full-resolution bbox.

    ``top_surface_median`` is the median of the highest-z **5 %** of the finite points,
    not of all of them: placing an object on a shelf means reading the shelf's top
    face, and a bbox drawn around a shelf is mostly the floor and the object's sides.
    The whole-region median answers "what is mostly in this box", which is the wrong
    question for a placement height.

    Returns the ``no_valid_world_points`` envelope when the bbox holds no finite point.
    """
    fr0, fc0, fr1, fc1 = (int(v) for v in bbox_full)
    region = world[fr0 : fr1 + 1, fc0 : fc1 + 1].reshape(-1, 3)
    finite = region[np.isfinite(region).all(axis=1)]
    if not len(finite):
        return tool_error(
            "no_valid_world_points", "no finite xyz inside the bbox", bbox=[fr0, fc0, fr1, fc1]
        )
    limit = max(1, min(int(max_points), 512))
    idx = np.linspace(0, len(finite) - 1, min(limit, len(finite))).astype(int)
    top = finite[np.argsort(-finite[:, 2])[: max(1, len(finite) // 20)]]
    return {
        "valid_points": int(len(finite)),
        "xyz_min": [round(float(v), ROUND_M) for v in finite.min(axis=0)],
        "xyz_max": [round(float(v), ROUND_M) for v in finite.max(axis=0)],
        "xyz_median": [round(float(v), ROUND_M) for v in np.median(finite, axis=0)],
        "top_surface_median": [round(float(v), ROUND_M) for v in np.median(top, axis=0)],
        "points": [[round(float(v), ROUND_M) for v in finite[i]] for i in idx],
    }
