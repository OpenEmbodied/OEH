"""fasten_screws: where the held nut is over its bolt, from the holding arm's wrist camera (round 2, experiments/precision/fasten_screws/
round2-plan.md). Observation only: one wrist frame and the arm's measured pose; no truth.

Why: the round-0 truth replay and pre-checks 3-6 show that a release succeeds or fails on a few millimetres of nut-bolt offset, and
the head camera (4.5 mm median for the bolt) plus the arm pose (the nut sits up to 10 mm off the tool axis across the fingers) cannot
resolve that. The wrist camera sees both parts at 0.2-0.5 mm a pixel: the nut in the fingers and, behind it, the bolt on the table.

How: the camera is the simulator's own (X5A.urdf: link ``camera`` on link6; robot_config.yml: d435 template, 640x480, pos [0, 0, 0.001],
ori [0, -80, -90]) so the model below is configuration, not a fit: it reproduces the frames to a pixel. The nut (a hex prism rigid in the
hand, flats on the fingers) and the bolt (hex head + shank standing on the table) are drawn with that camera and matched to the parts'
colour mask: first the nut alone, then the bolt on what the nut does not cover, then both together. The fingers' own area is left
out (they mirror the parts' colour).

Offline check against the round-0 truth replay (analysis/wrist_fit.py, 19 hover frames of 5 episodes, all colours): nut xy median
0.4 mm; bolt xy median about 1 mm on the frame's own row when the bolt is in view.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
FOCAL_PX = WIDTH * 13.0 / 20.955           # d435 template: focal length 13.0, horizontal aperture 20.955 -> 397.04 px
CAMERA_TILT = math.radians(30.0)           # camera_joint pitch 0.3491 rad (20 deg) + the camera's own ori (-80 from the -Z view axis = 10 deg)
CAMERA_POS = np.array([0.0848, 0.0, 0.0509])  # link6 frame: hand_to_camera_mount (0.057, 0, 0) + camera_joint (-0.0275, 0, 0.05) + 1 mm
_FWD = np.array([math.cos(CAMERA_TILT), 0.0, -math.sin(CAMERA_TILT)])
_UP = np.array([math.sin(CAMERA_TILT), 0.0, math.cos(CAMERA_TILT)])
_RIGHT = np.array([0.0, -1.0, 0.0])        # image right is the link's -y

TABLE_Z = 0.765                            # every bolt stands on the table with its origin here
NUT_R, NUT_Z0, NUT_Z1 = 0.02035, -0.0086, 0.0105   # factory_nut metadata.json: corners +-20.3 mm (y), z -8.6..+10.5 mm
BOLT_R_HEAD, BOLT_H, HEAD_H, SHANK_R = 0.0208, 0.0525, 0.0125, 0.013  # factory_bolt metadata.json; head height and shank radius from the frames
NUT_PRIOR = (0.1505, 0.0, 0.0)             # the held nut's centre in the link frame (truth mean; y stays within a millimetre: the fingers centre it)
COLOURS = ("red", "blue", "pink", "yellow", "white")   # asset categories 1, 2, 4, 0, 3
FINGERS = [np.array([(0, 480), (0, 300), (226, 255), (244, 480)], np.int32), np.array([(640, 480), (640, 300), (414, 255), (396, 480)], np.int32)]
MIN_BOLT_PX, MIN_JOINT_IOU = 1500, 0.80    # a reading is "ok" with this much of the bolt in view and this good a match (pre-check 8: a white nut matched 0.84 with a reading 1.4 mm off)
_SHIFT = 4


def _rot(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _hex_prism(r, z0, z1):
    ring = [(r * math.cos(math.pi / 2 + k * math.pi / 3), r * math.sin(math.pi / 2 + k * math.pi / 3)) for k in range(6)]
    return np.array([(x, y, z) for z in (z0, z1) for x, y in ring])


def _cylinder(r, z0, z1, n=24):
    return np.array([(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for z in (z0, z1) for k in range(n)])


_NUT, _HEAD, _SHANK = _hex_prism(NUT_R, NUT_Z0, NUT_Z1), _hex_prism(BOLT_R_HEAD, 0.0, HEAD_H), _cylinder(SHANK_R, HEAD_H, BOLT_H)


def project(points_link):
    """Link-frame points -> pixels (N, 2) and depth along the optical axis (N,)."""
    p = np.asarray(points_link, dtype=float) - CAMERA_POS
    depth = p @ _FWD
    return np.stack([WIDTH / 2 + FOCAL_PX * (p @ _RIGHT) / depth, HEIGHT / 2 - FOCAL_PX * (p @ _UP) / depth], 1), depth


def object_mask(image_rgb, colour):
    """The colour's pixels with holes filled (the nut's bore shows the table through it)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if colour == "red":
        m = ((h <= 4) | (h >= 175)) & ((s > 190) | ((v > 188) & (s > 110))) & (v > 45)
    elif colour == "blue":
        m = (np.abs(h - 120) <= 10) & (s > 80) & (v > 45)
    elif colour == "yellow":
        m = (np.abs(h - 27) <= 5) & (((s > 190) & (v > 60)) | ((v > 185) & (s > 90)))
    elif colour == "pink":
        m = (np.abs(h - 150) <= 14) & (s > 25) & (v > 80)
        # a pink part's lit faces wash out to near-white (pre-check 8: a pink nut far on the table matched 0.61): keep the near-white
        # pixels that touch pink ones
        pale = ((s <= 25) & (v > 170)).astype(np.uint8)
        count, labels = cv2.connectedComponents(pale, connectivity=8)
        touching = np.unique(labels[(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (pale > 0)])
        m = m | np.isin(labels, touching[touching > 0])
    elif colour == "white":
        m = (s < 40) & (v > 150)
    else:
        raise ValueError(f"no colour {colour}")
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, [c for c in contours if cv2.contourArea(c) >= 150], -1, 1, thickness=cv2.FILLED)
    return out


def _valid():
    v = np.ones((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(v, FINGERS, 0)
    return v


_NUT_TURNED = _NUT @ np.array([[math.cos(math.pi / 6), math.sin(math.pi / 6), 0.0], [-math.sin(math.pi / 6), math.cos(math.pi / 6), 0.0], [0.0, 0.0, 1.0]])


def nut_points(centre, turned=False):
    """The held nut in the link frame: its axis on the tool x; flats on the fingers (corners along the link z), or, ``turned``,
    corners on the fingers (a nut gripped across its corners that did not turn onto its flats: pre-check 8)."""
    nut = _NUT_TURNED if turned else _NUT
    return np.stack([centre[0] - nut[:, 2], centre[1] + nut[:, 0], centre[2] + nut[:, 1]], 1)


def _to_link(pos, quat, world):
    return (np.asarray(world, dtype=float) - np.asarray(pos, dtype=float)) @ _rot(quat)


def render(pos, quat, nut_centre, bolt_xy, parts=("nut", "head", "shank"), turned=False):
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    for name in parts:
        if name == "nut":
            pts = nut_points(nut_centre, turned)
        else:
            pts = _to_link(pos, quat, np.array([bolt_xy[0], bolt_xy[1], TABLE_Z]) + (_HEAD if name == "head" else _SHANK))
        uv, depth = project(pts)
        if (depth < 0.02).any():
            continue
        hull = cv2.convexHull(np.round(uv * (1 << _SHIFT)).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=_SHIFT)
    return m


def _iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def _nelder_mead(cost, x0, step, xatol=4e-5, max_iter=400):
    """A plain Nelder-Mead (no scipy on the node's worker environment is assumed)."""
    n = len(x0)
    pts = [np.asarray(x0, dtype=float)] + [np.asarray(x0, dtype=float) + step * np.eye(n)[i] for i in range(n)]
    vals = [cost(p) for p in pts]
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if max(np.abs(p - pts[0]).max() for p in pts[1:]) < xatol:
            break
        centroid = np.mean(pts[:-1], axis=0)
        reflected = centroid + (centroid - pts[-1])
        fr = cost(reflected)
        if fr < vals[0]:
            expanded = centroid + 2.0 * (centroid - pts[-1])
            fe = cost(expanded)
            pts[-1], vals[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = reflected, fr
        else:
            contracted = centroid + 0.5 * (pts[-1] - centroid)
            fc = cost(contracted)
            if fc < vals[-1]:
                pts[-1], vals[-1] = contracted, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [cost(p) for p in pts[1:]]
    best = int(np.argmin(vals))
    return pts[best], float(vals[best])


def read(image_rgb, colour, pos, quat, bolt_prior_xy=None, search_m=0.016):
    """The nut-over-bolt reading from one wrist frame of the holding arm.

    ``pos``/``quat``: the arm's measured link pose with that frame. ``bolt_prior_xy``: a coarse world xy for the bolt (the head camera's
    reading); without it the search starts under the nut. Returns bolt_xy (world), nut_xy (world), offset = nut - bolt (world xy),
    nut_in_hand (link frame), the matches' scores, how much of the bolt was in view, and ``ok``.
    """
    if colour not in COLOURS:
        raise ValueError(f"no colour {colour}")
    pos, quat = np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)
    mask, valid = object_mask(image_rgb, colour), _valid()
    best = None
    for turned in (False, True):   # flats on the fingers, or corners: the better match of the two is the reading
        out = _read_with(mask, valid, pos, quat, bolt_prior_xy, search_m, turned)
        if best is None or out["joint_iou"] > best["joint_iou"]:
            best = out
    return best


def _read_with(mask, valid, pos, quat, bolt_prior_xy, search_m, turned):

    def nut_cost(p):
        r = render(pos, quat, (p[0], NUT_PRIOR[1], p[1]), None, parts=("nut",), turned=turned)
        rows = np.nonzero(r.any(1))[0]
        if len(rows) == 0:
            return 1.0
        band = np.zeros_like(r)
        band[int(rows[0] + 0.5 * (rows[-1] - rows[0])):min(HEIGHT - 1, rows[-1] + 30)] = 1
        band &= valid
        return 1.0 - _iou(mask & band, r & band)

    start = min(((nut_cost((NUT_PRIOR[0] + dx, z)), (NUT_PRIOR[0] + dx, z)) for dx in (-0.004, 0.0, 0.004)
                 for z in np.arange(-0.012, 0.0161, 0.004)), key=lambda t: t[0])[1]
    nut_x, nut_fit = _nelder_mead(nut_cost, start, 0.002)
    nut_c = (float(nut_x[0]), NUT_PRIOR[1], float(nut_x[1]))
    nut_world = pos + _rot(quat) @ np.array(nut_c)
    prior = nut_world[:2] if bolt_prior_xy is None else np.asarray(bolt_prior_xy, dtype=float)[:2]
    reach = search_m if bolt_prior_xy is not None else max(search_m, 0.024)

    def free_of(centre):
        return ((1 - cv2.dilate(render(pos, quat, centre, None, parts=("nut",), turned=turned), np.ones((5, 5), np.uint8))) & valid).astype(np.uint8)

    free = free_of(nut_c)

    def bolt_cost(p):
        return 1.0 - _iou(mask & free, render(pos, quat, nut_c, p, parts=("head", "shank")) & free)

    grid = min(((bolt_cost((prior[0] + dx, prior[1] + dy)), (prior[0] + dx, prior[1] + dy))
                for dx in np.arange(-reach, reach + 1e-9, 0.004) for dy in np.arange(-reach, reach + 1e-9, 0.004)), key=lambda t: t[0])[1]
    bolt_x, bolt_fit = _nelder_mead(bolt_cost, grid, 0.002)

    def joint_cost(p):
        return 1.0 - _iou(mask & valid, render(pos, quat, (p[0], NUT_PRIOR[1], p[1]), (p[2], p[3]), turned=turned) & valid)

    x0 = np.array([nut_c[0], nut_c[2], bolt_x[0], bolt_x[1]])
    joint_x, joint_fit = _nelder_mead(joint_cost, x0, 0.0015, xatol=3e-5, max_iter=600)
    for step in (0.0008, -0.0005):  # restarts: the match is piecewise flat (pixels), one simplex can stall a pixel short
        joint_x, joint_fit = _nelder_mead(joint_cost, joint_x, step, xatol=2e-5, max_iter=400)
    if joint_fit < joint_cost(x0):
        nut_c, bolt_xy = (float(joint_x[0]), NUT_PRIOR[1], float(joint_x[1])), np.array(joint_x[2:])
    else:
        bolt_xy, joint_fit = np.array(bolt_x), joint_cost(x0)
    nut_world = pos + _rot(quat) @ np.array(nut_c)
    visible = int(np.count_nonzero(render(pos, quat, nut_c, bolt_xy, parts=("head", "shank")) & free_of(nut_c)))
    joint_iou = 1.0 - float(joint_fit)
    return {"bolt_xy": [float(v) for v in bolt_xy], "nut_xy": [float(v) for v in nut_world[:2]], "offset": [float(v) for v in nut_world[:2] - bolt_xy],
            "nut_in_hand": [float(v) for v in nut_c], "nut_iou": round(1.0 - float(nut_fit), 3), "bolt_iou": round(1.0 - float(bolt_fit), 3),
            "joint_iou": round(joint_iou, 3), "bolt_visible_px": visible, "turned": bool(turned), "ok": bool(visible >= MIN_BOLT_PX and joint_iou >= MIN_JOINT_IOU)}


NUT_REST_Z = 0.7736   # an upright nut lying on the table: its origin (8.6 mm over the table top at 0.765)


def _table_nut_mask(pos, quat, xy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    world = np.stack([xy[0] + c * _NUT[:, 0] - s * _NUT[:, 1], xy[1] + s * _NUT[:, 0] + c * _NUT[:, 1], NUT_REST_Z + _NUT[:, 2]], 1)
    uv, depth = project(_to_link(pos, quat, world))
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    if (depth < 0.02).any():
        return m
    hull = cv2.convexHull(np.round(uv * (1 << _SHIFT)).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=_SHIFT)
    return m


def read_table_nut(image_rgb, colour, pos, quat, prior_xy, search_m=0.02):
    """Where a nut lying on the table is, from the wrist camera of a hand hovering over it (the pick's reading).

    ``prior_xy``: a coarse world xy (the head camera's). The colour blob nearest to where the prior falls in the frame is matched
    with the nut's hex prism drawn on the table (xy and yaw). Returns nut_xy, yaw_deg (0..60), iou, the blob's area and ``ok``
    (the blob is whole: off the frame's border and matched well)."""
    if colour not in COLOURS:
        raise ValueError(f"no colour {colour}")
    pos, quat, prior = np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), np.asarray(prior_xy, dtype=float)[:2]
    mask = object_mask(image_rgb, colour)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return {"ok": False, "nut_xy": None, "note": "no blob of the colour in the wrist frame"}
    uv, _ = project(_to_link(pos, quat, [[prior[0], prior[1], NUT_REST_Z]]))
    best = min(range(1, count), key=lambda i: float(np.hypot(*(centroids[i] - uv[0]))))
    blob = (labels == best).astype(np.uint8)
    x, y, w, h, area = (int(v) for v in stats[best])
    border = x <= 1 or y <= 1 or x + w >= WIDTH - 1 or y + h >= HEIGHT - 1

    def cost(p):
        return 1.0 - _iou(blob, _table_nut_mask(pos, quat, p[:2], p[2]))

    start = min(((cost((prior[0] + dx, prior[1] + dy, yaw)), (prior[0] + dx, prior[1] + dy, yaw))
                 for dx in np.arange(-search_m, search_m + 1e-9, 0.005) for dy in np.arange(-search_m, search_m + 1e-9, 0.005)
                 for yaw in (0.0, math.radians(30.0))), key=lambda t: t[0])[1]
    fit, value = np.asarray(start, dtype=float), None
    for step in (np.array([0.002, 0.002, 0.15]), np.array([0.0008, 0.0008, 0.06]), np.array([-0.0005, -0.0005, -0.03])):
        fit, value = _scaled_nm(cost, fit, step)
    iou = 1.0 - float(value)
    return {"ok": bool(not border and iou >= 0.7 and area >= 800), "nut_xy": [float(fit[0]), float(fit[1])], "yaw_deg": float(math.degrees(fit[2]) % 60.0),
            "iou": round(iou, 3), "area_px": area, "border": bool(border)}


def _scaled_nm(cost, x0, steps):
    """Nelder-Mead with a step per parameter (metres and radians differ by two orders)."""
    scale = np.abs(np.asarray(steps, dtype=float))
    sign = np.sign(np.asarray(steps, dtype=float))
    out, value = _nelder_mead(lambda u: cost(np.asarray(x0, dtype=float) + u * scale * sign), np.zeros(len(x0)), 1.0, xatol=0.02, max_iter=300)
    return np.asarray(x0, dtype=float) + out * scale * sign, value
