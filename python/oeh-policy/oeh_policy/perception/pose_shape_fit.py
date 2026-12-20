"""Shapes known to the millimetre, read from colour alone: the T and its pad as outlines fitted to a colour mask in one camera, the box from its near wall's bottom edge.

The idea of a tight colour mask and a known outline came from reading PyRUA-RSI (XPolicyLab PR #213, Apache-2.0); this is not its program. The T's and pad's colours are learned at the
program's first look (pose_provider's model), not fixed thresholds. The box still uses that PR's cardboard thresholds and search constants: the pack line has not been through this yet.
experiments/review-ladder/perception/README.md sorts what here carries over to other objects.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import pose_geometry as geo

T_TOP = geo.TABLE_Z + 0.015
T_OUTLINE = np.array(((-0.04, -0.03), (-0.02, -0.03), (-0.02, -0.01), (0.04, -0.01), (0.04, 0.01), (-0.02, 0.01), (-0.02, 0.03), (-0.04, 0.03)))  # crossbar at -x; the origin is the middle of the bounding box
PAD_OUTLINE = np.array(((-0.042, -0.034), (-0.022, -0.034), (-0.022, -0.01), (0.042, -0.01), (0.042, 0.01), (-0.022, 0.01), (-0.022, 0.034), (-0.042, 0.034)))
T_MIDDLE_X, PAD_MIDDLE_X = -0.010, -0.0116  # area centroid along local x
COARSE, FINE = ((0.004, 7.5, 2, 1),), ((0.002, 2.5, 2, 2), (0.001, 1.0, 1, 2), (0.0005, 0.4, 1, 1))  # (step m, step deg, steps each way m, steps each way deg)
WALL_TO_CENTRE, WALL_SPAN = 0.081, (0.17, 0.215)  # box asset: the bottom edge of a long wall to the centre, along the box's short side; that wall's length
BOX_PIXELS = (7000, 26000)
# box_two_ways (pack, 2026-11-03, v4 of the pose points): the near wall was a short one (colour span 0.16 m, read as a long wall half hidden;
# the cut's span 0.19 m, read as a long wall) and the box came out turned by 90 degrees 1.4-14 cm off. With BOX_TWO_WAYS the near wall is
# tried both ways, long and short, and the box prism that covers the box's pixels better stands. The locate service's --box-two-ways sets it.
BOX_TWO_WAYS = False
# pack (2026-11-03, v2 of the pose points: a box turned about 45 degrees has no near wall within the line search's 31 degrees and read 40 degrees
# and 13 cm off from SAM's template fit): with BOX_DIAGONAL, a colour or cut region with no sane near wall gets the box prism laid on it by search.
BOX_DIAGONAL = False
BOX_FIT_INLIER_M, BOX_FIT_MIN_POINTS, BOX_FIT_MIN_SHARE = 0.006, 80, 0.65  # 15 recorded frames: right fits 112-123 points, 0.66-0.83; wrong ones (an arm over the box) 53-67, 0.53-0.61
BOX_HALF_LONG, BOX_HALF_SHORT, BOX_HEIGHT = 0.0975, 0.085, 0.184  # the floor's half sides (rescue_skills YGO_BOX_BOTTOM) and the rim
T_TOLERANCE_GROW = 1.5  # g0-g2 x l0: 1.0 lost the edge (IoU 0.67, 12 mm), 2.0 took in the table
T_SPREAD_MARGIN, T_TOLERANCE_MOST = 1.15, 45.0  # past that, as far as the T's own pixels reach


def _on_table(view, rows, cols, z) -> np.ndarray:
    """(x, y) on the plane at z of pixels' middles."""
    rows, cols = np.asarray(rows, dtype=float) + 0.5, np.asarray(cols, dtype=float) + 0.5
    local = np.stack(((cols - view.cx) / view.focal, -(rows - view.cy) / view.focal, -np.ones(len(rows))), axis=1)
    rays = local @ view.rot.T
    return view.pos[:2] + rays[:, :2] * ((z - view.pos[2]) / rays[:, 2])[:, None]


def _place(outline, x, y, deg) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.stack((x + c * outline[:, 0] - s * outline[:, 1], y + s * outline[:, 0] + c * outline[:, 1]), axis=1)


def _cover(view, outline, pose, heights, window, supersample) -> np.ndarray:
    """Share of each window pixel inside the prism with this outline at this pose, between these heights."""
    r0, r1, c0, c1 = window
    canvas = np.zeros(((r1 - r0) * supersample, (c1 - c0) * supersample), dtype=np.uint8)
    xy = _place(outline, *pose)
    rings = []
    for z in heights:
        rows, cols, _ = view.project(np.c_[xy, np.full(len(xy), z)])
        ring = np.stack(((cols - c0) * supersample - 0.5, (rows - r0) * supersample - 0.5), axis=1)
        rings.append(ring)
        cv2.fillPoly(canvas, [np.round(ring * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    if len(rings) > 1:
        a, b = rings[0], rings[-1]
        for i in range(len(a)):
            j = (i + 1) % len(a)
            cv2.fillPoly(canvas, [np.round(np.array((a[i], a[j], b[j], b[i])) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return canvas.reshape(r1 - r0, supersample, c1 - c0, supersample).mean(axis=(1, 3))


def _solidity(mask) -> float:
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None or len(points) < 5:
        return 0.0
    hull = cv2.convexHull(points)
    return float(mask.sum()) / max(cv2.contourArea(hull) + 0.5 * cv2.arcLength(hull, True) + 1.0, 1.0)


def _parts(mask, min_px):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [labels == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]


def _search(view, outline, heights, seen, known, window, supersample, starts, stages):
    def iou(pose):
        cover = _cover(view, outline, pose, heights, window, supersample)
        return float((cover * seen * known).sum()) / max(float((np.maximum(cover, seen) * known).sum()), 1e-6)

    best = None
    for start in starts:
        x0, y0, deg0 = start
        current = None
        for step_m, step_deg, n_m, n_deg in stages:
            tries = [(iou((x0 + dx, y0 + dy, deg)), x0 + dx, y0 + dy, deg)
                     for deg in deg0 + step_deg * np.arange(-n_deg, n_deg + 1)
                     for dx in step_m * np.arange(-n_m, n_m + 1)
                     for dy in step_m * np.arange(-n_m, n_m + 1)]
            current = max(tries)
            x0, y0, deg0 = current[1:]
        if best is None or current[0] > best[0]:
            best = current
    return best


def _visible(view, outline, pose, heights, known) -> float:
    """The share of the outline's whole silhouette not hidden: the mask's window would miss what is hidden beyond it."""
    whole = _cover(view, outline, pose, heights, (0, view.shape[0], 0, view.shape[1]), 1)
    return round(float((whole * known).sum()) / max(float(whole.sum()), 1e-6), 3)


def fit_outline(view, regions, known, outline, heights, plane_z, middle_x, near=None, max_m=0.08) -> dict | None:
    """The best pose of a known outline over these candidate regions in one camera, with the best the other way round.
    ``known``: pixels not hidden by the robot. ``visible``: the share of the fitted outline among them."""
    out = None
    for region in regions:
        rows, cols = np.nonzero(region)
        if not len(rows):
            continue
        xy = _on_table(view, rows, cols, plane_z)
        middle = xy.mean(axis=0)
        if near is not None and float(np.linalg.norm(middle - np.asarray(near)[:2])) > max_m:
            continue
        extent = xy.max(axis=0) - xy.min(axis=0)
        if extent.max() > 0.16 or extent.max() < 0.035 or not 0.4 < _solidity(region) < 0.9:
            continue
        pad = max(6, int(0.15 * max(np.ptp(rows), np.ptp(cols))))
        window = (max(rows.min() - pad, 0), min(rows.max() + pad + 1, view.shape[0]), max(cols.min() - pad, 0), min(cols.max() + pad + 1, view.shape[1]))
        r0, r1, c0, c1 = window
        seen, here = region[r0:r1, c0:c1].astype(float), known[r0:r1, c0:c1].astype(float)
        supersample = 4 if (r1 - r0) * (c1 - c0) < 9000 else 2
        starts = []
        for deg in range(0, 360, 15):
            u = np.array((math.cos(math.radians(deg)), math.sin(math.radians(deg))))
            starts.append((middle[0] - middle_x * u[0], middle[1] - middle_x * u[1], float(deg)))
        coarse = sorted((_search(view, outline, heights, seen, here, window, supersample, [s], COARSE) for s in starts), reverse=True)
        best = _search(view, outline, heights, seen, here, window, supersample, [c[1:] for c in coarse[:3]], FINE)
        other = max((c for c in coarse if abs(geo.wrap(c[3] - best[3])) > 120.0), default=None)
        model = _cover(view, outline, best[1:], heights, window, supersample)
        model_px = float(model.sum())
        ratio = float(region.sum()) / max(model_px, 1.0)
        if not 0.45 < ratio < 1.8:
            continue
        if out is None or best[0] > out["iou"]:
            out = dict(iou=best[0], x=best[1], y=best[2], deg=geo.wrap(best[3]), other=None if other is None else dict(iou=other[0], x=other[1], y=other[2], deg=geo.wrap(other[3])), px=int(region.sum()), ratio=round(ratio, 2), visible=_visible(view, outline, best[1:], heights, known))
    return out


# ---------------------------------------------------------------------------------------------- colours

def dark_robot(image) -> np.ndarray:
    """The arms' black parts: neither object nor table."""
    im = image.astype(np.int16)
    return (im.mean(axis=2) < 40) & ((im.max(axis=2) - im.min(axis=2)) < 30)


def learned_regions(image, model, hide, min_px=25, max_px=40000) -> list:
    """Parts of the image in a colour learned at a first look: (Lab median, tolerance, whether lightness counts[, what lay around it, which a pixel must be further from])."""
    here, tolerance, use_l = model[:3]
    lab = cv2.cvtColor(np.ascontiguousarray(image).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    far = lambda colour: np.linalg.norm(lab - colour if use_l else (lab - colour)[..., 1:], axis=-1)
    to_here = far(here)
    hit = (to_here < tolerance) & ~hide
    if len(model) > 3:
        hit &= to_here < far(model[3])
    return [part for part in _parts(hit, min_px) if part.sum() <= max_px]


def t_model(model, lab, mask, ring) -> tuple:
    """A first look's model, fit for an outline. The T's top catches the light differently from place to place while its sides stay put: a median on a pale top leaves the sides outside
    the model's tolerance, which was set for a track, and the outline then fits the top alone, about 3 mm off by parallax. The sides lie away from the table, so the radius can grow as
    far as the T's own pixels reach if a pixel must also be nearer the T than the table around it."""
    here, tolerance, use_l = model
    axes = slice(0, 3) if use_l else slice(1, 3)
    spread = np.percentile(np.linalg.norm((lab[mask] - here)[:, axes], axis=-1), 90)
    return here, float(max(tolerance * T_TOLERANCE_GROW, min(spread * T_SPREAD_MARGIN, T_TOLERANCE_MOST))), use_l, np.median(lab[ring], axis=0)


def read_t(view, image, model, near=None) -> dict | None:
    """``model`` from ``t_model``."""
    hide = dark_robot(image)
    return fit_outline(view, sorted(learned_regions(image, model, hide), key=lambda r: -r.sum())[:8], ~hide, T_OUTLINE, (geo.TABLE_Z, T_TOP), T_TOP - 0.004, T_MIDDLE_X, near=near)


def read_pad(view, image, model, t=None) -> dict | None:
    hide = dark_robot(image)
    if t is not None:
        hide = hide | t_silhouette(view, t)
    regions = [r for r in learned_regions(image, model, hide, 60, 6000) if _pad_on_table(view, r)]
    return fit_outline(view, sorted(regions, key=lambda r: -r.sum())[:8], ~hide, PAD_OUTLINE, (geo.TABLE_Z,), geo.TABLE_Z, PAD_MIDDLE_X)


def t_silhouette(view, t, shape=geo.SHAPE, grow=7) -> np.ndarray:
    cover = _cover(view, T_OUTLINE, (t["x"], t["y"], t["deg"]), (geo.TABLE_Z, T_TOP), (0, shape[0], 0, shape[1]), 1)
    return cv2.dilate((cover > 0.0).astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)


def _pad_on_table(view, region) -> bool:
    rows, cols = np.nonzero(region)
    x, y = _on_table(view, rows, cols, geo.TABLE_Z).mean(axis=0)
    return bool(-0.55 < x < 0.55 and -0.33 < y < -0.03)


# ---------------------------------------------------------------------------------------------- the box

def box_colour(image) -> np.ndarray:
    im = image.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 80) & (g * 100 > 66 * r) & (g - b > 25) & (r - g < 70) & (r - g > 5)


def _lowest_points(part, view):
    cols = np.nonzero(part.any(axis=0))[0]
    if len(cols) < 20:
        return None
    low = np.array([np.nonzero(part[:, c])[0].max() for c in cols])
    points = _on_table(view, low, cols, geo.TABLE_Z)
    return points[np.argsort(points[:, 0])]


def _near_wall(points, min_span) -> dict | None:
    """The near wall's bottom edge: of the long lines through the lowest points, the one closest to the robot (the flap's lower edge is the other long one)."""
    if points is None or len(points) < 20:
        return None
    rng = np.random.default_rng(0)
    lines = []
    for _ in range(400):
        i, j = rng.choice(len(points), 2, replace=False)
        if abs(points[j, 0] - points[i, 0]) < 0.03:
            continue
        a = (points[j, 1] - points[i, 1]) / (points[j, 0] - points[i, 0])
        if abs(a) > 0.6:
            continue
        b = points[i, 1] - a * points[i, 0]
        xs = points[np.abs(points[:, 1] - (a * points[:, 0] + b)) / math.sqrt(1 + a * a) < 0.004, 0]
        if len(xs) < 10:
            continue
        cut = np.nonzero(np.diff(xs) > 0.015)[0]
        starts, ends = np.r_[0, cut + 1], np.r_[cut, len(xs) - 1]
        k = int(np.argmax(xs[ends] - xs[starts]))
        lines.append((float(xs[ends[k]] - xs[starts[k]]), a, b, float(xs[starts[k]]), float(xs[ends[k]])))
    pool = [t for t in lines if WALL_SPAN[0] <= t[0] <= WALL_SPAN[1]] or [t for t in lines if min_span <= t[0] < WALL_SPAN[0]]
    if not pool:
        return None
    middle_y = lambda t: t[1] * 0.5 * (t[3] + t[4]) + t[2]
    lowest = min(middle_y(t) for t in pool)
    span, a, b, x0, x1 = max((t for t in pool if middle_y(t) < lowest + 0.01), key=lambda t: t[0])
    on = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (np.abs(points[:, 1] - (a * points[:, 0] + b)) < 0.004)
    if on.sum() >= 10:
        a, b = np.linalg.lstsq(np.c_[points[on, 0], np.ones(on.sum())], points[on, 1], rcond=None)[0]
    along = math.degrees(math.atan(a))
    u = np.array((math.cos(math.radians(along)), math.sin(math.radians(along))))
    normal = np.array((-u[1], u[0]))
    p0, p1 = np.array((x0, a * x0 + b)), np.array((x1, a * x1 + b))
    span = float(np.linalg.norm(p1 - p0))
    if span < WALL_SPAN[0]:  # an arm hides one end: the end away from the arm on the box's side stays
        middle = p0 + 0.0965 * u if 0.5 * (x0 + x1) > 0 else p1 - 0.0965 * u
    else:
        middle = 0.5 * (p0 + p1)
    centre = middle + WALL_TO_CENTRE * normal
    short = 0.5 * (p0 + p1) + BOX_HALF_LONG * normal  # the other way: the near wall a short one, whole
    return dict(x=float(centre[0]), y=float(centre[1]), along_deg=along, span=span, short_x=float(short[0]), short_y=float(short[1]))


def _box_iou(view, region, x, y, deg, long_along):
    """How well the box prism at (x, y) with its long side along ``deg`` (or across it) covers ``region``, the box's pixels."""
    rows, cols = np.nonzero(region)
    if len(rows) == 0:
        return 0.0
    r0, r1 = max(0, rows.min() - 30), min(geo.SHAPE[0], rows.max() + 31)
    c0, c1 = max(0, cols.min() - 30), min(geo.SHAPE[1], cols.max() + 31)
    a, b = (BOX_HALF_LONG, BOX_HALF_SHORT) if long_along else (BOX_HALF_SHORT, BOX_HALF_LONG)
    outline = np.array(((-a, -b), (a, -b), (a, b), (-a, b)))
    drawn = _cover(view, outline, (x, y, deg), (geo.TABLE_Z, geo.TABLE_Z + BOX_HEIGHT), (r0, r1, c0, c1), 1) > 0.5
    seen = region[r0:r1, c0:c1]
    union = (drawn | seen).sum()
    return float((drawn & seen).sum()) / float(union) if union else 0.0


def _two_ways(view, region, found):
    """found as it is (near wall long) or turned (near wall short), whichever box covers ``region`` better; the scores kept."""
    if not BOX_TWO_WAYS or found is None or region is None:
        return found
    long_iou = _box_iou(view, region, found["x"], found["y"], found["along_deg"], True)
    short_iou = _box_iou(view, region, found["short_x"], found["short_y"], found["along_deg"], False)
    out = dict(found, long_iou=round(long_iou, 3), short_iou=round(short_iou, 3))
    if short_iou > long_iou:
        along = found["along_deg"] + 90.0 if found["along_deg"] < 0 else found["along_deg"] - 90.0
        out.update(x=found["short_x"], y=found["short_y"], along_deg=along, turned=True)
    return out


def _fit_prism(view, region) -> dict | None:
    """The box's footprint (centre, long side's direction) whose camera-facing sides pass through the most of ``region``'s lowest points
    (where the walls meet the table; flaps, the dark inside and an arm's top edge stay off them): every 3 degrees and 1 cm, then every
    0.5 degree and 2 mm about the best. None with fewer than BOX_FIT_MIN_POINTS inliers or under half the points."""
    points = _lowest_points(region, view)
    if points is None:
        return None
    cam = np.array(geo.HEAD_POSITION[:2])
    a, b = BOX_HALF_LONG, WALL_TO_CENTRE
    corners = np.array(((-a, -b), (a, -b), (a, b), (-a, b)))
    normals = np.array(((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)))

    def score(x, y, deg):
        c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        rot = np.array(((c, -s_), (s_, c)))
        world = corners @ rot.T + (x, y)
        best = np.full(len(points), np.inf)
        for k in range(4):
            p0, p1, n = world[k], world[(k + 1) % 4], rot @ normals[k]
            if n @ (0.5 * (p0 + p1) - cam) >= 0.0:
                continue  # a far side: the camera does not see where it meets the table
            d = p1 - p0
            t = np.clip(((points - p0) @ d) / (d @ d), 0.0, 1.0)
            best = np.minimum(best, np.linalg.norm(points - (p0 + t[:, None] * d), axis=1))
        inside = best < BOX_FIT_INLIER_M
        return int(inside.sum()), -float(best[inside].mean()) if inside.any() else 0.0

    mx, my = np.median(points, axis=0)
    top = (-1, 0.0, mx, my, 0.0)
    for deg in np.arange(0.0, 180.0, 3.0):
        for x in np.arange(mx - 0.1, mx + 0.1001, 0.01):
            for y in np.arange(my - 0.02, my + 0.1601, 0.01):
                n, m = score(x, y, deg)
                if (n, m) > top[:2]:
                    top = (n, m, float(x), float(y), float(deg))
    _, _, x0, y0, d0 = top
    for deg in np.arange(d0 - 3.0, d0 + 3.01, 0.5):
        for x in np.arange(x0 - 0.01, x0 + 0.0101, 0.002):
            for y in np.arange(y0 - 0.01, y0 + 0.0101, 0.002):
                n, m = score(x, y, deg)
                if (n, m) > top[:2]:
                    top = (n, m, float(x), float(y), float(deg))
    n, m, x, y, deg = top
    if n < BOX_FIT_MIN_POINTS or n < BOX_FIT_MIN_SHARE * len(points):
        return None
    # the footprint's sides differ by 3 cm: which one is long is settled as BOX_TWO_WAYS does, by the prism laid on the pixels both ways
    long_iou, short_iou = _box_iou(view, region, x, y, deg, True), _box_iou(view, region, x, y, deg + 90.0, True)
    turned = short_iou > long_iou
    along = ((deg + 90.0 if turned else deg) + 90.0) % 180.0 - 90.0
    return dict(x=x, y=y, along_deg=along, span=2.0 * BOX_HALF_LONG, fit_points=n, fit_of=int(len(points)), fit_mm=round(-1000.0 * m, 2), fitted=True,
                long_iou=round(long_iou, 3), short_iou=round(short_iou, 3), turned=turned)


def _near_blobs(labels, stats, centres, keep):
    """The colour blob ``keep`` with the others of some size close to it: an arm across the box cuts it in pieces."""
    out = labels == keep
    for i in range(1, len(stats)):
        if i != keep and stats[i, cv2.CC_STAT_AREA] >= 150 and math.dist(centres[i], centres[keep]) < 150.0:
            out |= labels == i
    return out


def read_box(view, image, sam_mask=None) -> dict | None:
    """The head camera's view of the box, both arms out of its near wall's way. ``sam_mask`` picks among colour blobs and bounds the cut when colour finds none.
    The near wall is taken to be a long one: a box turned by about 90 degrees reads wrong (47 mm, 90 degrees) with nothing here to tell,
    unless BOX_TWO_WAYS, where the box prism both ways is laid on the box's pixels."""
    hint = None
    if sam_mask is not None and sam_mask.any():
        rows, cols = np.nonzero(sam_mask)
        hint = (rows.mean(), cols.mean())

    def sane(b):
        return b is not None and -0.36 < b["x"] < 0.36 and -0.2 < b["y"] < 0.14 and abs(b["along_deg"]) < 40.0  # PR #213 has -0.12: a box pushed nearer the robot read as nothing

    def fitted(region, how):
        fit = _fit_prism(view, region) if BOX_DIAGONAL else None
        return None if fit is None or not (-0.36 < fit["x"] < 0.36 and -0.2 < fit["y"] < 0.14) else dict(fit, how=how)

    opened = cv2.morphologyEx(box_colour(image).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(opened, 8)
    best = None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if BOX_PIXELS[0] <= area <= BOX_PIXELS[1]:
            key = area - (0.0 if hint is None else 20.0 * math.hypot(centres[i][1] - hint[0], centres[i][0] - hint[1]))
            if best is None or key > best[0]:
                best = (key, i)
    if best is not None:
        found = _near_wall(_lowest_points(labels == best[1], view), 0.14)
        if sane(found):
            return dict(_two_ways(view, labels == best[1], found), how="colour")
    if BOX_DIAGONAL and biggest is not None and stats[biggest, cv2.CC_STAT_AREA] >= 1500:
        fit = fitted(_near_blobs(labels, stats, centres, best[1] if best is not None else biggest), "colour-fit")
        if fit is not None:
            return fit
    if sam_mask is not None and sam_mask.any():
        rows, cols = np.nonzero(sam_mask)
        x0, y0, x1, y1 = max(0, cols.min() - 4), max(0, rows.min() - 4), min(639, cols.max() + 4), min(479, rows.max() + 4)
        if x1 - x0 > 20 and y1 - y0 > 20:
            marks = np.zeros(image.shape[:2], dtype=np.uint8)
            back, front = np.zeros((1, 65), dtype=np.float64), np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(np.ascontiguousarray(image[:, :, ::-1]).astype(np.uint8), marks, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), back, front, 5, cv2.GC_INIT_WITH_RECT)
            kept = cv2.morphologyEx(((marks == 1) | (marks == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(kept, 8)
            if n >= 2:
                part = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                found = _near_wall(_lowest_points(part, view), WALL_SPAN[0])
                if sane(found):
                    return dict(_two_ways(view, part, found), how="cut")
                fit = fitted(part, "cut-fit")
                if fit is not None:
                    return fit
    return None
