"""HangLocator: hang_mugs' mugs and mug tree behind the same calls as pose_locate.Locator (``observe`` once per observation, then
``locate(label, cameras, near, crops)``), so the perception provider of ``api.locate`` and its service protocol carry it unchanged. A new
file: the public core (pose_locate, locate_service) is not changed.

Labels (the service's ``label`` string):

- ``"rack"``: the mug tree. ``pos`` is the middle of its bounding box, ``yaw`` its heading, ``instance`` which of the two published trees
  fits, and ``hooks`` its six pegs (``k``, ``tip``, ``root``, ``dir``, ``level``, ``scoring``, ``occupied``): ``scoring`` marks the four
  pegs along the tree's own x axis, the only ones the official check accepts (all-tasks/hang_mugs.md, trap 1). The tree is fixed: its
  first sure reading in an attempt is kept, and a later reading replaces it only when surer.
- ``"hooks"``: the same pegs as ``items``.
- ``"mugs"``: every mug in sight as ``items``, surest first; ``"mug"`` with ``near``: the one nearest ``near``.

A mug reading: ``pos`` (middle of the bounding box, as the layout gives it), ``yaw`` the handle's heading both ways it fits (best first,
each with ``deg`` and ``score``), ``confidence`` (position), ``views``, ``instance`` (the published mug whose outline fits best: an outline,
not an identity), ``note``, and ``place``: ``"table"`` (upright on the table, fitted), ``"hook <k>"`` (off the table at peg k), ``"hand"``
(at a gripper above the table) or ``"unknown"``; ``handle`` is the handle's point (the published functional point) when on the table;
``maybe_hook`` k on a table reading against the tree's foot that may be a mug hanging at peg k instead (the head camera does not tell them
apart; that peg then reads occupied).

Masks come from the source (SAM3's, in the service: ``PROMPTS``), every observation; fits use the published outlines (hang_assets.json,
extracted from the public asset meshes and metadata) on the table plane seen by the public cameras. No simulator, no truth.
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

from . import pose_geometry as geo

PROMPTS = {"mug": ("mug",), "rack": ("wooden stand", "coat rack")}  # SAM3 on the H100, 6 development first frames: these two prompts boxed the whole tree at 0.6-0.9; "mug tree" found nothing
ASSETS = os.path.join(os.path.dirname(__file__), "hang_assets.json")
MUG_PX = (60, 9000)  # one mug's pixels in the head camera (published sizes at the table's near and far edge); wrists are larger
MUG_PX_WRIST = (300, 120000)
RACK_PX = (150, 30000)
MASK_SCORE = 0.2
DUPLICATE_IOU = 0.5
TABLE_FIT = 0.55  # a mug fitted upright on the table at this IoU or better is on the table
SURE = 0.5
FOOT_SLACK_M = 0.004  # a table pose whose body overlaps the tree's foot by more than this cannot be
NEAR_FOOT_M = 0.06  # a table pose this near the tree's foot may be a mug hanging on a low peg: the pegs' poses are fitted too
HUNG_BETTER = 0.08  # a wrist camera decides when its masks fit one pose by this much more
AMBIGUOUS = 0.05  # a hanging pose within this of the table pose's IoU (head camera) is as good an answer
HUNG_FIT = 0.45
LEAN_M = 0.03  # a table pose overlapping the tree's foot by up to this may be a mug fallen against it (tilted on the foot's rim) ...
LEAN_BETTER = 0.15  # ... when its outline fits this much better than any peg's hanging pose
TABLE_Y = (-0.40, 0.30)  # the table's top in y (head image of the empty scene)
FULL = (0, 0, geo.SHAPE[0], geo.SHAPE[1])
HAND_M = 0.09
MUGS_IN_TASK = 3  # hang_mugs: mug0, mug1, mug2 on both variants
WRIST_OFF_PX = 120  # a wrist mask whose middle is this far from where ``near`` projects is another mug
HAND_OPEN = 0.6  # a mug this near a tool centre held above the table is in that hand
YAW_STEP, YAW_FINE = 15, 3
RACK_YAW_DEG = 35
WOOD_LAB = 30.0  # a pixel this near (Lab) the pole's median colour is the tree's wood
PEG_CAP_PX = 8.0
PEG_SURE_PX = 2.5  # mean distance (pixels) from the pegs' drawn centre lines to wood at the chosen heading: at or under this, sure
XY_STEP, XY_FINE = 0.01, 0.003
POLE_R_M = 0.012


def load_assets(path=ASSETS):
    with open(path) as f:
        raw = json.load(f)
    mugs = {}
    for name, m in raw["mugs"].items():
        pts = np.asarray(m["points"], dtype=float)
        r_body = float(np.max(np.abs(pts[:, 1])))
        axis_x = float(pts[:, 0].min()) + r_body
        radial = np.hypot(pts[:, 0] - axis_x, pts[:, 1])
        handle = (pts[:, 0] > axis_x) & (radial > 1.04 * r_body)
        handle_point = np.asarray(m["handle"][:3], dtype=float)
        # the hole a peg goes through: midway between the body's wall and the handle's outer bar, at the handle point's height
        hole_radial = 0.5 * (r_body + (handle_point[0] - axis_x))
        mugs[name] = dict(body=pts[~handle], handle_pts=pts[handle], half_z=float(m["extents"][2]) / 2.0, r_body=r_body, axis_x=axis_x,
                          handle=handle_point, extents=m["extents"], hole_radial=hole_radial, hole_z=float(handle_point[2]))
    holders = {}
    for name, h in raw["holders"].items():
        pts = np.asarray(h["points"], dtype=float)
        hooks = [np.asarray(f[:3], dtype=float) for f in h["hooks"]]
        frames = [geo.quat_matrix(f[3:7]) for f in h["hooks"]]
        z0 = float(pts[:, 2].min())
        r = np.hypot(pts[:, 0], pts[:, 1])
        base = pts[:, 2] < z0 + 0.02
        pole = ~base & (r < 0.016)
        groups = [pts[base], pts[pole]]
        rest = pts[~base & ~pole]
        if len(rest):
            nearest = np.argmin([np.linalg.norm(rest - hk, axis=1) for hk in hooks], axis=0)
            groups += [rest[nearest == k] for k in range(len(hooks))]
        pegs = []
        base_top = float(pts[base][:, 2].max()) if base.any() else z0
        for k, (hk, rot) in enumerate(zip(hooks, frames)):
            direction = np.array([hk[0], hk[1], 0.0])
            direction = direction / (np.linalg.norm(direction) or 1.0)
            mine = rest[nearest == k] if len(rest) else np.zeros((0, 3))
            reach = float(np.max(mine[:, :2] @ direction[:2])) if len(mine) else float(np.hypot(*hk[:2]))
            tip = mine[int(np.argmax(mine[:, :2] @ direction[:2]))] if len(mine) else hk
            # the peg's centre line: the collision points sample only its end cap, so the shaft runs from the cap's middle back to the pole
            # along the peg's own axis (its hook frame's x)
            cap = mine.mean(axis=0) if len(mine) else hk
            slope = rot[2, 0] / (np.hypot(rot[0, 0], rot[1, 0]) or 1.0)
            root = np.array([*(direction[:2] * POLE_R_M), cap[2] - (float(np.hypot(*cap[:2])) - POLE_R_M) * slope])
            pegs.append(dict(k=k, point=hk, tip=tip, reach=reach, dir=direction, axis=rot[:, 0], cap=cap, root=root,
                             scoring=bool(abs(direction[0]) > 0.9)))  # the official check: the handle's x within 60 degrees of peg 0's x
        levels = sorted({round(float(p["point"][2]), 2) for p in pegs})
        for p in pegs:
            p["level"] = min(range(len(levels)), key=lambda i: abs(levels[i] - p["point"][2]))
        foot_r = float(np.max(r[base])) if base.any() else 0.0
        pole_line = (np.array([0.0, 0.0, base_top + 0.01]), np.array([0.0, 0.0, float(pts[pole][:, 2].max()) - 0.01]))
        holders[name] = dict(groups=[g for g in groups if len(g) >= 3], pegs=pegs, half_z=float(h["extents"][2]) / 2.0, extents=h["extents"], foot_r=foot_r,
                             pole_line=pole_line)
    return mugs, holders


_ASSETS = None


def assets():
    global _ASSETS
    if _ASSETS is None:
        _ASSETS = load_assets()
    return _ASSETS


# ---------------------------------------------------------------------------------------------- rendering and fitting

def _hull_fill(raster, rows, cols, ok):
    pts = np.stack([cols[ok], rows[ok]], axis=1).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillConvexPoly(raster, cv2.convexHull(pts), 1)


def render(view, groups, rot, pos, crop):
    """A silhouette in the crop (r0, c0, r1, c1): each part's convex hull, as the head camera sees it."""
    r0, c0, r1, c1 = crop
    raster = np.zeros((r1 - r0, c1 - c0), np.uint8)
    for g in groups:
        rows, cols, depth = view.project(g @ rot.T + pos)
        _hull_fill(raster, rows - r0, cols - c0, depth > 0)
    return raster.astype(bool)


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def _crop_of(mask, pad=12):
    rows, cols = np.nonzero(mask)
    h, w = mask.shape
    return (max(0, rows.min() - pad), max(0, cols.min() - pad), min(h, rows.max() + pad + 1), min(w, cols.max() + pad + 1))


def _front_point(view, mask, z):
    """Where the mask's lowest image row meets the plane z: the near bottom edge of a thing standing on it."""
    rows, cols = np.nonzero(mask)
    low = rows.max()
    middle = float(np.median(cols[rows >= low - 1]))
    return view.on_plane(float(low), middle, z)


def fit_mug(view, mask, mugs, models=None, axis_guess=None):
    """The best upright pose on the table for a mug mask: (iou, model, pos, handle yaw), the rival handle yaw (best yaw at least 60 degrees
    away) and its iou. Coarse over every published outline, position and handle heading; then fine around the best two. The body's axis is
    searched within 3 cm of where the mask's near bottom edge puts it, or within 2 cm of ``axis_guess`` (a wrist camera looking down, where
    that edge is not the near one)."""
    if axis_guess is None:
        front = _front_point(view, mask, geo.TABLE_Z)
        if front is None:
            return None
        away = front[:2] - view.pos[:2]
        away = away / (np.linalg.norm(away) or 1.0)
        span = 0.03
    else:
        span = 0.02
    crop = _crop_of(mask)
    seen = mask[crop[0]:crop[2], crop[1]:crop[3]]
    trials = []
    for name in (models or sorted(mugs)):
        m = mugs[name]
        groups = [g for g in (m["body"], m["handle_pts"]) if len(g) >= 3]
        guess = np.asarray(axis_guess[:2], dtype=float) if axis_guess is not None else front[:2] + away * m["r_body"]
        for dx in np.arange(-span, span + 0.0001, XY_STEP):
            for dy in np.arange(-span, span + 0.0001, XY_STEP):
                for yaw in range(0, 360, YAW_STEP):
                    rot = geo.rz(yaw)
                    centre = np.array([guess[0] + dx, guess[1] + dy])
                    # pos is the bounding box's middle; the body's axis sits axis_x along the handle's direction from it
                    pos = np.array([*(centre - rot[:2, 0] * m["axis_x"]), geo.TABLE_Z + m["half_z"]])
                    trials.append((_iou(render(view, groups, rot, pos, crop), seen), name, pos, yaw))
    trials.sort(key=lambda t: -t[0])
    best = []
    for iou, name, pos, yaw in trials[:2]:
        m = mugs[name]
        groups = [g for g in (m["body"], m["handle_pts"]) if len(g) >= 3]
        for dx in np.arange(-0.006, 0.0061, XY_FINE):
            for dy in np.arange(-0.006, 0.0061, XY_FINE):
                for dyaw in range(-12, 13, YAW_FINE):
                    p = pos + np.array([dx, dy, 0.0])
                    best.append((_iou(render(view, groups, geo.rz(yaw + dyaw), p, crop), seen), name, p, (yaw + dyaw) % 360))
    best.sort(key=lambda t: -t[0])
    top = best[0]
    rival = next((t for t in trials if t[1] == top[1] and abs(geo.wrap(t[3] - top[3])) >= 60), None)
    return dict(iou=top[0], model=top[1], pos=top[2], yaw=top[3], rival_yaw=None if rival is None else rival[3],
                rival_iou=None if rival is None else rival[0])


def fit_rack(view, mask, holders):
    """The tree's pose: its base on the table, heading within RACK_YAW_DEG. Its pegs make the outline nearly the same a quarter turn round
    (x pegs low and high, y pegs in the middle), so the heading is searched only where the task puts it (public configuration: within 25
    degrees), with a margin for a knock."""
    front = _front_point(view, mask, geo.TABLE_Z)
    if front is None:
        return None
    crop = _crop_of(mask, pad=16)
    seen = mask[crop[0]:crop[2], crop[1]:crop[3]]
    away = front[:2] - view.pos[:2]
    away = away / (np.linalg.norm(away) or 1.0)
    trials = []
    for name, h in holders.items():
        guess = front[:2] + away * h["extents"][0] / 2.0
        for dx in np.arange(-0.04, 0.0401, XY_STEP):
            for dy in np.arange(-0.04, 0.0401, XY_STEP):
                for yaw in range(-RACK_YAW_DEG, RACK_YAW_DEG + 1, 5):
                    pos = np.array([guess[0] + dx, guess[1] + dy, geo.TABLE_Z + h["half_z"]])
                    trials.append((_iou(render(view, h["groups"], geo.rz(yaw), pos, crop), seen), name, pos, yaw))
    trials.sort(key=lambda t: -t[0])
    best = []
    for iou, name, pos, yaw in trials[:3]:
        h = holders[name]
        for dx in np.arange(-0.008, 0.0081, 0.004):
            for dy in np.arange(-0.008, 0.0081, 0.004):
                for dyaw in range(-8, 9, 2):
                    p = pos + np.array([dx, dy, 0.0])
                    best.append((_iou(render(view, h["groups"], geo.rz(yaw + dyaw), p, crop), seen), name, p, yaw + dyaw))
    best.sort(key=lambda t: -t[0])
    top = best[0]
    second = next((t for t in best if t[1] != top[1]), None)
    return dict(iou=top[0], model=top[1], pos=top[2], yaw=geo.wrap(top[3]), other_model_iou=None if second is None else second[0])


def _line(a, b, n):
    return np.linspace(a, b, n)


def refine_rack(view, image, holder, pos):
    """The tree's heading from its pegs. The outline barely tells it (SAM3's box of the whole tree does not give its thin pegs back as mask: the
    rebuilt mask is the foot), so: the wood's colour from the pole (its centre line does not depend on the heading), the image's wood pixels, and
    the heading whose six pegs' centre lines lie nearest wood (the position stays the foot's: the pegs pull it a few mm off). Returns (yaw, mean
    distance in pixels)."""
    lab = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]

    def pixels(pts):
        rows, cols, depth = view.project(pts)
        ok = (depth > 0) & (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        return rows[ok].astype(int), cols[ok].astype(int)

    rows, cols = pixels(_line(*holder["pole_line"], 24) + pos)
    if len(rows) < 8:
        return None
    wood = np.median(lab[rows, cols], axis=0)
    far = cv2.distanceTransform((np.linalg.norm(lab - wood, axis=2) >= WOOD_LAB).astype(np.uint8), cv2.DIST_L2, 3)
    shafts = np.concatenate([_line(p["root"] + 0.3 * (p["cap"] - p["root"]), p["cap"], 16) for p in holder["pegs"]])
    best = None
    for y in range(-RACK_YAW_DEG, RACK_YAW_DEG + 1):  # the whole range the task allows: the outline's heading is no starting point
        rows, cols = pixels(shafts @ geo.rz(y).T + pos)
        if len(rows) < len(shafts) // 2:
            continue
        score = float(np.mean(np.minimum(far[rows, cols], PEG_CAP_PX)))
        if best is None or score < best[0]:
            best = (score, float(y))
    return None if best is None else (best[1], best[0])


def hanging_poses(m, hook):
    """Where a mug hangs on a peg, as the skill hangs it: handle across the peg, its hole at the peg's support point, a little below (the top
    bar on the peg); the handle away from the robot, or toward it. Upright: a real one tilts some, which the fit tolerates."""
    d = np.asarray(hook["dir"][:2], dtype=float)
    out = []
    first = np.array([-d[1], d[0]])
    if first[1] < 0:
        first = -first  # away from the robot first: the body on the robot's side
    for across in (first, -first):
        yaw = math.degrees(math.atan2(across[1], across[0]))
        point = np.asarray(hook["point"], dtype=float)
        axis = point[:2] - across * m["hole_radial"]
        pos = np.array([*(axis - geo.rz(yaw)[:2, 0] * m["axis_x"]), point[2] - m["hole_z"] - 0.01])
        out.append((pos, yaw))
    return out


def _edge_cut(raster, margin=2):
    return bool(raster[:margin].any() or raster[-margin:].any() or raster[:, :margin].any() or raster[:, -margin:].any())


def hooks_of(holder, pos, yaw):
    rot = geo.rz(yaw)
    out = []
    for p in holder["pegs"]:
        out.append(dict(k=p["k"], point=(rot @ p["point"] + pos).round(4).tolist(), tip=(rot @ p["tip"] + pos).round(4).tolist(),
                        dir=(rot @ p["dir"]).round(4).tolist(), axis=(rot @ p["axis"]).round(4).tolist(), level=p["level"],
                        scoring=p["scoring"]))
    return out


def _dedupe(masks):
    kept = []
    for mask, score in sorted(masks, key=lambda m: -m[1]):
        if all(_iou(mask, k) < DUPLICATE_IOU for k, _ in kept):
            kept.append((mask, score))
    return kept


class HangLocator:
    def __init__(self, labels=("mug", "rack"), library=None):
        self.labels = tuple(labels)
        self.mugs, self.holders = assets() if library is None else library
        self.detail: dict | None = None
        self.flat_colours: dict = {}  # the service reports it (other locators learn colours; this one asks SAM3 every observation)
        self.rack: dict | None = None  # the surest tree reading of this attempt
        self.views, self.source, self.t, self.state = {}, None, None, {}

    def observe(self, t, state, source, box_near=None):
        self.t, self.source = t, source
        self.state = {k: np.asarray(v, dtype=float).ravel() for k, v in state.items()}
        self.views = geo.views_of(self.state)

    def _image(self, cam):
        return None if not hasattr(self.source, "image") or self.source.image(cam) is None else np.ascontiguousarray(self.source.image(cam))[..., :3]

    def _masks(self, name, cam):
        if not hasattr(self.source, "masks"):
            return []
        lo, hi = (MUG_PX if cam == "cam_head" else MUG_PX_WRIST) if name == "mug" else RACK_PX
        return _dedupe([(np.asarray(m, bool), float(s)) for m, s in self.source.masks(name, cam) if s >= MASK_SCORE and lo <= np.asarray(m).sum() <= hi])

    # ------------------------------------------------------------------------------------------ readings

    def locate(self, label, cameras=None, near=None, crops=False) -> dict | None:
        self.detail = None
        near = None if near is None else np.asarray(near, dtype=float)
        if label in ("rack", "hooks"):
            rack = self._rack()
            if rack is None:
                return None
            if label == "rack":
                return rack
            return dict(items=rack["hooks"], confidence=rack["confidence"], views=rack["views"], note=f"{len(rack['hooks'])} pegs of the {rack['instance']}")
        wrist = [c for c in (cameras or []) if c in ("cam_left_wrist", "cam_right_wrist")]
        if label == "mug" and wrist and near is not None:
            return self._wrist_mug(wrist[0], near)
        if label in ("mugs", "mug"):
            found = self._mugs()
            if not found:
                return None
            if label == "mugs":
                return dict(items=found, confidence=min(r["confidence"] for r in found), views=max(r["views"] for r in found), note=f"{len(found)} found")
            if near is None:
                return found[0]
            return min(found, key=lambda r: math.dist(r["pos"][:2], near[:2]))
        raise ValueError(f"hang locate knows rack, hooks, mugs, mug; not {label!r}")

    def _rack(self):
        view = self.views.get("cam_head")
        # the tree is fixed: a sure reading of this attempt is not fitted again (a fit costs about 5 s of the service's time)
        masks = self._masks("rack", "cam_head") if view is not None and (self.rack is None or self.rack["confidence"] < SURE) else []
        fits = [f for f in (fit_rack(view, m, self.holders) for m, _ in masks[:2]) if f is not None]
        if fits:
            fit = max(fits, key=lambda f: f["iou"])
            gap = fit["iou"] - (fit["other_model_iou"] or 0.0)
            confidence = max(0.0, min(1.0, (fit["iou"] - 0.3) / 0.4))
            image = self._image("cam_head")
            pegs = None if image is None else refine_rack(view, image, self.holders[fit["model"]], fit["pos"])
            if pegs is None:
                confidence *= 0.3
                heading = f"heading from the outline only (weak: {fit['yaw']:.0f})"
            else:
                fit["yaw"] = pegs[0]
                confidence *= 1.0 if pegs[1] <= PEG_SURE_PX else 0.5
                heading = f"heading from the pegs (centre lines {pegs[1]:.1f} px from wood)"
            reading = dict(pos=[round(float(v), 4) for v in fit["pos"]], yaw=[dict(deg=round(fit["yaw"], 1), score=round(fit["iou"], 3))],
                           confidence=round(confidence, 3), views=1, instance=f"holder {fit['model']}", outline=f"holder {fit['model']}", t=self.t,
                           iou=round(fit["iou"], 3), pegs_px=None if pegs is None else round(pegs[1], 2),
                           note=f"outline IoU {fit['iou']:.2f}; the other tree {gap:+.2f} behind; {heading}")
            if self.rack is None or confidence >= self.rack["confidence"]:
                self.rack = reading
        if self.rack is None:
            self.detail = dict(camera="cam_head", masks=len(masks))
            return None
        out = dict(self.rack)
        holder = self.holders[out["instance"].split()[1]]
        out["hooks"] = hooks_of(holder, np.asarray(out["pos"]), out["yaw"][0]["deg"])
        if out["t"] != self.t:
            out["note"] += f"; kept from step {out['t']} (the tree is fixed)"
        mugs = self._mugs(rack_known=True)
        for hook in out["hooks"]:
            hook["occupied"] = any(m["place"] == f"hook {hook['k']}" or m.get("maybe_hook") == hook["k"] for m in mugs)
        self.detail = dict(camera="cam_head", masks=len(masks), kept_from=out["t"])
        return out

    def _mugs(self, rack_known=False):
        view = self.views.get("cam_head")
        if view is None or self._image("cam_head") is None:
            return []
        if not rack_known and self.rack is None:
            self._rack()
        hooks = hooks_of(self.holders[self.rack["instance"].split()[1]], np.asarray(self.rack["pos"]), self.rack["yaw"][0]["deg"]) if self.rack else []
        out = []
        for mask, score in self._masks("mug", "cam_head"):
            reading = self._mug_reading(view, mask, hooks)
            if reading is not None:
                reading["sam_score"] = round(score, 3)
                out.append(reading)
        if len(out) > MUGS_IN_TASK:
            # the task has three mugs: more readings mean a look-alike (HangTrial v2, random g0 step 176: a ball read as a mug, SAM3 0.21
            # against the mugs' 0.94); the three SAM3 is surest of stay
            out = sorted(out, key=lambda r: -r["sam_score"])[:MUGS_IN_TASK]
        return sorted(out, key=lambda r: -r["confidence"])

    def _mug_reading(self, view, mask, hooks):
        """Upright on the table, hanging at a peg, in a hand, or not told. From the head camera alone a mug hanging on a low peg looks like one
        standing behind the tree (the outline fits both at IoU above 0.9), so: a table pose overlapping the tree's foot is not one; near the tree
        each peg's hanging pose is fitted too, and a wrist camera that sees both poses decides between them."""
        held = self._held(view, mask)
        if held is not None:
            arm, tcp = held
            return dict(pos=[round(float(v), 4) for v in tcp], yaw=[], confidence=0.3, views=1, instance=None, place="hand", arm=arm,
                        note=f"at the {arm} gripper above the table (the tool centre stands for its position)", pixels=int(mask.sum()))
        fit = fit_mug(view, mask, self.mugs)
        table = None
        if fit is not None:
            m = self.mugs[fit["model"]]
            axis = fit["pos"][:2] + geo.rz(fit["yaw"])[:2, 0] * m["axis_x"]
            foot = self._foot_gap(axis, m)
            fits_table = fit["iou"] >= TABLE_FIT and TABLE_Y[0] <= axis[1] <= TABLE_Y[1]
            table = dict(kind="table", iou=fit["iou"], fit=fit, foot_gap=foot, possible=fits_table and (foot is None or foot >= -FOOT_SLACK_M),
                         leaning=fits_table and foot is not None and foot >= -LEAN_M)
        hung = self._hanging_fits(view, mask, hooks, fit["model"] if fit is not None else None) if hooks else []
        best_hung = hung[0] if hung else None
        near_tree = table is not None and table["foot_gap"] is not None and table["foot_gap"] < NEAR_FOOT_M
        both = table is not None and table["possible"] and best_hung is not None and best_hung["iou"] >= table["iou"] - AMBIGUOUS
        decided, views, note_more, leaning = None, 1, "", False
        if both:
            second = self._second_view(table, best_hung)
            if second is not None:
                decided, views = second["choice"], 2
                note_more = f"; a wrist camera chose it (IoU {second['scores'][0]:.2f} against {second['scores'][1]:.2f})"
            else:
                decided = best_hung if best_hung["iou"] > table["iou"] else table
                note_more = (f"; standing on the table (IoU {table['iou']:.2f}) and hanging at peg {best_hung['hook']['k']} (IoU {best_hung['iou']:.2f}) "
                             "look alike from the head camera, no wrist view to tell")
        elif table is not None and table["possible"]:
            decided = table
        elif table is not None and table["leaning"] and (best_hung is None or table["iou"] - best_hung["iou"] >= LEAN_BETTER):
            # the upright outline overlapping the foot a little fits far better than any peg's: a mug fallen against the foot (R08 standard g0's
            # first mug from step 142: table 0.85, peg 0 0.48, foot overlap 2.4 cm) or one hanging on a low peg, its real tilt off the drawn
            # hanging pose (R08 standard g1's on peg 1: table 0.88, peg 0.55, overlap 2.7 cm). The head camera does not tell them apart; a
            # wrist camera may; else the reading says both (maybe_hook) and the peg counts as occupied
            second = self._second_view(table, best_hung) if best_hung is not None else None
            if second is not None:
                decided, views = second["choice"], 2
                note_more = f"; a wrist camera chose it (IoU {second['scores'][0]:.2f} against {second['scores'][1]:.2f})"
            else:
                decided, leaning = table, True
                maybe = None if best_hung is None else best_hung["hook"]["k"]
                note_more = "; against the tree's foot" + ("" if maybe is None else f", or hanging at peg {maybe}: the head camera does not tell which")
        elif best_hung is not None and best_hung["iou"] >= HUNG_FIT:
            decided = best_hung
        ambiguous = both and views == 1
        if decided is not None and decided["kind"] == "table":
            reading = self._table_reading(decided["fit"], mask, views, 0.5 if ambiguous or leaning or (near_tree and views == 1) else 1.0, note_more)
            if leaning and best_hung is not None:
                reading["maybe_hook"] = best_hung["hook"]["k"]
            return reading
        if decided is not None:
            hook = decided["hook"]
            confidence = max(0.2, min(1.0, (decided["iou"] - 0.3) / 0.4)) * (0.5 if ambiguous else 1.0)
            return dict(pos=[round(float(v), 4) for v in decided["pos"]], yaw=[], confidence=round(confidence, 3), views=views, instance=f"mug {decided['model']}",
                        outline=f"mug {decided['model']}", place=f"hook {hook['k']}", scoring_hook=hook["scoring"],
                        table_iou=None if table is None else round(table["iou"], 3),
                        note=(f"hanging at peg {hook['k']} ({'a scoring peg' if hook['scoring'] else 'a peg the official check does not accept'}), "
                              f"outline IoU {decided['iou']:.2f}" + note_more), pixels=int(mask.sum()))
        rows, cols = np.nonzero(mask)
        guess = view.on_plane(float(rows.mean()), float(cols.mean()), geo.TABLE_Z + 0.12)
        return dict(pos=None if guess is None else [round(float(v), 4) for v in guess], yaw=[], confidence=0.1, views=1, instance=None, place="unknown",
                    table_iou=None if table is None else round(table["iou"], 3),
                    note="neither upright on the table nor hanging at a peg (lying on its side?); position a rough guess 12 cm up", pixels=int(mask.sum()))

    def _table_reading(self, fit, mask, views, factor, note_more="", camera="cam_head"):
        m = self.mugs[fit["model"]]
        rot = geo.rz(fit["yaw"])
        gap = fit["iou"] - (fit["rival_iou"] or 0.0)
        yaws = [dict(deg=round(geo.wrap(fit["yaw"]), 1), score=round(fit["iou"], 3))]
        if fit["rival_yaw"] is not None:
            yaws.append(dict(deg=round(geo.wrap(fit["rival_yaw"]), 1), score=round(fit["rival_iou"], 3)))
        confidence = max(0.0, min(1.0, (fit["iou"] - 0.4) / 0.35)) * factor
        note = f"upright on the table, outline IoU {fit['iou']:.2f}" + ("" if camera == "cam_head" else f" ({camera})") + note_more
        if gap < 0.04:
            note += "; the handle's heading is not told apart from the rival"
        return dict(pos=[round(float(v), 4) for v in fit["pos"]], yaw=yaws, confidence=round(confidence, 3), views=views, instance=f"mug {fit['model']}",
                    outline=f"mug {fit['model']}", place="table", handle=[round(float(v), 4) for v in rot @ m["handle"] + fit["pos"]],
                    axis=[round(float(v), 4) for v in fit["pos"][:2] + rot[:2, 0] * m["axis_x"]], r_body=round(m["r_body"], 4),
                    height=round(2 * m["half_z"], 4), hole_radial=round(m["hole_radial"], 4), hole_z=round(m["hole_z"], 4), note=note,
                    pixels=int(mask.sum()), camera=camera)

    def _wrist_mug(self, cam, near):
        """The mug standing near ``near`` as a wrist camera sees it, held over it looking down (hang_mug_obs looks before it picks): from above
        the handle shows whole, which the head camera often does not tell (its heading is read from the outline seen at 60 degrees)."""
        view = self.views.get(cam)
        if view is None or self._image(cam) is None:
            self.detail = dict(camera=cam, masks=0)
            return None
        masks = self._masks("mug", cam)
        rows, cols, depth = view.project(np.array([[near[0], near[1], geo.TABLE_Z + 0.04]]))
        if not masks or depth[0] <= 0:
            self.detail = dict(camera=cam, masks=len(masks))
            return None

        def off(mask):
            r, c = np.nonzero(mask)
            return 0.0 if mask[int(np.clip(rows[0], 0, mask.shape[0] - 1)), int(np.clip(cols[0], 0, mask.shape[1] - 1))] else math.hypot(r.mean() - rows[0], c.mean() - cols[0])

        mask, _ = min(masks, key=lambda ms: off(ms[0]))
        self.detail = dict(camera=cam, masks=len(masks))
        if off(mask) > WRIST_OFF_PX:
            return None
        fit = fit_mug(view, mask, self.mugs, axis_guess=near)
        if fit is None or fit["iou"] < TABLE_FIT:
            return None
        cut = _edge_cut(mask)
        return self._table_reading(fit, mask, 1, 0.5 if cut else 1.0, "; cut by the image's edge" if cut else "", camera=cam)

    def _foot_gap(self, axis, m):
        """How far the mug's body stands from the tree's foot (negative: they overlap, so it cannot stand there)."""
        if self.rack is None:
            return None
        holder = self.holders[self.rack["instance"].split()[1]]
        return float(np.linalg.norm(np.asarray(axis) - np.asarray(self.rack["pos"][:2]))) - holder["foot_r"] - m["r_body"]

    def _hanging_fits(self, view, mask, hooks, model):
        """Each peg's hanging pose (handle across the peg, hole at its support point, either way round) for the outlines nearest the head fit."""
        crop = _crop_of(mask)
        seen = mask[crop[0]:crop[2], crop[1]:crop[3]]
        names = [model] if model is not None else sorted(self.mugs)
        out = []
        for hook in hooks:
            for name in names:
                for pos, yaw in hanging_poses(self.mugs[name], hook):
                    m = self.mugs[name]
                    iou = _iou(render(view, [m["body"], m["handle_pts"]], geo.rz(yaw), pos, crop), seen)
                    out.append(dict(kind="hook", iou=iou, hook=hook, model=name, pos=pos, yaw=yaw))
        return sorted(out, key=lambda h: -h["iou"])

    def _second_view(self, table, hung):
        """A wrist camera that sees both poses whole in its image and has mug masks there: the pose its masks fit better, by HUNG_BETTER or more."""
        fit = table["fit"]
        poses = ((table, self.mugs[fit["model"]], fit["pos"], fit["yaw"]), (hung, self.mugs[hung["model"]], hung["pos"], hung["yaw"]))
        for cam in ("cam_right_wrist", "cam_left_wrist"):
            view = self.views.get(cam)
            if view is None or self._image(cam) is None:
                continue
            drawn = [render(view, [m["body"], m["handle_pts"]], geo.rz(yaw), pos, FULL) for _, m, pos, yaw in poses]
            if any(d.sum() < MUG_PX_WRIST[0] or _edge_cut(d) for d in drawn):
                continue
            masks = self._masks("mug", cam)
            if not masks:
                continue
            scores = [max(_iou(d, mk) for mk, _ in masks) for d in drawn]
            if abs(scores[0] - scores[1]) >= HUNG_BETTER and max(scores) >= 0.3:
                choice = poses[int(np.argmax(scores))][0]
                return dict(choice=choice, scores=(max(scores), min(scores)), camera=cam)
        return None

    def _held(self, view, mask):
        """A gripper above the table whose tool centre lies over this mask (projected), within HAND_M of where the mask's middle would be at that height."""
        rows, cols = np.nonzero(mask)
        for arm in ("left", "right"):
            pose = self.state.get(f"{arm}_ee_pose")
            if pose is None:
                continue
            opening = self.state.get(f"{arm}_ee_joint_state")
            if opening is not None and float(opening[0]) > HAND_OPEN:
                continue  # an open gripper holds nothing (the public opening is the commanded target, near 1 when open)
            tcp = geo.tool_center(pose)
            if tcp[2] < geo.TABLE_Z + 0.10:
                continue
            at = view.on_plane(float(rows.mean()), float(cols.mean()), float(tcp[2]))
            if at is not None and np.linalg.norm(at[:2] - tcp[:2]) <= HAND_M:
                return arm, tcp
        return None
