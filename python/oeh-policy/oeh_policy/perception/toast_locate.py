"""ToastLocator: make_toast's toaster, its two slots and the bread slices behind the same calls as pose_locate.Locator (``observe`` once per
observation, then ``locate(label, cameras, near, crops)``), so the perception provider of ``api.locate`` and its service protocol carry it
unchanged. A new file: the public core (pose_locate, locate_service) is not changed.

Labels (the service's ``label`` string):

- ``"toaster"``: the toaster. ``pos`` is its origin as the layout places it, ``yaw`` its heading, and ``toast`` carries ``model`` (which of the
  four published toasters fits: an outline, not an identity), ``top_z`` and ``slots``: two openings, each ``side`` ("right": the larger world
  x, the robot's right; "left"), ``centre`` [x, y, rim z], ``axis`` (unit, along the opening's length, in the table plane), ``length``,
  ``width``, ``rim_z``, ``floor_z``, ``occupied`` (True, False or None when not seen), ``fill`` (the share of the opening's sight lines that
  show bread), ``top_seen_z`` (the highest bread seen in the opening) and ``seat_top_z`` (where a slice resting on the floor would end).
  The toaster does not move: its first sure reading in an attempt is kept, a later reading replaces it only when surer, and once the
  outline is settled (SETTLED) it is not fitted again. The pose is the head camera's outline alone: the openings' dark lines seen that
  obliquely sit off their middles (R08 starts: 5-8 mm toward the camera). With a wrist camera in ``cameras`` held over it, the openings are
  read again from above (dark lines where the outline puts them) and that reading's pose is refined by them (the kept pose is not:
  on R08's frames the refinement moved it the wrong way as often as the right one); occupancy is then read from that camera.
- ``"held_slice"`` with ``near`` (the holding hand's tool centre): the slice in a closed hand. The fingers pinch it, so its middle plane is
  the plane through the tool centre across the fingers' line; the slice's pixels are cast onto that plane and the published slice (a
  rectangle) is fitted there. ``toast`` carries ``arm``, ``normal`` (the plane's normal, the fingers' line), ``u`` (the in-plane
  direction nearest horizontal), ``tilt_deg`` (the slice's edges against u and the vertical; positive turns the edge along u upward),
  ``edge_a``, ``edge_b`` (the edges' world directions, the nearer horizontal first), ``centre`` (the slice's middle),
  ``bottom_z`` (its lowest corner), ``below_tcp_m``, ``along`` ([lo, hi] of the slice along ``u`` from the tool centre), ``size`` and
  ``iou``.
- ``"slices"``: every slice seen as ``items``: ``place`` "slot right"/"slot left" (standing in an opening), "hand right"/"hand left",
  "shelf", "loose" (anywhere else: on the table or the toaster's top, lying or not) or "unknown".

Masks come from the source (SAM3's in the service, rebuilt inside its boxes: ``PROMPTS``); the slices' pixels inside a box are those near the
bread's colour, learnt from the first sure slice and kept. Fits use the published outlines (toast_assets.json, extracted from the public
asset meshes) seen by the public cameras. No simulator, no truth.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import pose_geometry as geo
from .toast_geometry import assets, load_assets, opening_lines, sight_plane, slots_of  # noqa: F401 - load_assets for callers

PROMPTS = {"toaster": ("toaster", "white box", "box"), "bread": ("slice of bread", "bread")}  # SAM3 seldom answers "toaster" on these renders; "box" finds it (R08 starts)
TOASTER_PX = (400, 60000)
TOASTER_TRIES = 3  # the surest masks over all toaster prompts, each fitted; the best outline wins
BREAD_PX = (40, 40000)
MASK_SCORE = 0.2
DUPLICATE_IOU = 0.5
YAW_RANGE = (-115, -65)  # the task places the toaster at -105..-75 degrees (public configuration, both variants); a margin for a knock
SURE = 0.5
MODEL_TIE = 0.05  # outlines within this IoU of the best are told apart by the openings from a wrist camera
SETTLED = 0.9  # outline IoU about 0.72: the head camera's outline is not fitted again in this attempt
XY_STEP, XY_FINE = 0.01, 0.003
YAW_STEP, YAW_FINE = 5, 1
OCCUPIED_FILL = 0.12
EMPTY_FILL = 0.03
SEEN_SHARE = 0.4  # an opening whose sight plane is hidden more than this (by a hand or a held slice) is not read
HIGH_M = 0.015  # bread seen this far over where a slice resting on the floor ends: it stands on something
DARK_GAIN = 12.0  # an opening's dark line this many grey levels under its rim's: read from above
SLOT_SHIFT_M = 0.008
SLOT_TURN_DEG = 3.0
BREAD_LAB = 22.0  # a pixel this near (Lab) the bread's colour is bread
HAND_OPEN = 0.6  # the public opening is the rate-limited command: near 1 open, near 0 closed
HELD_ABOVE_TABLE = 0.06
HELD_NEAR_PX = 70  # a slice mask whose nearest pixel is this far from a closed tool centre's projection is that hand's
PLANE_GRAZE_DEG = 8.0  # the plane seen this edge-on or worse: the cast is not trusted
CELL_M = 0.002
TILT_RANGE = 40


# ---------------------------------------------------------------------------------------------- pictures

def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def _crop_of(mask, pad=14):
    rows, cols = np.nonzero(mask)
    h, w = mask.shape
    return (max(0, rows.min() - pad), max(0, cols.min() - pad), min(h, rows.max() + pad + 1), min(w, cols.max() + pad + 1))


def render(view, points, rot, pos, crop):
    """The convex hull of the posed points in the crop (r0, c0, r1, c1)."""
    r0, c0, r1, c1 = crop
    raster = np.zeros((r1 - r0, c1 - c0), np.uint8)
    rows, cols, depth = view.project(points @ rot.T + pos)
    ok = depth > 0
    pts = np.stack([cols[ok] - c0, rows[ok] - r0], axis=1).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillConvexPoly(raster, cv2.convexHull(pts), 1)
    return raster.astype(bool)


def _front_point(view, mask, z):
    rows, cols = np.nonzero(mask)
    low = rows.max()
    return view.on_plane(float(low), float(np.median(cols[rows >= low - 1])), z)


def _pixels(view, pts, shape):
    rows, cols, depth = view.project(pts)
    ok = (depth > 0) & (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    return rows.astype(int), cols.astype(int), ok


def _dedupe(masks):
    kept = []
    for mask, score in sorted(masks, key=lambda m: -m[1]):
        if all(_iou(mask, k) < DUPLICATE_IOU for k, _ in kept):
            kept.append((mask, score))
    return kept


def fit_toaster(view, mask, toasters, models=None):
    """The best pose on the table for a toaster mask: (iou, model, pos, yaw) and the next model's iou. Coarse over every published outline,
    position within 5 cm of where the mask's middle ray meets the plane at half the toaster's height and heading in YAW_RANGE; then fine
    around the best three."""
    rows, cols = np.nonzero(mask)
    crop = _crop_of(mask)
    seen = mask[crop[0]:crop[2], crop[1]:crop[3]]
    trials = []
    for name in (models or sorted(toasters)):
        t = toasters[name]
        pts = t["points"][:: max(1, len(t["points"]) // 600)]
        z = geo.TABLE_Z - t["z_min"]
        guess = view.on_plane(float(rows.mean()), float(cols.mean()), z)
        if guess is None:
            continue
        for dx in np.arange(-0.05, 0.0501, XY_STEP):
            for dy in np.arange(-0.05, 0.0501, XY_STEP):
                for yaw in range(YAW_RANGE[0], YAW_RANGE[1] + 1, YAW_STEP):
                    pos = np.array([guess[0] + dx, guess[1] + dy, z])
                    trials.append((_iou(render(view, pts, geo.rz(yaw), pos, crop), seen), name, pos, yaw))
    if not trials:
        return None
    trials.sort(key=lambda t: -t[0])
    best = []
    for iou, name, pos, yaw in trials[:3]:
        pts = toasters[name]["points"]
        for dx in np.arange(-0.008, 0.0081, XY_FINE):
            for dy in np.arange(-0.008, 0.0081, XY_FINE):
                for dyaw in range(-4, 5, YAW_FINE):
                    p = pos + np.array([dx, dy, 0.0])
                    best.append((_iou(render(view, pts, geo.rz(yaw + dyaw), p, crop), seen), name, p, yaw + dyaw))
    best.sort(key=lambda t: -t[0])
    top = best[0]
    second = next((t for t in trials if t[1] != top[1]), None)
    per_model = {}  # each outline's best coarse pose: the wrist camera may choose among outlines the head camera cannot tell apart
    for iou, name, pos, yaw in trials:
        if name not in per_model:
            per_model[name] = dict(iou=iou, pos=pos, yaw=float(yaw))
    per_model[top[1]] = dict(iou=top[0], pos=top[2], yaw=float(top[3]))
    return dict(iou=top[0], model=top[1], pos=top[2], yaw=float(top[3]), other_model_iou=None if second is None else second[0], per_model=per_model)


def bread_pixels(image, box, colour):
    """Inside a box, the pixels near the bread's colour (Lab), the largest piece."""
    r0, c0, r1, c1 = (int(v) for v in box)
    h, w = image.shape[:2]
    r0, c0, r1, c1 = max(0, r0), max(0, c0), min(h, r1), min(w, c1)
    if r1 <= r0 or c1 <= c0:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(image[r0:r1, c0:c1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    near = np.linalg.norm(lab - np.asarray(colour, dtype=np.float32), axis=2) <= BREAD_LAB
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.zeros((h, w), bool)
    mask[r0:r1, c0:c1] = labels == k
    return mask


def cast_on_plane(view, mask, point, normal):
    """The mask's pixels cast onto the plane through ``point`` with ``normal``: (world points, the sharpest angle in degrees between a ray
    and the plane)."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None, 0.0
    local = np.stack([(cols - view.cx) / view.focal, -(rows - view.cy) / view.focal, -np.ones(len(rows))], axis=1)
    rays = local @ view.rot.T
    denom = rays @ normal
    ok = np.abs(denom) > 1e-9
    t = ((np.asarray(point) - view.pos) @ normal) / np.where(ok, denom, 1.0)
    ok &= t > 0
    hits = view.pos[None, :] + rays[ok] * t[ok, None]
    unit = rays[ok] / np.linalg.norm(rays[ok], axis=1, keepdims=True)
    graze = float(np.degrees(np.arcsin(np.clip(np.median(np.abs(unit @ normal)), 0.0, 1.0)))) if len(unit) else 0.0
    return hits, graze


def fit_slice_in_plane(uv, size):
    """The published slice (w x h) on cast pixels in plane coordinates (u, v): its tilt, middle and the share it explains. The top is often
    under the fingers, so the rectangle stands on the pixels' lowest edge and sides; scored by IoU on a 2 mm raster."""
    if len(uv) < 30:
        return None
    lo = uv.min(axis=0) - 0.03
    hi = uv.max(axis=0) + 0.03
    shape = np.ceil((hi - lo) / CELL_M).astype(int) + 1
    if shape.max() > 400:
        return None
    seen = np.zeros((shape[1], shape[0]), np.uint8)
    idx = ((uv - lo) / CELL_M).astype(int)
    seen[idx[:, 1], idx[:, 0]] = 1
    seen = cv2.dilate(seen, np.ones((3, 3), np.uint8)).astype(bool)
    best = None
    for tilt in np.arange(-TILT_RANGE, TILT_RANGE + 0.1, 1.0):
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        rot = np.array([[c, -s], [s, c]])
        local = uv @ rot  # into the slice's own axes (undo the tilt)
        for w, h in ((size["w"], size["h"]), (size["h"], size["w"])):
            u_lo, u_hi = np.percentile(local[:, 0], [2, 98])
            v_lo = np.percentile(local[:, 1], 2)
            mid = np.array([(u_lo + u_hi) / 2.0, v_lo + h / 2.0])
            corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) + mid
            world = corners @ rot.T
            poly = np.round((world - lo) / CELL_M).astype(np.int32)
            drawn = np.zeros_like(seen, np.uint8)
            cv2.fillConvexPoly(drawn, poly, 1)
            iou = _iou(drawn.astype(bool), seen)
            if best is None or iou > best["iou"]:
                best = dict(iou=iou, tilt=float(tilt), mid=mid @ rot.T, corners=world, w=w, h=h, span=float(u_hi - u_lo))
    return best


class ToastLocator:
    def __init__(self, labels=("toaster", "bread"), library=None):
        self.labels = tuple(labels)
        self.toasters, self.size = assets() if library is None else library
        self.detail: dict | None = None
        self.flat_colours: dict = {}
        self.toaster: dict | None = None  # the surest toaster reading of this attempt
        self.colour = None  # the bread's Lab colour, from the first sure slice
        self.views, self.source, self.t, self.state = {}, None, None, {}

    def observe(self, t, state, source, box_near=None):
        self.t, self.source = t, source
        self.state = {k: np.asarray(v, dtype=float).ravel() for k, v in state.items()}
        self.views = geo.views_of(self.state)

    def _image(self, cam):
        if not hasattr(self.source, "image") or self.source.image(cam) is None:
            return None
        return np.ascontiguousarray(self.source.image(cam))[..., :3]

    def _masks(self, name, cam):
        if not hasattr(self.source, "masks"):
            return []
        lo, hi = TOASTER_PX if name == "toaster" else BREAD_PX
        if cam != "cam_head":
            hi *= 8
        return _dedupe([(np.asarray(m, bool), float(s)) for m, s in self.source.masks(name, cam) if s >= MASK_SCORE and lo <= np.asarray(m).sum() <= hi])

    # ------------------------------------------------------------------------------------------ readings

    def locate(self, label, cameras=None, near=None, crops=False) -> dict | None:
        self.detail = None
        near = None if near is None else np.asarray(near, dtype=float)
        wrist = [c for c in (cameras or []) if c in ("cam_left_wrist", "cam_right_wrist")]
        if label == "toaster":
            return self._toaster(wrist[0] if wrist else None)
        if label == "held_slice":
            return self._held_slice(near, wrist[0] if wrist else None)
        if label == "slices":
            found = self._slices()
            if not found:
                return None
            return dict(items=found, confidence=min(r["confidence"] for r in found), views=1, note=f"{len(found)} found")
        raise ValueError(f"toast locate knows toaster, held_slice, slices; not {label!r}")

    # -- the toaster ----------------------------------------------------------------------------

    def _toaster(self, wrist=None):
        view = self.views.get("cam_head")
        settled = self.toaster is not None and self.toaster["confidence"] >= SETTLED  # the toaster is fixed: a sure outline is not fitted again
        masks = self._masks("toaster", "cam_head") if view is not None and not settled else []
        fits = [f for f in (fit_toaster(view, m, self.toasters) for m, _ in masks[:TOASTER_TRIES]) if f is not None]
        if fits:
            fit = max(fits, key=lambda f: f["iou"])
            confidence = max(0.0, min(1.0, (fit["iou"] - 0.4) / 0.35))
            gap = fit["iou"] - (fit["other_model_iou"] or 0.0)
            reading = dict(pos=[round(float(v), 4) for v in fit["pos"]], yaw=[dict(deg=round(fit["yaw"], 1), score=round(fit["iou"], 3))],
                           confidence=round(confidence, 3), views=1, instance=f"toaster {fit['model']}", t=self.t, model=fit["model"],
                           note=f"outline IoU {fit['iou']:.2f}; the next model {gap:+.2f} behind",
                           outline={k: v for k, v in fit["per_model"].items() if v["iou"] >= fit["iou"] - MODEL_TIE})
            if self.toaster is None or confidence >= self.toaster["confidence"]:
                self.toaster = reading
        if self.toaster is None:
            self.detail = dict(camera="cam_head", masks=len(masks))
            return None
        current = self.toaster
        if wrist is not None:
            image = self._image(wrist)
            if image is not None and wrist in self.views:
                # from the head camera's outline poses every time (never from an earlier refinement: shifts would add up), each outline the head
                # camera could not tell apart tried; the darkest openings win
                tried = []
                for name, o in self.toaster["outline"].items():
                    refined = self._refine_by_openings(self.views[wrist], image, name, o["pos"], o["yaw"], shift=SLOT_SHIFT_M * 1.5)
                    if refined is not None and refined["gain"] >= DARK_GAIN:
                        tried.append((refined["gain"], name, refined))
                if tried:  # this reading only: the kept pose stays the outline's (R08 frames: the refinement moved it the wrong way as often as not)
                    gain, name, refined = max(tried, key=lambda t: t[0])
                    current = dict(current, pos=[round(float(v), 4) for v in refined["pos"]], model=name, instance=f"toaster {name}",
                                        yaw=[dict(self.toaster["yaw"][0], deg=round(refined["yaw"], 1))], views=2,
                                        note=current["note"]
                                        + f"; openings read from {wrist} at step {self.t} ({gain:.0f} grey levels"
                                        + (f", outline {name} of {len(tried)}" if len(tried) > 1 else "") + ")")
        out = dict(current)
        out.pop("outline", None)
        model = self.toasters[out["model"]]
        slots = slots_of(model, out["pos"], out["yaw"][0]["deg"])
        cam = wrist if wrist is not None and wrist in self.views and self._image(wrist) is not None else "cam_head"
        reads = self._occupancy(slots, cam)
        out["toast"] = dict(model=out["model"], top_z=round(model["top_z"] + out["pos"][2], 4), camera=cam,
                            slots=[dict(side=s["side"], centre=[round(float(v), 4) for v in s["centre"]], axis=[round(float(v), 4) for v in s["axis"]],
                                        length=round(s["length"], 4), width=round(s["width"], 4), rim_z=round(s["rim_z"], 4), floor_z=round(s["floor_z"], 4),
                                        seat_top_z=round(s["floor_z"] + self.size["h"], 4), **r) for s, r in zip(slots, reads)])
        if out["t"] != self.t:
            out["note"] += f"; kept from step {out['t']} (the toaster is fixed)"
        out.pop("model")
        self.detail = dict(camera="cam_head", masks=len(masks), kept_from=out["t"], occupancy_camera=cam)
        return out

    def _refine_by_openings(self, view, image, model, pos, yaw, shift=SLOT_SHIFT_M):
        """The openings are dark lines between lighter rims and ends: the pose within ``shift`` and SLOT_TURN_DEG whose openings' middle lines
        lie darkest against their rims and the top past their ends, a little against moving at all (flat ground keeps the outline's pose).
        (pos, yaw, gain in grey levels) or None when no pose shows them."""
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grey = cv2.GaussianBlur(grey, (3, 3), 0)
        toaster = self.toasters[model]
        best = None
        for dyaw in np.arange(-SLOT_TURN_DEG, SLOT_TURN_DEG + 0.01, 1.0):
            for dx in np.arange(-shift, shift + 1e-6, 0.002):
                for dy in np.arange(-shift, shift + 1e-6, 0.002):
                    p = np.asarray(pos, dtype=float) + np.array([dx, dy, 0.0])
                    gains = []
                    for slot in slots_of(toaster, p, yaw + dyaw):
                        lines = opening_lines(slot)
                        dark = _pixels(view, lines["mid"], grey.shape)
                        if dark[2].sum() < 8:
                            break
                        mid = float(np.median(grey[dark[0][dark[2]], dark[1][dark[2]]]))
                        for part in ("rim", "ends"):
                            r, c, ok = _pixels(view, lines[part], grey.shape)
                            if ok.sum() >= 4:
                                gains.append(float(np.median(grey[r[ok], c[ok]])) - mid)
                    if len(gains) < 4:
                        continue
                    gain = min(gains)
                    score = gain - 300.0 * math.hypot(dx, dy) - 0.5 * abs(dyaw)
                    if best is None or score > best[0]:
                        best = (score, p, float(yaw + dyaw), gain)
        if best is None or best[3] < DARK_GAIN / 2:
            return None
        return dict(pos=best[1], yaw=best[2], gain=best[3])

    def _occupancy(self, slots, cam):
        """Per opening: the share of its sight plane's pixels that show the bread standing in it (held slices left out), the highest bread
        seen. The head camera looks along the openings, so an empty opening's sight plane also shows a slice standing in the other one
        behind it: each slice mask counts for one opening only (``_slot_of``)."""
        view, image = self.views.get(cam), self._image(cam)
        out = []
        if view is None or image is None:
            return [dict(occupied=None, fill=None, top_seen_z=None, hidden=None) for _ in slots]
        held = np.zeros(image.shape[:2], bool)
        mine = {s["side"]: np.zeros(image.shape[:2], bool) for s in slots}
        for mask, place in self._bread_masks(cam):
            if place.startswith("hand"):
                held |= mask
            elif place.startswith("slot"):
                mine[place.split()[1]] |= mask
        for slot in slots:
            pts, zs = sight_plane(slot)
            rows, cols, ok = _pixels(view, pts, image.shape[:2])
            if ok.sum() < 20:
                out.append(dict(occupied=None, fill=None, top_seen_z=None, hidden=None))
                continue
            hidden = float(held[rows[ok], cols[ok]].mean())
            visible = ok.copy()
            visible[ok] = ~held[rows[ok], cols[ok]]
            if visible.sum() < 20 or hidden > SEEN_SHARE:
                out.append(dict(occupied=None, fill=None, top_seen_z=None, hidden=round(hidden, 3)))
                continue
            on = mine[slot["side"]][rows[visible], cols[visible]]
            fill = float(on.mean())
            top = float(zs[visible][on].max()) if on.any() else None
            occupied = True if fill >= OCCUPIED_FILL else False if fill <= EMPTY_FILL else None
            out.append(dict(occupied=occupied, fill=round(fill, 3), top_seen_z=None if top is None else round(top, 4), hidden=round(hidden, 3)))
        return out

    def _slot_of(self, view, mask):
        """The opening a slice mask stands in, or None: its sight plane shows enough of the mask, and the mask's bottom edge (where the slice
        goes into the toaster) lies nearest that opening's rim line."""
        if self.toaster is None:
            return None
        model = self.toasters[self.toaster["model"]]
        rows, cols = np.nonzero(mask)
        bottom = {}
        for r, c in zip(rows, cols):
            bottom[c] = max(bottom.get(c, -1), r)
        edge = np.array([[r, c] for c, r in bottom.items()], dtype=float)
        best = None
        for slot in slots_of(model, self.toaster["pos"], self.toaster["yaw"][0]["deg"]):
            pts, _ = sight_plane(slot)
            r, c, ok = _pixels(view, pts, mask.shape)
            if not ok.sum() or mask[r[ok], c[ok]].mean() < OCCUPIED_FILL:
                continue
            line = opening_lines(slot)["mid"]
            lr, lc, lok = _pixels(view, line, mask.shape)
            if lok.sum() < 4:
                continue
            ref = np.stack([lr[lok], lc[lok]], axis=1).astype(float)
            gap = float(np.median(np.min(np.linalg.norm(edge[:, None, :] - ref[None, :, :], axis=2), axis=1)))
            if best is None or gap < best[0]:
                best = (gap, slot["side"])
        return None if best is None else best[1]

    # -- the slices -----------------------------------------------------------------------------

    def _learn_colour(self, image, mask):
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if inner.sum() >= 30:
            self.colour = np.median(lab[inner], axis=0)
            self.flat_colours["bread"] = [round(float(v), 1) for v in self.colour]

    def _bread_masks(self, cam):
        """This camera's slice masks with where each is: SAM3's boxes, the bread-coloured pixels inside them (the colour learnt from the first
        mask that is mostly one colour), each placed: hand, slot, loose."""
        image = self._image(cam)
        if image is None:
            return []
        out = []
        for mask, score in self._masks("bread", cam):
            rows, cols = np.nonzero(mask)
            boxed = mask.sum() >= 0.97 * (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)  # the service's whole box: no shape of its own
            if self.colour is None and not boxed:
                self._learn_colour(image, mask)
            if self.colour is None and boxed:
                continue
            if self.colour is not None:
                refined = bread_pixels(image, (rows.min(), cols.min(), rows.max() + 1, cols.max() + 1), self.colour)
                if refined is not None and refined.sum() >= BREAD_PX[0]:
                    mask = refined if boxed or (refined & mask).sum() < 0.5 * refined.sum() else refined & mask
                elif boxed:
                    continue
            out.append((mask, self._place_of(cam, mask)))
        return out

    def _closed_hands(self):
        out = {}
        for arm in ("left", "right"):
            pose, opening = self.state.get(f"{arm}_ee_pose"), self.state.get(f"{arm}_ee_joint_state")
            if pose is None or (opening is not None and float(opening[0]) > HAND_OPEN):
                continue
            tcp = geo.tool_center(pose)
            if tcp[2] >= geo.TABLE_Z + HELD_ABOVE_TABLE:
                out[arm] = (tcp, pose)
        return out

    def _place_of(self, cam, mask):
        view = self.views[cam]
        rows, cols = np.nonzero(mask)
        for arm, (tcp, _) in self._closed_hands().items():
            r, c, d = view.project(tcp[None, :])
            if d[0] > 0 and np.min(np.hypot(rows - r[0], cols - c[0])) <= HELD_NEAR_PX:
                return f"hand {arm}"
        side = self._slot_of(view, mask)
        return "loose" if side is None else f"slot {side}"

    def _slices(self):
        view = self.views.get("cam_head")
        if view is None or self._image("cam_head") is None:
            return []
        if self.toaster is None:
            self._toaster()
        out = []
        for mask, place in self._bread_masks("cam_head"):
            rows, cols = np.nonzero(mask)
            low = view.on_plane(float(rows.max()), float(np.median(cols[rows >= rows.max() - 1])), geo.TABLE_Z)
            if place == "loose" and low is not None and low[0] < 0.0 and low[1] > -0.25:
                place = "shelf"  # the shelf's half of the table (public configuration: x in -0.35..0); a slice there may stand in it or lie by it
            pos = None if low is None else [round(float(v), 4) for v in low]
            out.append(dict(pos=pos, place=place, confidence=0.5 if place != "loose" else 0.4, views=1, pixels=int(mask.sum()),
                            note=f"bread pixels {int(mask.sum())}; pos is where its lowest image row meets the table"))
        return out

    def _held_slice(self, near, wrist=None):
        """The slice in the closed hand whose tool centre is nearest ``near``, cast onto that hand's pinch plane and fitted there."""
        hands = self._closed_hands()
        if not hands:
            self.detail = dict(reason="no closed hand above the table")
            return None
        arm = min(hands, key=lambda a: 0.0 if near is None else float(np.linalg.norm(hands[a][0] - near)))
        tcp, pose = hands[arm]
        rot = geo.quat_matrix(pose[3:7])
        normal = rot[:, 1] / np.linalg.norm(rot[:, 1])  # the fingers' line: the slice's middle plane is across it, through the tool centre
        u = np.cross(normal, [0.0, 0.0, 1.0])
        if np.linalg.norm(u) < 0.2:
            self.detail = dict(reason="the fingers' line is near vertical: the slice lies flat in the hand", arm=arm)
            return None
        u = u / np.linalg.norm(u)
        v = np.cross(u, normal)
        if v[2] < 0:
            u, v = -u, -v
        best = None
        for cam in (["cam_head"] + ([wrist] if wrist else [])):
            view = self.views.get(cam)
            if view is None or self._image(cam) is None:
                continue
            for mask, place in self._bread_masks(cam):
                if place != f"hand {arm}":
                    continue
                hits, graze = cast_on_plane(view, mask, tcp, normal)
                if hits is None or len(hits) < 30:
                    continue
                uv = np.stack([(hits - tcp) @ u, (hits - tcp) @ v], axis=1)
                fit = fit_slice_in_plane(uv, self.size)
                if fit is None:
                    continue
                fit.update(camera=cam, graze=graze, pixels=int(mask.sum()))
                if best is None or (graze >= PLANE_GRAZE_DEG, fit["iou"]) > (best["graze"] >= PLANE_GRAZE_DEG, best["iou"]):
                    best = fit
        if best is None:
            self.detail = dict(reason="no slice pixels at the hand", arm=arm)
            return None
        centre = tcp + best["mid"][0] * u + best["mid"][1] * v
        corners = [tcp + a * u + b * v for a, b in best["corners"]]
        bottom = min(float(c[2]) for c in corners)
        along = (float(min(c @ u for c in corners) - tcp @ u), float(max(c @ u for c in corners) - tcp @ u))
        # the slice's edges in the world: the one nearer horizontal first (corners go round the rectangle)
        edges = [(corners[1] - corners[0]), (corners[3] - corners[0])]
        edges = [e / np.linalg.norm(e) for e in edges]
        edges.sort(key=lambda e: abs(float(e[2])))
        confidence = max(0.0, min(1.0, (best["iou"] - 0.35) / 0.35)) * (1.0 if best["graze"] >= PLANE_GRAZE_DEG else 0.3)
        return dict(pos=[round(float(x), 4) for x in centre], yaw=[], confidence=round(confidence, 3), views=1, instance="slice", place=f"hand {arm}",
                    toast=dict(arm=arm, normal=[round(float(x), 4) for x in normal], u=[round(float(x), 4) for x in u], v=[round(float(x), 4) for x in v],
                               tilt_deg=round(best["tilt"], 1), edge_a=[round(float(x), 4) for x in edges[0]], edge_b=[round(float(x), 4) for x in edges[1]],
                               centre=[round(float(x), 4) for x in centre], bottom_z=round(bottom, 4),
                               below_tcp_m=round(float(tcp[2]) - bottom, 4), along=[round(x, 4) for x in along], size=[round(best["w"], 4), round(best["h"], 4)],
                               iou=round(best["iou"], 3), camera=best["camera"], graze_deg=round(best["graze"], 1), tcp=[round(float(x), 4) for x in tcp]),
                    note=(f"slice in the {arm} hand, cast on its pinch plane from {best['camera']} ({best['graze']:.0f} degrees off edge-on), "
                          f"rectangle IoU {best['iou']:.2f}, edges {best['tilt']:+.0f} degrees off vertical"))
