"""StillReader: one reading of an object that lies still with the arms away, from this observation alone. No heading from any earlier
step; a position estimate only says which masks to consider. What a skill calls after it has retracted and held.

Each view's masks are laid onto the object's mid-height plane as a bird's-eye raster (robot pixels unknown) and correlated with the
public mesh's footprint, over every yaw and every position at once. The views share the raster, so summing their scores asks for one
pose all of them accept. The best yaws, each with its opposite, are then refined against the rendered silhouette and scored by
silhouette and texture: ``table`` keeps every instance's two ways round, because which instance this is shows only across frames.
"""
from __future__ import annotations


import cv2
import numpy as np

from . import pose_geometry as geo
from .pose_library import CLASS_OF
from .pose_provider import FINE, MAX_AREA_SHARE, NEAR_M, NO_TEXTURE_ERROR, PHOTO_WEIGHT, ROBOT_MASK_PX, RULE_AXIS_SIGN, TUMBLES, WORKSPACE_MIN_Y, PerceptionPoseProvider, _centroid, robot_unknown, rule_heading

GRID_CELLS = 128  # a power of two; wide enough that a correlation does not wrap around the object
GRID_M = {"fine": 0.002, "coarse": 0.004}
YAW_STEP_DEG = 5.0
PARALLAX_CELLS = 3  # views' rasters disagree about a tall object by its height's parallax: about 12 mm
TOP_INSTANCES_TUMBLED = 3
TUMBLE_BELOW_IOU = 0.6  # a flat fit this good is believed
TUMBLE_MARGIN = 0.1
LOW_SCORE = 0.05  # with a position to gate on and a shape to fit, SAM's doubtful masks are worth trying: a white toothbrush on pale wood scores low
MASKS_PER_VIEW = 3
EXCLUDE_M = 0.05  # a mask centred this near a place excluded by the caller is another object's (pack, 2026-11-02)
REFINE_LEVELS = ((0.003, 2.0), (0.001, 1.0))
REFINE_LEVELS_FINE = ((0.002, 1.0), (0.0005, 0.3))


def _footprint(item, attitude, metres) -> np.ndarray:
    """The attitude's top-down outline around the object's origin, in the centre of the raster."""
    points = item.vertices @ attitude.T
    cells = np.round(points[:, :2] / metres * 8).astype(np.int32) + GRID_CELLS * 4  # 8x then area-averaged: thin handles survive
    canvas = np.zeros((GRID_CELLS * 8, GRID_CELLS * 8), dtype=np.uint8)
    for face in item.faces:
        cv2.fillConvexPoly(canvas, cells[face], 1)
    return cv2.resize(canvas.astype(np.float32), (GRID_CELLS, GRID_CELLS), interpolation=cv2.INTER_AREA)


def _turned(footprint, deg) -> np.ndarray:
    centre = (GRID_CELLS / 2.0, GRID_CELLS / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, -deg, 1.0)  # image rows run along +y: a world yaw of +deg is OpenCV's -deg
    return (cv2.warpAffine(footprint, matrix, (GRID_CELLS, GRID_CELLS), flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32)


class StillReader(PerceptionPoseProvider):
    """``read_object`` for one label. ``begin`` once per observation."""

    def __init__(self, labels, library):
        super().__init__(labels, library)
        self.footprints: dict = {}

    def begin(self, t, state, source, priors=None):
        self.t, self.source = t, source
        self.state = {k: np.asarray(v, dtype=float) for k, v in state.items()}
        self.views = geo.views_of(self.state)

        self.robot = robot_unknown(self.views, self.state)
        self.unknown_extra = {cam: np.zeros(geo.SHAPE, dtype=bool) for cam in self.views}
        self.claimed = {cam: np.zeros(geo.SHAPE, dtype=bool) for cam in self.views}
        self.mask_cache, self.lab_cache, self.colour_cache, self.closing = {}, {}, {}, {}
        self.tracks = dict(priors or {})

    # ------------------------------------------------------------------------------------------ masks

    def _global_colour(self, label, cam):
        """A flat object's colour anywhere in the view: the largest part, with what lies close to it (an arm may cut it in two)."""
        model, lab = self.colours.get(label), self._lab(cam)
        if model is None or lab is None:
            return None
        here, tolerance, use_l = model
        diff = lab - here
        distance = np.linalg.norm(diff if use_l else diff[..., 1:], axis=-1)
        hit = (distance < tolerance) & ~self.robot[cam]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8), connectivity=8)
        parts = [k for k in range(1, count) if 25 <= stats[k, cv2.CC_STAT_AREA] <= 40000]
        if not parts:
            return None
        big = max(parts, key=lambda k: stats[k, cv2.CC_STAT_AREA])
        near = cv2.dilate((labels == big).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
        out = np.zeros(geo.SHAPE, dtype=bool)
        for k in parts:
            part = labels == k
            if k == big or (part & near).any():
                out |= part
        return out

    def _doubtful(self, label, cam):
        """The candidates of this view, down to LOW_SCORE."""
        name = "bowl" if CLASS_OF[label] == "bowl" else label
        out = []
        for mask, score in self.source.masks(name, cam):
            area = mask.sum()
            if score < LOW_SCORE or area > MAX_AREA_SHARE * mask.size or area < 12:
                continue
            if area > ROBOT_MASK_PX and (mask & self.robot[cam]).sum() > 0.6 * area:
                continue
            if cam == "cam_head":
                on_table = self.views[cam].on_plane(*_centroid(mask), geo.TABLE_Z)
                if on_table is not None and on_table[1] < WORKSPACE_MIN_Y:
                    continue
            exclude = getattr(self, "exclude", None)  # Locator.locate's exclude: places other objects were read at
            if exclude:
                at = self.views[cam].on_plane(*_centroid(mask), geo.TABLE_Z)
                if at is not None and any(float(np.linalg.norm(at[:2] - p)) < EXCLUDE_M for p in exclude):
                    continue
            out.append((mask, score))
        return out

    def _view_masks(self, label, cam, near, plane_z):
        """Up to three of this view's masks that could be this object: those whose centre lies near the prior, else the likeliest."""
        if label in self.colours:
            colour = self._global_colour(label, cam)
            if colour is not None:
                return [colour]
        found = sorted(self._doubtful(label, cam), key=lambda x: -x[1])
        if near is None:
            return [m for m, _ in found[:MASKS_PER_VIEW]]
        close = []
        for mask, _ in found:
            hit = self.views[cam].on_plane(*_centroid(mask), plane_z)
            if hit is not None and float(np.linalg.norm(hit[:2] - near[:2])) < NEAR_M:
                close.append(mask)
        if close or cam != "cam_head":  # a wrist image with no mask here says nothing; the head image falls back
            return close[:MASKS_PER_VIEW]
        return [m for m, s in found[:MASKS_PER_VIEW] if s >= 0.2]

    def _picks_among(self, item, rot, pos, masks):
        """Per view the mask, of those this reading considers, that overlaps this pose best."""
        picks = {}
        for cam, found in masks.items():
            if geo.mesh_bounds(self.views[cam], item.vertices, rot, pos) is None:
                continue
            known = self._known(cam)
            scored = [(self._score(item, rot, pos, {cam: (mask, known)}), i) for i, mask in enumerate(found)]
            if scored:
                best, i = max(scored)
                if best >= (0.1 if cam == "cam_head" else 0.25):
                    picks[cam] = (found[i], known)
        return picks

    # ------------------------------------------------------------------------------------------ the raster

    def _raster(self, view, cam, centre, z, metres, masks):
        """Per mask (raster, its FFT), and the FFT of what is known."""
        half = (GRID_CELLS / 2.0 - 0.5) * metres
        xs = np.linspace(centre[0] - half, centre[0] + half, GRID_CELLS)
        ys = np.linspace(centre[1] - half, centre[1] + half, GRID_CELLS)
        gx, gy = np.meshgrid(xs, ys)
        points = np.stack([gx, gy, np.full_like(gx, z)], axis=-1).reshape(-1, 3)
        r, c, d = view.project(points)
        ok = (d > 0.03) & (r >= 0) & (c >= 0) & (r < geo.SHAPE[0]) & (c < geo.SHAPE[1])
        ri, ci = np.clip(r.astype(int), 0, geo.SHAPE[0] - 1), np.clip(c.astype(int), 0, geo.SHAPE[1] - 1)
        known = (ok & ~self.robot[cam][ri, ci]).reshape(GRID_CELLS, GRID_CELLS).astype(np.float32)
        out = []
        for mask in masks:
            raster = (ok & mask[ri, ci]).reshape(GRID_CELLS, GRID_CELLS).astype(np.float32) * known
            if raster.sum() >= 3:
                out.append((float(raster.sum()), np.fft.rfft2(raster)))
        return out, np.fft.rfft2(known)

    def _footprint_ffts(self, item, attitude_key, attitude, metres):
        key = (item.name, attitude_key, metres)
        if key not in self.footprints:
            base = _footprint(item, attitude, metres)
            self.footprints[key] = [np.fft.rfft2(_turned(base, deg)) for deg in np.arange(0.0, 360.0, YAW_STEP_DEG)]
        return self.footprints[key]

    @staticmethod
    def _iou_map(area, mask_fft, known_fft, foot_fft):
        conj = np.conj(foot_fft)
        inter = np.fft.irfft2(mask_fft * conj, s=(GRID_CELLS, GRID_CELLS))
        foot = np.fft.irfft2(known_fft * conj, s=(GRID_CELLS, GRID_CELLS))
        return inter / np.maximum(area + foot - inter, 1.0)

    def _scan(self, item, attitude_key, attitude, rasters, metres, centre):
        """Per yaw: the head-only best and the all-views best, with their positions."""
        out = []
        ffts = self._footprint_ffts(item, attitude_key, attitude, metres)
        halfway = (GRID_CELLS / 2.0 - 0.5) * metres
        for i, foot in enumerate(ffts):
            total, head_best = None, (0.0, None)
            for cam, (masks, known_fft) in rasters.items():
                if not masks:
                    continue
                best = None
                for area, mask_fft in masks:
                    iou = self._iou_map(area, mask_fft, known_fft, foot)
                    best = iou if best is None else np.maximum(best, iou)
                if cam == "cam_head":
                    k = int(np.argmax(best))
                    head_best = (float(best.flat[k]), np.unravel_index(k, best.shape))
                if len(rasters) > 1:
                    best = cv2.dilate(best.astype(np.float32), np.ones((2 * PARALLAX_CELLS + 1, 2 * PARALLAX_CELLS + 1), np.uint8))
                total = best if total is None else total + best
            if total is None:
                continue
            k = int(np.argmax(total))
            where = np.unravel_index(k, total.shape)
            out.append(dict(yaw=i * YAW_STEP_DEG, score=float(total.flat[k]), xy=self._cell_xy(where, centre, metres, halfway), head=head_best[0],
                            head_xy=None if head_best[1] is None else self._cell_xy(head_best[1], centre, metres, halfway), item=item, attitude=attitude))
        return out

    @staticmethod
    def _cell_xy(where, centre, metres, halfway):
        row, col = (int(where[0]) + GRID_CELLS // 2) % GRID_CELLS, (int(where[1]) + GRID_CELLS // 2) % GRID_CELLS
        return np.array([centre[0] - halfway + col * metres, centre[1] - halfway + row * metres])

    # ------------------------------------------------------------------------------------------ one reading

    def _attitudes(self, item, tumbled):
        out = {f"rest:{k}": r for k, r in item.places.items()}
        if tumbled:
            first = next(iter(item.places.values()))
            for i, tumble in enumerate(TUMBLES):
                out[f"tumble:{i}"] = first @ tumble
        return out

    def _plane_of(self, label, near):
        if near is not None and label != "box" and "box" in self.tracks and self._in_box_xy(near):
            return float(self.tracks["box"].pos[2] + 0.004)
        return geo.TABLE_Z

    def _heading_of(self, label, rot, item) -> float:
        return rule_heading(rot, item, label) if label in RULE_AXIS_SIGN else geo.heading(rot @ np.array([1.0, 0.0, 0.0]))

    def _views_score(self, item, rot, pos, picks):
        """Silhouette over the views, the head's texture where it can be read (wrist views see it too close and too oblique: dev5)."""
        iou = self._score(item, rot, pos, picks)
        error = None
        if item.points is not None and "cam_head" in picks:
            error = self._photo_error(item, rot, pos, "cam_head", picks["cam_head"][0])
        if error is None:
            error = NO_TEXTURE_ERROR if item.points is None else 0.0
        return iou - PHOTO_WEIGHT * error, iou, error

    def read_object(self, label, near=None) -> dict | None:
        """Hypotheses as chosen by F1 (head raster), F2 (all views' raster) and F3 (refined, silhouette and texture)."""
        plane = self._plane_of(label, near)
        cls = CLASS_OF[label]
        fine = cls in FINE
        metres = GRID_M["fine" if fine else "coarse"]
        items = self.library.of_label(label)[:1] if fine else self.library.of_label(label)
        probe = items[0]
        height = float(np.ptp((probe.vertices @ next(iter(probe.places.values())).T)[:, 2]))
        z = plane + 0.5 * height
        masks = {cam: self._view_masks(label, cam, near, z) for cam in self.views}
        if not masks.get("cam_head") and not any(masks.values()):
            return None
        centre = near
        if centre is None:
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                if masks.get(cam):
                    hit = self.views[cam].on_plane(*_centroid(masks[cam][0]), z)
                    if hit is not None:
                        centre = hit
                        break
        if centre is None:
            return None
        rasters = {}
        for cam, view in self.views.items():
            found, known = self._raster(view, cam, centre, z, metres, masks[cam])
            if found:
                rasters[cam] = (found, known)
        if not rasters:
            return None
        scans = []
        for item in items:
            for key, attitude in self._attitudes(item, False).items():
                scans += self._scan(item, key, attitude, rasters, metres, centre)
        if not scans:
            return None
        by_head = max(scans, key=lambda s: s["head"]) if "cam_head" in rasters else None
        by_views = max(scans, key=lambda s: s["score"])
        out = {"views": sorted(rasters), "n_views": len(rasters), "plane": plane}
        if by_head is not None:
            out["f1_heading"] = round(self._heading_of(label, self._rotation(by_head), by_head["item"]), 2)
            out["f1_instance"] = by_head["item"].name
        out["f2_heading"] = round(self._heading_of(label, self._rotation(by_views), by_views["item"]), 2)
        out["f2_instance"] = by_views["item"].name
        levels = REFINE_LEVELS_FINE if fine else REFINE_LEVELS
        if fine:  # the T's outline has no second way round: its best yaws, by silhouette alone
            best = None
            for scan in self._distinct_yaws(scans, 2):
                hypothesis = self._hypothesis(label, scan, 0.0, masks, plane, levels)
                if hypothesis is not None and (best is None or hypothesis["iou"] > best["iou"]):
                    best = hypothesis
            return self._finish(out, label, by_views, best, None, plane)
        table = {}
        for item in items:  # every instance, both ways round: the choice among them is made across frames (R2 report), not here
            own = [s for s in scans if s["item"] is item]
            if not own:
                continue
            scan = max(own, key=lambda s: s["score"])
            sides = [self._hypothesis(label, scan, turn, masks, plane, levels) for turn in (0.0, 180.0)]
            sides = [h for h in sides if h is not None]
            if sides:
                table[item.name] = sides
        flat = [h for sides in table.values() for h in sides]
        best = max(flat, key=lambda h: h["total"]) if flat else None
        if cls not in ("box", "bowl") and (best is None or best["iou"] < TUMBLE_BELOW_IOU):  # it may lie on its side; only a clearly better fit says so
            names = sorted(table, key=lambda n: -max(h["total"] for h in table[n]))[:TOP_INSTANCES_TUMBLED] or [i.name for i in items[:TOP_INSTANCES_TUMBLED]]
            tumbled = []
            for name in names:
                item = self.library.items[name]
                for key, attitude in self._attitudes(item, True).items():
                    if key.startswith("tumble"):
                        tumbled += self._scan(item, key, attitude, rasters, metres, centre)
            for scan in self._distinct_yaws(tumbled, 2):
                hypothesis = self._hypothesis(label, scan, 0.0, masks, plane, levels)
                if hypothesis is not None and (best is None or hypothesis["total"] > best["total"] + TUMBLE_MARGIN):
                    best = dict(hypothesis, tumbled=True)
        opposite = None
        if best is not None:
            others = [h for h in flat if abs(geo.wrap(h["heading"] - best["heading"])) > 90.0]
            opposite = max(others, key=lambda h: h["total"]) if others else None
        out["table"] = {name: [dict(total=round(h["total"], 3), iou=round(h["iou"], 3), heading=round(h["heading"], 2), pos=[round(float(v), 5) for v in h["pos"]], photo=round(h["photo"], 2)) for h in sides]
                        for name, sides in table.items()}
        return self._finish(out, label, by_views, best, opposite, plane)

    @staticmethod
    def _rotation(scan):
        return geo.rz(scan["yaw"]) @ scan["attitude"]

    @staticmethod
    def _distinct_yaws(scans, count):
        out, seen = [], set()
        for scan in sorted(scans, key=lambda s: -s["score"]):
            key = (scan["item"].name, id(scan["attitude"]), round(scan["yaw"] / 30.0))
            if key not in seen:
                seen.add(key)
                out.append(scan)
            if len(out) >= count:
                break
        return out

    def _hypothesis(self, label, scan, turn, masks, plane, levels):
        item = scan["item"]
        rot = geo.rz(scan["yaw"] + turn) @ scan["attitude"]
        pos = np.array([scan["xy"][0], scan["xy"][1], item.rest_z(rot, plane)])
        picks = self._picks_among(item, rot, pos, masks)
        if not picks:
            return None
        rot2, pos2, _ = self._refine(item, rot, pos, picks, "xyy", plane=plane, levels=levels)
        picks2 = self._picks_among(item, rot2, pos2, masks) or picks
        total, iou, photo = self._views_score(item, rot2, pos2, picks2)
        return dict(item=item, rot=rot2, pos=pos2, total=total, iou=iou, photo=photo, views=len(picks2), heading=self._heading_of(label, rot2, item))

    def _finish(self, out, label, by_views, best, opposite, plane):
        if best is None:  # nothing survived the silhouette: the raster's answer stands
            rot = self._rotation(by_views)
            out.update(f3_heading=out["f2_heading"], f3_instance=by_views["item"].name, f3_iou=0.0, f3_total=0.0, f3_views=0, front_margin=None,
                       f3_pos=[round(float(by_views["xy"][0]), 5), round(float(by_views["xy"][1]), 5), round(float(by_views["item"].rest_z(rot, plane)), 5)],
                       f3_quat=[round(float(v), 6) for v in geo.matrix_quat(rot)])
            return out
        out.update(f3_heading=round(best["heading"], 2), f3_instance=best["item"].name, f3_pos=[round(float(v), 5) for v in best["pos"]],
                   f3_quat=[round(float(v), 6) for v in geo.matrix_quat(best["rot"])], f3_iou=round(best["iou"], 3), f3_total=round(best["total"], 3), f3_views=best["views"],
                   f3_tumbled=bool(best.get("tumbled")), front_margin=None if opposite is None else round(best["total"] - opposite["total"], 3))
        return out
