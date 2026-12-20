"""locate: one observation of one object, asked for by a program between its actions. Not a state that can be read at any time, and
nothing here judges whether a rule is met: the program decides when to read (arms away, held still), whether a reading is good enough
and whether to read again, and verifies what it did through interaction. experiments/review-ladder/perception/README.md, 第二轮更正.

``yaw`` holds both ways round with their match scores; which one to believe is the program's call. ``confidence`` speaks for the position.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import pose_geometry as geo
from . import pose_shape_fit as shape
from .pose_library import CLASS_OF
from .pose_provider import BOX_WALL, NEAR_M, PerceptionPoseProvider, Track, _centroid
from .pose_still import StillReader

FIT_LOW, FIT_HIGH = 0.4, 0.8  # silhouette IoU that counts as no fit and as a full one
VISIBLE_HIGH = 0.8  # share of the predicted silhouette left unblocked from which the view is as good as whole
AGREE_WITHIN = 0.05  # instances whose match score is this close to the best are also possible answers
AGREE_M = 0.03  # how far those answers may lie from the best before the reading is worth nothing
FAR_SEPARATED = 0.05  # below this score difference a note says front and back are not told apart
ARROW_M = 0.05
LOOK_AT = 3
FLAT_FIT_LOW, FLAT_FIT_HIGH = 0.7, 0.9  # a colour mask follows the outline far more tightly than a SAM mask does
FLAT_SURE = 0.85  # below this another camera, or SAM's answer of which blob, gets a say
BOX_ROUGH = 0.6  # the box's confidence when its wall came from a cut, or part of the wall was hidden


def confidence_of(iou, visible, spread_m) -> float:
    fit = np.clip((iou - FIT_LOW) / (FIT_HIGH - FIT_LOW), 0.0, 1.0)
    seen = np.clip(visible / VISIBLE_HIGH, 0.0, 1.0)
    agree = np.clip(1.0 - spread_m / AGREE_M, 0.0, 1.0)
    return float(fit * seen * agree)


def _filled(mask) -> np.ndarray:
    """The outer outline of a mask, holes closed: what lies in the box is not the box's outside, but its footprint is."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    canvas = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(canvas, contours, -1, 1, cv2.FILLED)
    return canvas.astype(bool)


class FirstLook(PerceptionPoseProvider):
    """Learns the colours as the provider does, and from the same mask the T's for an outline."""

    def __init__(self, labels, library):
        super().__init__(labels, library)
        self.outlines: dict = {}

    def _learn_colour(self, label, mask):
        super()._learn_colour(label, mask)
        if label in self.colours:
            self.outlines[label] = self.colours[label]
        if CLASS_OF[label] == "t" and label in self.colours:
            ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            self.outlines[label] = shape.t_model(self.colours[label], self._lab("cam_head"), mask, ring)


class Locator(StillReader):
    """``observe`` once per observation, then ``locate`` for each object wanted. Between observations only a flat object's learned colour stays."""

    def __init__(self, labels, library):
        super().__init__(labels, library)
        self.scans: list = []
        self.detail: dict | None = None  # the last reading's parts, for calibration
        self.flat_colours: dict = {}  # the T's and pad's, from the first look that shows them
        self.exclude = None  # set per locate call only

    def observe(self, t, state, source, box_near=None):
        self.exclude = None
        self._first_look(t, state, source)
        self.begin(t, state, source)
        self.every_view, self.box_near, self.box_read = self.views, box_near, False

    def locate(self, label, cameras=None, near=None, crops=False, exclude=None) -> dict | None:
        self.views = self.every_view if cameras is None else {cam: self.every_view[cam] for cam in cameras if cam in self.every_view}
        self.detail = None
        # pack (2026-11-02, batches v12-r2 and r3: car read where the shoe is, hammer where the toothbrush is): places already
        # read as other objects; this label's masks centred there are skipped (StillReader._doubtful). None: as before
        self.exclude = None if not exclude else [np.asarray(p, dtype=float)[:2] for p in exclude]
        if not self.views:
            return None
        near = None if near is None else np.asarray(near, dtype=float)
        known = self._read_known_shape(label, near, crops)
        if known is not None or label in self.flat_colours:  # its colour known and no outline there: not in sight. SAM would answer anyway, with some other thing and full confidence
            return known
        self._read_box(label)
        self.scans = []
        reading, near = self._read_somewhere(label, near)
        if reading is None or reading.get("f3_views", 0) == 0:
            return None
        item = self.library.items[reading["f3_instance"]]
        rot, pos = geo.quat_matrix(reading["f3_quat"]), np.array(reading["f3_pos"])
        yaw = self._yaw_candidates(label, reading, near)
        visible = self._visible(item, rot, pos)
        spread = self._spread(reading, pos)
        margin = None if len(yaw) < 2 else yaw[0]["score"] - yaw[1]["score"]
        middle = pos + rot @ (0.5 * (item.vertices.min(axis=0) + item.vertices.max(axis=0)))
        out = dict(pos=[round(float(v), 5) for v in pos], center=[round(float(v), 5) for v in middle], yaw=yaw, confidence=round(confidence_of(reading["f3_iou"], visible, spread), 3), views=reading["f3_views"], instance=reading["f3_instance"],
                   note=self._note(label, reading, visible, spread, margin))
        if crops:
            out["crops"] = self._crops(item, rot, pos, yaw)
        self.detail = dict(iou=reading["f3_iou"], visible=round(visible, 3), spread_m=round(spread, 4), margin=None if margin is None else round(margin, 3), tumbled=bool(reading.get("f3_tumbled")), quat=reading["f3_quat"], table=reading.get("table"), masks_in=reading["views"])
        return out

    # ------------------------------------------------------------------------------------------ the shapes known to the millimetre, from colour alone

    def _first_look(self, t, state, source):
        flat = [label for label in self.labels if CLASS_OF[label] in ("t", "t_cushion") and label not in self.flat_colours]
        if not flat or not hasattr(source, "image"):
            return
        look = FirstLook(flat, self.library)
        look.step(t, state, source)
        self.flat_colours.update(look.outlines)

    def _image(self, cam):
        return self.source.image(cam) if hasattr(self.source, "image") else None

    def _read_known_shape(self, label, near, crops) -> dict | None:
        cls = CLASS_OF[label]
        if cls == "t":
            return self._read_t(label, near, crops)
        if cls == "t_cushion":
            return self._read_pad(label, crops)
        if cls == "box":
            return self._read_box_wall(label, crops)
        return None

    def _t_in(self, cam, near):
        image, model = self._image(cam), self.flat_colours.get("t")
        return None if image is None or model is None else shape.read_t(self.views[cam], image, model, near=near)

    def _read_t(self, label, near, crops):
        """The head camera first; the wrists only when it does not settle it. A flat prism of known size needs no second view for its height."""
        fits, best_cam = {}, None
        for cam in sorted(self.views, key=lambda c: c != "cam_head"):
            fits[cam] = self._t_in(cam, near)
            if fits[cam] is not None and (best_cam is None or fits[cam]["iou"] > fits[best_cam]["iou"]):
                best_cam = cam
            if best_cam is not None and fits[best_cam]["iou"] >= FLAT_SURE:
                break
        if (best_cam is None or fits[best_cam]["iou"] < FLAT_SURE) and "cam_head" in self.views and near is None:
            masks = sorted(self._doubtful(label, "cam_head"), key=lambda x: -x[1])
            hit = None if not masks else self.views["cam_head"].on_plane(*_centroid(masks[0][0]), shape.T_TOP)
            again = None if hit is None else self._t_in("cam_head", hit[:2])
            if again is not None and (best_cam is None or again["iou"] > fits[best_cam]["iou"] - 0.05):
                fits["cam_head"], best_cam = again, "cam_head"
        if best_cam is None:
            return None
        views = sum(1 for f in fits.values() if f is not None and f["iou"] >= FLAT_SURE)
        return self._flat_reading(label, fits[best_cam], best_cam, geo.TABLE_Z + 0.0075, max(views, 1), crops)

    def _read_pad(self, label, crops):
        """From the head camera, with the T's silhouette taken out. With the T on the pad little of the pad shows: read it before the T gets there and remember it."""
        model = self.flat_colours.get(label)
        if model is None or "cam_head" not in self.views or self._image("cam_head") is None:
            return None
        t = self._t_in("cam_head", None)
        fit = shape.read_pad(self.views["cam_head"], self._image("cam_head"), model, t if t is not None and t["iou"] >= FLAT_SURE else None)
        return None if fit is None else self._flat_reading(label, fit, "cam_head", geo.TABLE_Z, 1, crops)

    def _flat_reading(self, label, fit, cam, z, views, crops) -> dict:
        pos = [round(fit["x"], 5), round(fit["y"], 5), round(z, 5)]
        other = fit["other"]
        yaw = [dict(deg=round(fit["deg"], 2), score=round(fit["iou"], 3), pos=pos),
               dict(deg=round(geo.wrap(fit["deg"] + 180.0), 2), score=0.0, pos=pos) if other is None else dict(deg=round(other["deg"], 2), score=round(other["iou"], 3), pos=[round(other["x"], 5), round(other["y"], 5), round(z, 5)])]
        fitted = float(np.clip((fit["iou"] - FLAT_FIT_LOW) / (FLAT_FIT_HIGH - FLAT_FIT_LOW), 0.0, 1.0))
        confidence = fitted * float(np.clip(fit["visible"] / VISIBLE_HIGH, 0.0, 1.0))
        parts = []
        if fit["iou"] < FLAT_SURE:
            parts.append(f"weak outline fit {fit['iou']:.2f}")
        if fit["visible"] < VISIBLE_HIGH:
            parts.append(f"{(1.0 - fit['visible']) * 100:.0f}% of it hidden in {cam}")
        item = next(i for i in self.library.items.values() if i.cls == CLASS_OF[label])
        out = dict(pos=pos, center=pos, yaw=yaw, confidence=round(confidence, 3), views=views, instance=item.name, note="; ".join(parts) or "clear")
        rot = geo.rz(fit["deg"])
        if crops:
            out["crops"] = self._crops(item, rot, np.array(pos), yaw)
        self.detail = dict(iou=round(fit["iou"], 3), visible=fit["visible"], spread_m=0.0, margin=None if other is None else round(fit["iou"] - other["iou"], 3), tumbled=False, quat=geo.matrix_quat(rot), table=None, masks_in=None, camera=cam, ratio=fit["ratio"], px=fit["px"])
        return out

    def _read_box_wall(self, label, crops):
        if "cam_head" not in self.views or self._image("cam_head") is None:
            return None
        masks = sorted(self.source.masks("box", "cam_head"), key=lambda x: -x[1])
        wall = shape.read_box(self.views["cam_head"], self._image("cam_head"), masks[0][0] if masks else None)
        if wall is None:
            return None
        whole = wall["how"] == "colour" and shape.WALL_SPAN[0] <= wall["span"] <= shape.WALL_SPAN[1]
        confidence = 1.0 if whole else BOX_ROUGH
        heading = geo.wrap(wall["along_deg"] + 180.0)  # the box's y axis, as the wall's far side lies along its +x
        pos = [round(wall["x"], 5), round(wall["y"], 5), round(geo.TABLE_Z, 5)]
        yaw = [dict(deg=round(heading, 2), score=confidence, pos=pos), dict(deg=round(wall["along_deg"], 2), score=confidence, pos=pos)]
        item = next(i for i in self.library.items.values() if i.cls == "box")
        rot = geo.rz(wall["along_deg"] + 90.0)
        out = dict(pos=pos, center=[round(float(v), 5) for v in np.array(pos) + rot @ (0.5 * (item.vertices.min(axis=0) + item.vertices.max(axis=0)))], yaw=yaw, confidence=confidence, views=1, instance=item.name,
                   note=(f"box footprint fitted to the {wall['how'][:-4]} region's lowest points (no near wall), {wall['fit_points']} of {wall['fit_of']} within {wall['fit_mm']} mm" if wall.get("fitted") else
                         f"near wall from {wall['how']}, span {wall['span'] * 1000:.0f} mm; " + ("taken to be a short wall (the box covers its pixels better turned)" if wall.get("turned") else "taken to be a long wall")))
        if crops:
            out["crops"] = self._crops(item, rot, np.array(pos), yaw)
        self.detail = dict(iou=None, visible=None, spread_m=0.0, margin=None, tumbled=False, quat=geo.matrix_quat(rot), table=None, masks_in=None, camera="cam_head", how=wall["how"], span=wall["span"],
                           **{k: wall[k] for k in ("long_iou", "short_iou", "turned", "fit_points", "fit_of", "fit_mm") if k in wall})
        return out

    # ------------------------------------------------------------------------------------------ what a reading leans on

    def _read_somewhere(self, label, near):
        """With no position from the program, each of the head camera's likeliest places in turn: SAM's first mask is often another object."""
        if near is not None or label in self.colours or "cam_head" not in self.views:
            return self.read_object(label, near), near
        best, where = None, None
        for mask, _ in sorted(self._doubtful(label, "cam_head"), key=lambda x: -x[1])[:LOOK_AT]:
            hit = self.views["cam_head"].on_plane(*_centroid(mask), geo.TABLE_Z + 0.03)
            if hit is None or (where is not None and any(np.linalg.norm(hit[:2] - w[:2]) < NEAR_M / 2.0 for w in where)):
                continue
            where = (where or []) + [hit]
            reading = self.read_object(label, hit)
            if reading is not None and (best is None or reading.get("f3_total", -9.0) > best[0].get("f3_total", -9.0)):
                best = (reading, hit)
        return best if best is not None else (self.read_object(label, None), None)

    def _read_box(self, label):
        """What an object inside the box rests on and is hidden by, from this same observation."""
        if self.box_read or label == "box" or "box" not in self.labels:
            return
        self.box_read = True
        wall = self._read_box_wall("box", False)
        if wall is not None:
            item = next(i for i in self.library.items.values() if i.cls == "box")
            self.tracks["box"] = Track("box", item, geo.quat_matrix(self.detail["quat"]), np.array(wall["pos"]), 1.0, "observation")
            self.detail = None
            return
        reading, _ = self._read_somewhere("box", self.box_near)
        if reading is not None and reading.get("f3_views", 0) > 0:
            item = self.library.items[reading["f3_instance"]]
            self.tracks["box"] = Track("box", item, geo.quat_matrix(reading["f3_quat"]), np.array(reading["f3_pos"]), 1.0, "observation")

    def _plane_of(self, label, near):
        if near is None and label != "box" and "box" in self.tracks and "cam_head" in self.views:
            found = sorted(self._doubtful(label, "cam_head"), key=lambda x: -x[1])
            if found:
                near = self.views["cam_head"].on_plane(*_centroid(found[0][0]), geo.TABLE_Z + 0.03)
        return super()._plane_of(label, near)

    def _view_masks(self, label, cam, near, plane_z):
        masks = super()._view_masks(label, cam, near, plane_z)
        return [_filled(m) for m in masks] if CLASS_OF[label] == "box" else masks

    def _heading_of(self, label, rot, item) -> float:
        if CLASS_OF[label] == "box":
            return geo.heading(rot @ np.array([0.0, 1.0, 0.0]))
        return super()._heading_of(label, rot, item)

    def _scan(self, item, attitude_key, attitude, rasters, metres, centre):
        out = super()._scan(item, attitude_key, attitude, rasters, metres, centre)
        self.scans += out
        return out

    # ------------------------------------------------------------------------------------------ the fields

    def _yaw_candidates(self, label, reading, near) -> list:
        cls = CLASS_OF[label]
        if cls == "bowl":
            return []
        best = dict(deg=reading["f3_heading"], score=round(max(reading["f3_total"], 0.0), 3), pos=reading["f3_pos"])
        flat = [h for sides in (reading.get("table") or {}).values() for h in sides if abs(geo.wrap(h["heading"] - best["deg"])) > 90.0]
        if flat:
            other = max(flat, key=lambda h: h["total"])
            return [best, dict(deg=other["heading"], score=round(max(other["total"], 0.0), 3), pos=other["pos"])]
        other = self._opposite_of_flat(label, reading, near) if "table" not in reading else None
        if other is None:
            return [best, dict(deg=round(geo.wrap(best["deg"] + 180.0), 2), score=0.0, pos=reading["f3_pos"])]
        return [best, other]

    def _opposite_of_flat(self, label, reading, near):
        """A flat object's outline has no table of instances: the scan's best the other way round, refined as the reading was."""
        turned = [s for s in self.scans if abs(geo.wrap(s["yaw"] - self._scan_yaw(label, reading))) > 150.0]
        if not turned:
            return None
        plane = self._plane_of(label, near)
        item = turned[0]["item"]
        height = float(np.ptp((item.vertices @ next(iter(item.places.values())).T)[:, 2]))
        masks = {cam: self._view_masks(label, cam, near, plane + 0.5 * height) for cam in self.views}
        hypothesis = self._hypothesis(label, max(turned, key=lambda s: s["score"]), 0.0, masks, plane, ((0.002, 1.0), (0.0005, 0.3)))
        if hypothesis is None:
            return None
        return dict(deg=round(hypothesis["heading"], 2), score=round(max(hypothesis["total"], 0.0), 3), pos=[round(float(v), 5) for v in hypothesis["pos"]])

    def _scan_yaw(self, label, reading) -> float:
        """The reading's yaw in the scans' terms: the attitude's own rotation taken out."""
        rot = geo.quat_matrix(reading["f3_quat"])
        scan = self.scans[0]
        return geo.heading(rot @ np.linalg.inv(scan["attitude"]) @ np.array([1.0, 0.0, 0.0]))

    def _visible(self, item, rot, pos) -> float:
        cam = "cam_head" if "cam_head" in self.views else next(iter(self.views))
        view = self.views[cam]
        bounds = geo.mesh_bounds(view, item.vertices, rot, pos)
        if bounds is None:
            return 0.0
        crop = geo.Crop(*bounds)
        sil = geo.silhouette(view, item.vertices, item.faces, rot, pos, crop)
        if not sil.any():
            return 0.0
        blocked = crop.cut(self.robot[cam])
        if item.cls != "box" and self._in_box_xy(pos):
            blocked = blocked | crop.cut(self._walls_in_front(cam, pos))
        return 1.0 - float((sil & blocked).sum()) / float(sil.sum())

    def _walls_in_front(self, cam, pos):
        """The box walls nearer to this camera than the object: only they can hide it."""
        box = self.tracks["box"]
        view = self.views[cam]
        hx, hy, h = BOX_WALL
        out = np.zeros(geo.SHAPE, dtype=bool)
        whole = geo.Crop(0, geo.SHAPE[0], 0, geo.SHAPE[1])
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        here = float(view.project(np.asarray(pos)[None])[2][0])
        for (x0, y0), (x1, y1) in (((-hx, -hy), (hx, -hy)), ((hx, -hy), (hx, hy)), ((hx, hy), (-hx, hy)), ((-hx, hy), (-hx, -hy))):
            v = np.array([[x0, y0, 0.003], [x1, y1, 0.003], [x1, y1, h], [x0, y0, h]])
            depth = view.project(v @ box.rot.T + box.pos)[2]
            if (depth > 0.03).all() and float(depth.mean()) < here:
                out |= geo.silhouette(view, v, faces, box.rot, box.pos, whole)
        return out

    @staticmethod
    def _spread(reading, pos) -> float:
        """How far apart the near-best instances put the object."""
        flat = [h for sides in (reading.get("table") or {}).values() for h in sides]
        close = [h for h in flat if h["total"] >= reading["f3_total"] - AGREE_WITHIN]
        return max((float(np.linalg.norm((np.array(h["pos"]) - pos)[:2])) for h in close), default=0.0)

    @staticmethod
    def _note(label, reading, visible, spread, margin) -> str:
        parts = []
        if reading["f3_views"] < 2:
            parts.append(f"only {reading['f3_views']} view fits")
        if reading["f3_iou"] < FIT_HIGH - 0.2:
            parts.append(f"weak silhouette fit {reading['f3_iou']:.2f}")
        if visible < VISIBLE_HIGH:
            parts.append(f"{(1.0 - visible) * 100:.0f}% of it hidden from the head camera")
        if spread > AGREE_M / 3.0:
            parts.append(f"near-best instances disagree by {spread * 1000:.0f} mm")
        if margin is not None and margin < FAR_SEPARATED and CLASS_OF[label] != "box":  # the box looks the same both ways round
            parts.append("front and back not told apart")
        if reading.get("f3_tumbled"):
            parts.append("may lie tumbled: yaw not meaningful")
        return "; ".join(parts) or "clear"

    def _crops(self, item, rot, pos, yaw) -> dict:
        """Per camera a window on the object with the candidates drawn: green the best, red the other. For a model or a log."""
        out = {}
        for cam, view in self.views.items():
            image = self.source.image(cam) if hasattr(self.source, "image") else None
            bounds = geo.mesh_bounds(view, item.vertices, rot, pos, pad=40)
            if image is None or bounds is None:
                continue
            canvas = image.copy()
            for candidate, colour in zip(yaw, ((0, 220, 0), (230, 40, 40))):
                turn = np.deg2rad(candidate["deg"])
                r, c, d = view.project(np.array([pos, pos + ARROW_M * np.array([np.cos(turn), np.sin(turn), 0.0])]))
                if (d > 0.03).all():
                    cv2.arrowedLine(canvas, (int(c[0]), int(r[0])), (int(c[1]), int(r[1])), colour, 1, cv2.LINE_AA, tipLength=0.25)
            out[cam] = canvas[bounds[0]:bounds[1], bounds[2]:bounds[3]]
        return out
