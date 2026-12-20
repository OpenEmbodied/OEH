"""pour_liquid_into_cup's objects for locate (experiments/review-ladder/pour/README.md): the labels ``bottle`` and ``cup`` on the perception line's Locator, unchanged.

A new task brings its own objects here instead of editing the shared core (main node 2026-11-02): ``register`` adds the two labels to the class table and the SAM3 prompts
the Locator and the locate service already read, and the shapes come from a library of their own (experiments/review-ladder/pour/perception/extract_pour_assets.py, then
the perception line's build_library.py): the bottle's four instances as class ``bottle``; the twenty mugs and the goblet as one class ``cup``, so the fitted instance says
which kind of cup was seen (``cup_kind_of``). A reading is the Locator's (pos, center, yaw candidates with their scores, confidence, views, instance, note) plus ``top``,
the fitted template's rim centre (a cup's mouth centre at its rim height), and ``kind`` (mug, goblet or bottle). ``near``'s z above an object's resting height
(by more than LIFTED_MIN_M) asks whether it was lifted about there: the search runs standing and at heights round it (LIFT_BAND_M), and the reading says which fitted
(``lifted_m``, ``heights``), so a program that lifted a held bottle reads it, and learns whether it came along, without a fit that assumes it still stands.

    python -m oeh_policy.perception.pour_locate --socket S --sam3-checkpoint C --library DIR    (the locate service with these labels)

Since D3 (row ``perception.locate.pour``) this module is the locator's body only: ``locator_class(Locator, confidence_of)`` builds
``PourLocator`` on the base class and the confidence rule it is given, and the module imports neither the default provider
(``pose_*``) nor the locate service. The Provider ``oeh_policy.perception.locate_pour`` hands it the default ``pose_locate.Locator``
and ``confidence_of`` (``locator()``), adds the labels to the shared tables (``register()``) and runs the service (``main()``).
``register``, ``pour_locator`` and ``main`` here forward to it, so the command above and the review-ladder scripts (pour_fit.py,
h100_equiv.py) work as before.
"""
from __future__ import annotations

import numpy as np

CLASSES = {"bottle": "bottle", "cup": "cup"}
PROMPTS = {"bottle": ("bottle", "wine bottle"), "cup": ("mug", "cup", "wine glass")}
LABELS = ("bottle", "cup")


def register() -> None:
    """Add the labels; a label already there with another meaning is an error, not overwritten (the Provider's ``locate_pour.register``)."""
    from .locate_pour import register as provider_register
    provider_register()


def cup_kind_of(reading) -> str | None:
    """'goblet' or 'mug' from a cup reading's fitted instance; None without one."""
    instance = (reading or {}).get("instance") or ""
    return "goblet" if instance.startswith("goblet") else ("mug" if instance.startswith("mug") else None)


# ---------------------------------------------------------------------------------------------- standing objects of known shape

MASK_MIN = 0.3  # SAM3's score below which a candidate is not the object (R08's frames: the object 0.90..0.95, the rest under 0.13)
COARSE_M, COARSE_STEPS = 0.008, 6  # the xy search round the mask's foot on the table: +-4.8 cm
FINE_M, FINE_STEPS = 0.002, 4
YAW_STEP_DEG = 30.0  # a mug's handle side
KEEP = 3  # instances carried from the coarse search to the fine one
VIEW_FITS = 0.5  # a camera whose silhouette IoU reaches this counts as a view that fits
LIFTED_MIN_M = 0.015  # near's z this far above an object's resting origin height: also search lifted round it
LIFT_BAND_M = (-0.04, -0.02, 0.0, 0.02, 0.04)  # ... at these offsets from it (a hand may have lifted it before the program's own lift: R08's OpenWAM, 2.6 cm)
LIFT_FINE_M = 0.005  # the best lifted height refined by this either way


TOP_BAND_M = 0.004  # the template's vertices this close to its highest point make its rim (a cup's mouth, the bottle's lip)


def _top(item):
    """The middle of the template's top rim in its own frame: a cup's mouth centre at its rim height, the bottle's mouth."""
    v = item.vertices
    ring = v[v[:, 2] >= v[:, 2].max() - TOP_BAND_M]
    return np.array([0.5 * (ring[:, 0].min() + ring[:, 0].max()), 0.5 * (ring[:, 1].min() + ring[:, 1].max()), float(v[:, 2].max())])


def _iou(sil, mask, unknown):
    known = ~unknown
    union = ((sil | mask) & known).sum()
    return float(((sil & mask) & known).sum()) / float(union) if union else 0.0


def locator_class(Locator, confidence_of):
    """``PourLocator`` on the base class it is given (the default ``pose_locate.Locator``, handed in by the Provider ``locate_pour``),
    with ``confidence_of(iou, visible, spread_m)`` that base's confidence rule."""
    from . import pose_geometry as geo

    class PourLocator(Locator):
        """The Locator with the bottle and the cup read as standing on the table, by their own reading (the generic search fits a tall bottle lying down): SAM3's best mask in each
        camera, the template upright at its resting height, searched in x, y (and a mug's yaw) for the silhouette IoU in the head camera, the robot's pixels left out."""

        def locate(self, label, cameras=None, near=None, crops=False):
            if label not in CLASSES:
                return super().locate(label, cameras, near, crops)
            self.views = self.every_view if cameras is None else {cam: self.every_view[cam] for cam in cameras if cam in self.every_view}
            self.detail = None
            return self._read_standing(label, None if near is None else np.asarray(near, dtype=float)) if self.views else None

        def _best_mask(self, label, cam):
            found = sorted(self.source.masks(label, cam), key=lambda x: -x[1])
            return found[0][0] if found and found[0][1] >= MASK_MIN else None

        def _fit(self, item, rot, xy, mask, crop, cam, lift=0.0):
            pos = np.array([xy[0], xy[1], item.rest_z(rot) + lift])
            return _iou(geo.silhouette(self.views[cam], item.vertices, item.faces, rot, pos, crop), crop.cut(mask), crop.cut(self.robot[cam]))

        def _search(self, item, rot, centre, mask, crop, cam, step, steps, lift=0.0):
            best = (-1.0, centre)
            for i in range(-steps, steps + 1):
                for j in range(-steps, steps + 1):
                    xy = (centre[0] + i * step, centre[1] + j * step)
                    score = self._fit(item, rot, xy, mask, crop, cam, lift)
                    if score > best[0]:
                        best = (score, xy)
            return best

        def _read_standing(self, label, near):
            cam = "cam_head"
            if cam not in self.views:
                return None
            mask = self._best_mask(label, cam)
            if mask is None:
                return None
            rows, cols = np.nonzero(mask)
            foot = self.views[cam].on_plane(float(rows.max()), float(cols.mean()), geo.TABLE_Z)  # the nearest point of its base, about a radius in front of the axis
            start = np.asarray(near[:2], dtype=float) if near is not None else (None if foot is None else foot[:2] + np.array([0.0, 0.03]))
            if start is None:
                return None
            crop = geo.bbox_crop((rows, cols), 40)
            unique = {}
            for item in self.library.of_label(label):
                unique.setdefault((len(item.vertices), round(float(np.ptp(item.vertices[:, 0])), 4), round(float(np.ptp(item.vertices[:, 2])), 4)), item)
            ranked = []
            for item in unique.values():
                rot = item.places.get("up", np.eye(3))
                lifted = None if near is None or len(near) < 3 else float(near[2]) - item.rest_z(rot)
                band = () if lifted is None or lifted <= LIFTED_MIN_M else tuple(lifted + d for d in LIFT_BAND_M if lifted + d > LIFTED_MIN_M)
                for lift in (0.0,) + band:
                    score, xy = self._search(item, rot, start, mask, crop, cam, COARSE_M, COARSE_STEPS, lift)
                    ranked.append((score, item, rot, xy, lift))
            ranked.sort(key=lambda r: -r[0])
            fitted = []
            for score, item, rot, xy, lift in ranked[:KEEP * (2 if any(r[4] for r in ranked) else 1)]:  # both heights carried when both were searched
                yaws = np.arange(0.0, 360.0, YAW_STEP_DEG) if item.name.startswith("mug") else (0.0,)
                turned = max(((self._fit(item, geo.rz(deg) @ rot, xy, mask, crop, cam, lift), deg) for deg in yaws), key=lambda t: t[0])
                r = geo.rz(turned[1]) @ rot
                score, xy = self._search(item, r, xy, mask, crop, cam, FINE_M, FINE_STEPS, lift)
                if lift:  # the height refined too
                    for dz in (-LIFT_FINE_M, LIFT_FINE_M):
                        if lift + dz > LIFTED_MIN_M:
                            s2, xy2 = self._search(item, r, xy, mask, crop, cam, FINE_M, 2, lift + dz)
                            if s2 > score:
                                score, xy, lift = s2, xy2, lift + dz
                fitted.append((score, item, r, xy, turned[1], lift))
            fitted.sort(key=lambda r: -r[0])
            score, item, rot, xy, deg, lift = fitted[0]
            heights = {}
            for f in ranked:
                key = "lifted" if f[4] else "table"
                heights[key] = max(heights.get(key, -1.0), round(f[0], 3))  # the coarse search's best at each height
            pos = np.array([xy[0], xy[1], item.rest_z(rot) + lift])
            views = 0
            for other in self.views:
                m = mask if other == cam else self._best_mask(label, other)
                bounds = None if m is None else geo.mesh_bounds(self.views[other], item.vertices, rot, pos, pad=20)
                if bounds is not None and _iou(geo.silhouette(self.views[other], item.vertices, item.faces, rot, pos, geo.Crop(*bounds)), geo.Crop(*bounds).cut(m),
                                               geo.Crop(*bounds).cut(self.robot[other])) >= VIEW_FITS:
                    views += 1
            spread = max((float(np.linalg.norm(np.asarray(f[3]) - np.asarray(xy))) for f in fitted[1:] if f[0] >= score - 0.05 and f[5] == lift), default=0.0)
            visible = self._visible(item, rot, pos)
            others = [f for f in fitted[1:] if f[1].name.split("_")[0] != item.name.split("_")[0]]
            if len(heights) == 2 and abs(heights["lifted"] - heights["table"]) < 0.03:
                parts_height = "lifted and standing fit alike"
            else:
                parts_height = None
            kind_margin = None if not others else round(score - others[0][0], 3)
            yaw = [dict(deg=round(geo.wrap(deg), 1), score=round(score, 3), pos=[round(float(v), 5) for v in pos])]
            if item.name.startswith("mug"):  # the handle's other side, scored as the search found it
                back = self._fit(item, geo.rz(180.0) @ rot, xy, mask, crop, cam, lift)
                yaw.append(dict(deg=round(geo.wrap(deg + 180.0), 1), score=round(back, 3), pos=yaw[0]["pos"]))
            parts = []
            if score < 0.7:
                parts.append(f"weak silhouette fit {score:.2f}")
            if views < 2:
                parts.append(f"only {views} view fits")
            if visible < 0.8:
                parts.append(f"{(1.0 - visible) * 100:.0f}% of it hidden from the head camera")
            if spread > 0.01:
                parts.append(f"near-best instances disagree by {spread * 1000:.0f} mm")
            if kind_margin is not None and kind_margin < 0.03:
                parts.append("mug and goblet not told apart")
            if parts_height:
                parts.append(parts_height)
            self.detail = dict(iou=round(score, 3), visible=round(visible, 3), spread_m=round(spread, 4), margin=kind_margin, tumbled=False, quat=geo.matrix_quat(rot),
                               table=None, masks_in=None, camera=cam, ranked=[(f[1].name, round(f[0], 3)) for f in fitted])
            middle = pos + rot @ (0.5 * (item.vertices.min(axis=0) + item.vertices.max(axis=0)))
            return dict(pos=[round(float(v), 5) for v in pos], center=[round(float(v), 5) for v in middle], top=[round(float(v), 5) for v in pos + rot @ _top(item)], kind=cup_kind_of({"instance": item.name}) or label, lifted_m=round(float(lift), 4), heights=heights, yaw=yaw,
                        confidence=round(confidence_of(score, visible, spread), 3), views=max(views, 1), instance=item.name, note="; ".join(parts) or "clear")

    return PourLocator


def pour_locator(labels, library):
    """A ``PourLocator`` on the default Locator (the Provider's ``locate_pour.locator()``)."""
    from .locate_pour import locator
    return locator()(labels, library)


def main() -> None:
    """The locate service with these labels (the Provider's ``locate_pour.main``)."""
    from .locate_pour import main as provider_main
    provider_main()


if __name__ == "__main__":
    main()
