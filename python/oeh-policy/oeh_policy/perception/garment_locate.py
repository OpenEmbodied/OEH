"""fold_clothes' garment locate (experiments/review-ladder/L3N/round6-fix-design.md, fold F1): the garment as the head camera sees it, from
the observation only. A SAM3 mask of the garment (prompts below, rebuilt from its box by the service) -> an opening and its largest piece ->
pixels back-projected onto the cloth plane (pose_geometry.head_view, the public camera) -> the garment's own axes, fixed at this attempt's
first sure reading (the service primes it at the episode's first observation, review.rescue_skills.locate.prime_label) -> per side, how far
the garment reaches along the sleeve axis and where its farthest end (the cuff) lies.

The reading's ``garment``: ``sides`` {left, right: reach_m, tip_xy}, ``hem`` {left, right: corner_xy (the hem band's farthest points down
and out on that side), across_m; low_m} (fold F2, round 7), ``y_span`` (hem to collar along the garment's second axis), ``area_px``,
``frame`` (centre, ax toward the robot's right, ay toward the collar: the first reading's) and ``first`` (that reading's reach per side and
y_span). Ported from the scripted skill's reader (fold-f1/garment.py, v3 trials 2026-11-03: cuff read 1.3-3.1 cm from the truth's sleeve
point, the large garment's turned-back cuff excepted); the one change is that the clutter rule keeps to the first reading's mask bounds instead
of SAM3's box. No truth, no task check.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import pose_geometry as geo

PROMPTS = {"garment": ["clothes", "shirt"]}
LABELS = ("garment",)
ZC = 0.772            # table 0.765 + cloth: where head pixels of the garment are back-projected
TIP_BAND_M = 0.04     # the cuff: garment points within this of the farthest one
OPEN_PX = 7           # opening kernel of _clean
NEAR_FIRST_PX = 40    # a later mask is the garment only when its centre is within the first reading's bounds widened by this (clutter)
HEM_BAND_M = 0.08     # the hem: garment points within this of the lowest one along the garment's second axis (a 4 cm tilt fits)
CORNER_M = 0.02       # a hem corner: hem points within this of the farthest one down and out on a side


def _clean(mask):
    """Drop thin pieces the colour rule lets in (a wood table's grain at the box edge): an opening, then the largest piece."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if count < 2:
        return mask
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _bounds(mask):
    rows, cols = np.nonzero(mask)
    return [int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1]


def _r(v, digits=4):
    return [round(float(x), digits) for x in v]


class GarmentLocator:
    def __init__(self, labels=LABELS):
        self.labels = tuple(labels)
        self.detail: dict | None = None
        self.ref: dict | None = None    # the first sure reading's bounds, centre and axes
        self.first: dict | None = None  # that reading's reach per side and y_span
        self.source, self.t = None, None
        self.view = geo.head_view()

    def observe(self, t, state, source, box_near=None):
        self.t, self.source = t, source

    def _mask(self):
        if not hasattr(self.source, "masks"):
            return None, None
        for mask, score in sorted(self.source.masks("garment", "cam_head"), key=lambda ms: -ms[1]):
            mask = np.asarray(mask, bool)
            if not mask.any():
                continue
            if self.ref is not None:  # clutter on random tables: keep to the garment's first footprint
                r0, c0, r1, c1 = _bounds(mask)
                a0, b0, a1, b1 = self.ref["bounds"]
                if not (a0 - NEAR_FIRST_PX <= (r0 + r1) / 2 <= a1 + NEAR_FIRST_PX and b0 - NEAR_FIRST_PX <= (c0 + c1) / 2 <= b1 + NEAR_FIRST_PX):
                    continue
            return _clean(mask), score
        return None, None

    def locate(self, label, cameras=None, near=None, crops=False) -> dict | None:
        self.detail = None
        if label != "garment":
            self.detail = {"note": f"this locate reads only {list(self.labels)}"}
            return None
        mask, score = self._mask()
        if mask is None:
            self.detail = {"camera": "cam_head", "note": "no garment mask"}
            return None
        rows, cols = np.nonzero(mask)
        xy = np.array([self.view.on_plane(r, q, ZC)[:2] for r, q in zip(rows[::2], cols[::2])])
        if self.ref is None:
            center = xy.mean(0)
            _, _, vt = np.linalg.svd(xy - center, full_matrices=False)
            ax = vt[0] if abs(vt[0][0]) >= abs(vt[0][1]) else vt[1]
            ax = ax if ax[0] > 0 else -ax  # along the sleeve span, toward the robot's right
            self.ref = {"bounds": _bounds(mask), "center": center, "ax": ax, "ay": np.array([-ax[1], ax[0]]), "t": self.t}  # ay: toward the collar
        cen, ax, ay = self.ref["center"], self.ref["ax"], self.ref["ay"]
        g = np.stack([(xy - cen) @ ax, (xy - cen) @ ay], 1)
        sides = {}
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            ext = sgn * g[:, 0]
            k = int(np.argmax(ext))
            band = np.abs(ext - ext[k]) < TIP_BAND_M
            sides[side] = {"reach_m": round(float(ext[k]), 4), "tip_xy": _r(xy[band].mean(0))}
        hem = {}
        low = g[:, 1] < g[:, 1].min() + HEM_BAND_M  # the hem's band, above it a sleeve that is out
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            # a hem corner: the band's farthest points down and out (45 degrees between the garment's axes). Round 7 v2: a 3 cm band's
            # outer end read a tilted hem's higher corner 4 cm in (standard g1: the first reading's axes 16 degrees off the garment's)
            ext = sgn * g[low, 0] - g[low, 1]
            corner = ext > ext.max() - CORNER_M
            hem[side] = {"corner_xy": _r(xy[low][corner].mean(0)), "across_m": round(float((sgn * g[low][corner, 0]).mean()), 4)}
        hem["low_m"] = round(float(g[:, 1].min()), 4)
        y_span = _r([g[:, 1].min(), g[:, 1].max()])
        if self.first is None:
            self.first = {"t": self.t, "reach_m": {s: sides[s]["reach_m"] for s in sides}, "y_span": y_span, "area_px": int(mask.sum())}
        mid = xy.mean(0)
        self.detail = {"camera": "cam_head", "score": round(float(score), 3), "first_t": self.first["t"]}
        return {"pos": [round(float(mid[0]), 4), round(float(mid[1]), 4), ZC], "confidence": round(float(score), 3), "views": ["cam_head"],
                "note": f"garment axes from t={self.ref['t']}",
                "garment": {"sides": sides, "hem": hem, "y_span": y_span, "area_px": int(mask.sum()),
                            "frame": {"center": _r(cen), "ax": _r(ax, 6), "ay": _r(ay, 6), "t": self.ref["t"]}, "first": dict(self.first)}}
