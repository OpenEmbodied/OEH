"""arrange_largest_number's digits and pads, read from colour and known outline: the perception line's way for the T and its pad
(pose_locate.Locator._read_t / _read_pad, pose_shape_fit), extended to holed outlines and to which digit it is. A new file: the
public core (pose_locate, the locate service) is not changed.

What a reading is, as pose_locate's: one observation, asked for by a program between actions. ``pos`` is the object's root (the
middle of its bounding box), ``yaw`` its x axis' heading both ways round with match scores, ``confidence`` speaks for the
position, ``views`` is how many cameras fitted it. A digit's reading adds ``values``: each digit value's best match, face up or
down, which the program (or the model, reading the image) settles; 0, 1 and 8 cannot be told face up from face down by outline
and say so (``face_ambiguous``).

Shapes: the published assets' footprints (arrange_glyphs.json, from experiments/review-ladder/arrange/perception/extract_glyphs.py), every texture group sharing one geometry per value. Colours: learned
at a first look from a mask (SAM3's in the service, any mask in calibration), never fixed. No simulator, no truth.
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

from . import pose_geometry as geo
from . import pose_shape_fit as shape

GLYPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arrange_glyphs.json")

PAD_RADIUS, PAD_HALF = 0.04, 0.0025
FIT_LOW, FIT_HIGH = 0.55, 0.85  # outline IoU that counts as no fit and as a full one (a colour mask on a 20-pixel glyph)
VISIBLE_HIGH = 0.8
COARSE_KEEP = 4  # coarse starts refined in full
COARSE_FLOOR = 0.3  # no outline reaches this at the coarse pass: not a digit, nothing refined
RIVAL_M = 0.2  # another (value, face) this close to the best coarse score is refined too, from its second stage
FINE = ((0.002, 3.0, 2, 2), (0.001, 1.0, 1, 2), (0.0005, 0.5, 1, 1))  # (step m, step deg, steps each way m, steps each way deg)
FACE_SYMMETRIC = (0, 1, 8)  # their outline mirrored about x is itself, near enough: face down not told apart
REGION_PX = (12, 4000)
WRIST_REGION_PX = (300, 60000)  # a digit under a hand's wrist camera, 4-10 cm over it, is 5-15k px (round-5 wrist calibration, 156 frames)
TOUCH_PX = 1.6  # a region this many times one digit's pixels holds more than one digit


class Glyph:
    """One digit value's footprint in its root frame: outer rings and holes (metres), half its thickness."""

    def __init__(self, entry):
        self.value = entry["value"]
        self.half = 0.5 * (entry["z"][1] - entry["z"][0])
        self.parts = [(np.asarray(p["outer"], float), [np.asarray(h, float) for h in p["holes"]]) for p in entry["parts"]]
        self.area = entry["area_m2"]


def load_glyphs(path=GLYPHS) -> dict:
    """{value: Glyph} from arrange_glyphs.json (built by experiments/review-ladder/arrange/perception/extract_glyphs.py)."""
    return {int(value): Glyph(entry) for value, entry in json.load(open(path))["digits"].items()}


def _ring_px(view, ring, pose, mirrored, z, r0, c0, ss):
    xy = shape._place(ring * np.array((1.0, -1.0)) if mirrored else ring, *pose)
    rows, cols, _ = view.project(np.c_[xy, np.full(len(xy), z)])
    return np.round(np.stack(((cols - c0) * ss - 0.5, (rows - r0) * ss - 0.5), axis=1) * 16).astype(np.int32)


def cover(view, glyph, pose, mirrored, base_z, window, ss) -> np.ndarray:
    """Share of each window pixel inside the glyph's prism at this pose: both faces and the sides, a hole open where it is open at both faces."""
    r0, r1, c0, c1 = window
    canvas = np.zeros(((r1 - r0) * ss, (c1 - c0) * ss), dtype=np.uint8)
    low, high = base_z, base_z + 2.0 * glyph.half
    for outer, holes in glyph.parts:
        a, b = _ring_px(view, outer, pose, mirrored, low, r0, c0, ss), _ring_px(view, outer, pose, mirrored, high, r0, c0, ss)
        for ring in (a, b):  # one call per ring: one call with both would fill only where they do not overlap
            cv2.fillPoly(canvas, [ring], 1, lineType=cv2.LINE_8, shift=4)
        for i in range(len(a)):
            j = (i + 1) % len(a)
            cv2.fillPoly(canvas, [np.array((a[i], a[j], b[j], b[i]))], 1, lineType=cv2.LINE_8, shift=4)
        for hole in holes:
            open_low, open_high = np.zeros_like(canvas), np.zeros_like(canvas)
            cv2.fillPoly(open_low, [_ring_px(view, hole, pose, mirrored, low, r0, c0, ss)], 1, lineType=cv2.LINE_8, shift=4)
            cv2.fillPoly(open_high, [_ring_px(view, hole, pose, mirrored, high, r0, c0, ss)], 1, lineType=cv2.LINE_8, shift=4)
            canvas[(open_low & open_high).astype(bool)] = 0
    return canvas.reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3))


def _iou(model, seen, known) -> float:
    return float((model * seen * known).sum()) / max(float((np.maximum(model, seen) * known).sum()), 1e-6)


def _window(region, view, grow=0.6):
    rows, cols = np.nonzero(region)
    pad = max(8, int(grow * max(np.ptp(rows), np.ptp(cols))))
    return (max(rows.min() - pad, 0), min(rows.max() + pad + 1, view.shape[0]), max(cols.min() - pad, 0), min(cols.max() + pad + 1, view.shape[1]))


def fit_digit(view, region, known, glyphs, base_z=geo.TABLE_Z, ss=3, faces=(False, True)) -> dict | None:
    """Every value, face up and down (``faces``: mirrored or not), every heading, over one colour region: the best pose of each (value, face)."""
    window = _window(region, view)
    r0, r1, c0, c1 = window
    seen, here = region[r0:r1, c0:c1].astype(float), known[r0:r1, c0:c1].astype(float)
    rows, cols = np.nonzero(region)
    middle = shape._on_table(view, rows, cols, base_z + 0.008).mean(axis=0)
    coarse = []
    for value, glyph in glyphs.items():
        for mirrored in faces:
            for deg in range(0, 360, 15):
                pose = (middle[0], middle[1], float(deg))
                coarse.append((_iou(cover(view, glyph, pose, mirrored, base_z, window, 1), seen, here), value, mirrored, pose))
    coarse.sort(key=lambda c: -c[0])
    if coarse[0][0] < COARSE_FLOOR:
        return None
    fits = {}
    for value in glyphs:  # every (value, face) keeps at least its coarse score, for the ranking of values
        for mirrored in faces:
            score, _, _, (x0, y0, d0) = max((c for c in coarse if c[1] == value and c[2] == mirrored), key=lambda c: c[0])
            fits[(value, mirrored)] = dict(iou=score, x=x0, y=y0, deg=geo.wrap(d0), refined=False)
    starts = [(c, FINE) for c in coarse[:COARSE_KEEP]]
    starts += [(c, FINE[1:]) for c in (max((c for c in coarse if c[1] == v and c[2] == m), key=lambda c: c[0]) for v, m in fits)
               if c[0] >= coarse[0][0] - RIVAL_M]
    tried = set()
    for (score, value, mirrored, (x0, y0, d0)), stages in starts:
        key = (value, mirrored)
        if (key, d0) in tried:
            continue
        tried.add((key, d0))
        glyph = glyphs[value]
        best = (_iou(cover(view, glyph, (x0, y0, d0), mirrored, base_z, window, ss), seen, here), x0, y0, d0)
        for step_m, step_deg, n_m, n_deg in stages:
            _, x0, y0, d0 = best
            tries = [(_iou(cover(view, glyph, (x0 + dx, y0 + dy, d), mirrored, base_z, window, ss), seen, here), x0 + dx, y0 + dy, d)
                     for d in d0 + step_deg * np.arange(-n_deg, n_deg + 1) for dx in step_m * np.arange(-n_m, n_m + 1) for dy in step_m * np.arange(-n_m, n_m + 1)]
            best = max(tries + [best])
        if not fits[key]["refined"] or best[0] > fits[key]["iou"]:
            fits[key] = dict(iou=best[0], x=best[1], y=best[2], deg=geo.wrap(best[3]), refined=True)
    if not fits:
        return None
    (value, mirrored), top = max(((k, f) for k, f in fits.items() if f["refined"]), key=lambda kv: kv[1]["iou"])
    glyph = glyphs[value]
    model = cover(view, glyph, (top["x"], top["y"], top["deg"]), mirrored, base_z, window, ss)
    whole = cover(view, glyph, (top["x"], top["y"], top["deg"]), mirrored, base_z, (0, view.shape[0], 0, view.shape[1]), 1)
    visible = float((whole * known).sum()) / max(float(whole.sum()), 1e-6)
    return dict(value=value, mirrored=mirrored, iou=top["iou"], x=top["x"], y=top["y"], deg=top["deg"], visible=round(visible, 3),
                px=int(region.sum()), ratio=round(float(region.sum()) / max(float(model.sum()), 1.0), 2), fits=fits)


def fit_pad(view, region, known, ss=2) -> dict | None:
    """A disc of the pad's size on the table, by its centre (its heading means nothing)."""
    window = _window(region, view, 0.3)
    r0, r1, c0, c1 = window
    seen, here = region[r0:r1, c0:c1].astype(float), known[r0:r1, c0:c1].astype(float)
    rows, cols = np.nonzero(region)
    x0, y0 = shape._on_table(view, rows, cols, geo.TABLE_Z + 2 * PAD_HALF).mean(axis=0)
    disc = np.array([(PAD_RADIUS * math.cos(a), PAD_RADIUS * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
    heights = (geo.TABLE_Z, geo.TABLE_Z + 2 * PAD_HALF)
    best = (-1.0, x0, y0)
    for step, n in ((0.004, 3), (0.002, 2), (0.001, 1), (0.0005, 1)):
        _, x0, y0 = best
        best = max([(_iou(shape._cover(view, disc, (x0 + dx, y0 + dy, 0.0), heights, window, ss), seen, here), x0 + dx, y0 + dy)
                    for dx in step * np.arange(-n, n + 1) for dy in step * np.arange(-n, n + 1)] + [best])
    whole = shape._cover(view, disc, (best[1], best[2], 0.0), heights, (0, view.shape[0], 0, view.shape[1]), 1)
    visible = float((whole * known).sum()) / max(float(whole.sum()), 1e-6)
    return dict(iou=best[0], x=best[1], y=best[2], visible=round(visible, 3), px=int(region.sum()))


def colour_model(image, mask, use_l=False) -> tuple:
    """As pose_provider._learn_colour: the object's Lab median against the table around it, with a tolerance from their distance."""
    lab = cv2.cvtColor(np.ascontiguousarray(image).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if core.sum() < 30:
        core = mask.astype(bool)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    here, there = np.median(lab[core], axis=0), np.median(lab[ring], axis=0)
    axes = slice(0, 3) if use_l else slice(1, 3)
    return here, float(np.clip(0.5 * np.linalg.norm((here - there)[axes]), 8.0, 30.0)), use_l, there


def _confidence(iou, visible) -> float:
    return float(np.clip((iou - FIT_LOW) / (FIT_HIGH - FIT_LOW), 0.0, 1.0) * np.clip(visible / VISIBLE_HIGH, 0.0, 1.0))


class DigitReader:
    """Reads digits and pads in one camera (the head's, by default) from colours learned once. ``digit_model``/``pad_model`` are colour_model()s."""

    def __init__(self, glyphs, digit_model=None, pad_model=None):
        self.glyphs, self.digit_model, self.pad_model = glyphs, digit_model, pad_model

    def digits(self, view, image) -> list:
        """Every digit-coloured region on the table, fitted; best first by position confidence."""
        if self.digit_model is None:
            return []
        hide = shape.dark_robot(image)
        out = []
        for region in shape.learned_regions(image, self.digit_model, hide, *REGION_PX):
            fit = fit_digit(view, region, ~hide, self.glyphs)
            if fit is None:
                continue
            fit["confidence"] = round(_confidence(fit["iou"], fit["visible"]), 3)
            fit["region"], fit["known"] = region, ~hide  # for a refit with the value known
            out.append(fit)
        return sorted(out, key=lambda f: -f["confidence"])

    def pads(self, view, image) -> list:
        """Every pad-coloured disc on the table, left (smallest x) to right."""
        if self.pad_model is None:
            return []
        hide = shape.dark_robot(image)
        out = []
        for region in shape.learned_regions(image, self.pad_model, hide, 40, 6000):
            fit = fit_pad(view, region, ~hide)
            if fit is not None and fit["iou"] > FIT_LOW:
                fit["confidence"] = round(_confidence(fit["iou"], fit["visible"]), 3)
                out.append(fit)
        return sorted(out, key=lambda f: f["x"])


def reading(fit, z, kind) -> dict:
    """A fit as pose_locate's reading: pos, center, yaw both ways round, confidence, views, instance, note (+ a digit's values)."""
    pos = [round(fit["x"], 5), round(fit["y"], 5), round(z, 5)]
    if kind == "pad":
        return dict(pos=pos, center=pos, yaw=[], confidence=fit["confidence"], views=1, instance="cube_cushion_1",
                    note="clear" if fit["confidence"] >= 0.8 else f"weak disc fit {fit['iou']:.2f}, {fit['visible'] * 100:.0f}% visible")
    fits = fit["fits"]
    other = max((f for (v, m), f in fits.items() if v == fit["value"] and m == fit["mirrored"] and abs(geo.wrap(f["deg"] - fit["deg"])) > 90.0), default=None)
    yaw = [dict(deg=round(fit["deg"], 2), score=round(fit["iou"], 3), pos=pos),
           dict(deg=round(geo.wrap(fit["deg"] + 180.0), 2), score=0.0 if other is None else round(other["iou"], 3), pos=pos)]
    values = sorted(({"value": v, "face_up": not m, "score": round(f["iou"], 3), "deg": round(f["deg"], 2)} for (v, m), f in fits.items()), key=lambda e: -e["score"])
    parts = []
    if fit["iou"] < FIT_HIGH - 0.1:
        parts.append(f"weak outline fit {fit['iou']:.2f}")
    if fit["visible"] < VISIBLE_HIGH:
        parts.append(f"{(1.0 - fit['visible']) * 100:.0f}% of it hidden")
    if fit["ratio"] > TOUCH_PX:
        parts.append("the colour region is larger than one digit: it may touch another")
    if fit["value"] in FACE_SYMMETRIC:
        parts.append("face up or down not told apart by outline")
    runner = next((e for e in values if e["value"] != fit["value"]), None)
    if runner is not None and values[0]["score"] - runner["score"] < 0.05:
        parts.append(f"value {fit['value']} barely ahead of {runner['value']}")
    return dict(pos=pos, center=pos, yaw=yaw, confidence=fit["confidence"], views=1, instance=f"number value {fit['value']}",
                value=fit["value"], face_up=not fit["mirrored"], face_ambiguous=fit["value"] in FACE_SYMMETRIC, values=values[:6],
                note="; ".join(parts) or "clear")
