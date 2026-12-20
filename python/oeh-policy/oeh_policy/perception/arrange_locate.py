"""ArrangeLocator: arrange_largest_number's digits and pads behind the same calls as pose_locate.Locator (``observe`` once per
observation, then ``locate(label, cameras, near, crops)``), so the perception provider of ``api.locate`` and its service protocol
carry it unchanged. A new file: the public core is not changed.

Labels (the service's ``label`` string):

- ``"pads"``: every pad, left (smallest x) to right, as ``items``; ``"pad <k>"``: the k-th of them (k from 0). A pad under a hand or a digit
  is where it was last seen in the attempt (or where the row puts it), and says so in its note.
- ``"digits"``: every digit-coloured shape that fits a digit, best fit first, as ``items``: what the program (or the model,
  reading the image) chooses among.
- ``"digit"`` with ``near``: the one nearest ``near``, every value tried.
- ``"digit <v>"``: the value is known (the model read it, or an earlier reading of this one): only that value's outline is fitted,
  face up and down, at the one nearest ``near``; without ``near``, at the one where this value was last read in this attempt, or
  else where it fits best. The value fixed makes the position and heading the outline's best (calibration: README.md).
- ``"digit <v> up"``: the same, face up only (the digits start face up; the outline alone tells the face apart about 7 times in 10).

A reading is pose_locate's: ``pos`` (the root: the middle of the bounding box), ``center``, ``yaw`` both ways round with their
scores, ``confidence`` (for the position), ``views`` (cameras that fitted it), ``instance``, ``note``; a digit adds ``value``,
``face_up``, ``face_ambiguous`` and ``values`` (each value's best match). A list adds ``items`` and gives the least confident
item's confidence. ``None``: nothing of that kind in sight.

Colours are learned at the first observation whose masks show them (SAM3's, in the service: ``PROMPTS``); before that, and in a
source with images only, nothing can be read. No simulator, no truth.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import digit_locate as dl
from . import pose_geometry as geo
from . import pose_shape_fit as shape

PROMPTS = {"digit": ("number", "digit", "number shaped toy"), "pad": ("round wooden pad", "wooden coaster", "round mat"),
           "digit more": ("small object", "toy")}
# "digit more" is asked only when the digit prompts teach nothing: on round 1's standard g1 look SAM3 answered none of the three digit
# prompts, while "small object" and "toy" gave 5 masks the outline check kept ("small object" kept 3-5 on every round-1 look)
MORE = {"digit": "digit more"}
MASK_PX = {"digit": (60, 900), "pad": (500, 4000)}  # one object's pixels in the head camera, from the published shapes
MASK_SCORE = 0.1  # low: in clutter SAM3 gives the digits 0.15-0.2 under "number shaped toy" and a dartboard's numerals 0.5-0.7 under
# "number"; the outline check below, not the score, decides which masks teach the colour
NEAR_M = 0.04
ROW_Y_M = 0.02  # the pads lie in one row: within this of its median y
PAD_GAP_M = 0.085  # task configuration (x_symmetric_line): centres this far apart, the row symmetric about x = 0
PAD_COUNTS = (4, 5)  # as many pads as digits
PAD_SLOT_M = 0.015  # a disc this far from its slot on the row is not that pad
PAD_SURE = 0.8
FIRST_PAD_M = 0.01  # first-look pad masks this close are one pad (the three pad prompts answer the same discs)
TEACH_DIGIT_IOU = 0.70  # the digit colour is learned only from first-look masks fitting a digit this well, one per place (TEACH_DIGIT_M)
TEACH_DIGIT_M = 0.02
TEACH_SPREAD_PCT = 90  # and its tolerance covers this share of those masks' own pixels (at most TEACH_TOL_MOST); a pixel must still be
TEACH_TOL_MOST = 30.0  # nearer the digit colour than the table's. Round-6 hold-out random g0 l3 (lilac light on a lilac carpet): 14 masks
# kept at FIT_LOW, with a marker and pad edges among them, gave tolerance 9.2, and the 4 and the 0 (SAM3 masked both, fits 0.81, 0.76) were
# outside it: 2 of 4 digits found. From the four masks fitting >= 0.70: tolerance 20.6, all four found
# The pad row from the first look's masks when the learned colour finds none: round 6 random g2 l8 (pink light), SAM3 gave all four pads as
# discs (fit 0.93-0.95) but the pad colour learned from them was the table's (tolerance 13): no colour region was a disc, and every place
# call stopped with no_pad_reading at row 4. Random g0 l18: colour found 3 of 4, the masks all 4.
DIGIT_ON_PAD_Z = geo.TABLE_Z + 2 * dl.PAD_HALF


# The pad row from the public layout alone (round 8, the first-look sweep of 64 never-run layouts: no pad was found in 4, tables whose
# colour is the pads' under a tinted light or with a pattern, and a wrong row in 1): 4 or 5 discs of the pad's radius, PAD_GAP_M apart,
# the row symmetric about x = 0; only its y and the count are open. For each y and count the table band around the row is split into the
# discs and what lies around them; a pixel counts as pad when it is nearer the discs' median than the surround's (colour and how rough the
# surface is: the pads are smooth wood, a carpet or cracked earth is not), and the row is where the disc template agrees best with those
# pixels (IoU); its y is then refined by colour alone. No SAM3, no learned colour. On those 64 cleared row-0 images and the 18 earlier
# row-0 images with the hands at home: the count right and y within 4.6 mm on all 82 (median 1.1 mm), lowest IoU 0.48.
LAYOUT_STEP_M, LAYOUT_FINE_M = 0.004, 0.002
LAYOUT_Y_M = (-0.15, -0.02)  # where the row's y is looked for (layouts: -0.10 to -0.05)
LAYOUT_X_HALF_M, LAYOUT_BAND_M = 0.26, 0.07
LAYOUT_ROUGH, LAYOUT_ROUGH_PX = 2.0, 7  # the roughness channel's weight beside Lab, and its window
LAYOUT_REFINE_M = 0.014
LAYOUT_IOU = 0.45  # under this the row is not taken
LAYOUT_CONTRAST = 4.0
ROW_AGREE_M = 0.01  # the row the discs gave and the layout's row this far apart in y (or of another count): the layout's is taken


def pad_row_by_layout(view, image, hide=None) -> dict | None:
    """{"count", "y", "iou", "contrast"} of the pad row read from the layout rule, None when no row reaches LAYOUT_IOU."""
    lab = cv2.cvtColor(np.ascontiguousarray(image).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[..., 0]
    mean = cv2.blur(light, (LAYOUT_ROUGH_PX, LAYOUT_ROUGH_PX))
    rough = np.sqrt(np.maximum(cv2.blur(light * light, (LAYOUT_ROUGH_PX, LAYOUT_ROUGH_PX)) - mean * mean, 0.0))
    feats = np.dstack([lab, LAYOUT_ROUGH * rough])
    xs = np.arange(-LAYOUT_X_HALF_M, LAYOUT_X_HALF_M + 1e-9, LAYOUT_STEP_M)
    ys = np.arange(LAYOUT_Y_M[0] - LAYOUT_BAND_M, LAYOUT_Y_M[1] + LAYOUT_BAND_M + 1e-9, LAYOUT_STEP_M)
    gx, gy = np.meshgrid(xs, ys)
    rows, cols, depth = view.project(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, geo.TABLE_Z + 2 * dl.PAD_HALF)], axis=1))
    rows, cols = np.rint(rows).astype(int), np.rint(cols).astype(int)
    ok = (depth > 0) & (rows >= 0) & (rows < feats.shape[0]) & (cols >= 0) & (cols < feats.shape[1])
    f = np.zeros((gx.size, feats.shape[2]), np.float32)
    f[ok] = feats[rows[ok], cols[ok]]
    if hide is not None:
        ok[ok] &= ~hide[rows[ok], cols[ok]]
    f, ok = f.reshape(gy.shape + (feats.shape[2],)), ok.reshape(gy.shape)

    def agree(y0, count, channels):
        cx = [_pad_x(k, count) for k in range(count)]
        dist = np.min([np.hypot(gx - x, gy - y0) for x in cx], axis=0)
        wide = ok & (np.abs(gy - y0) <= LAYOUT_BAND_M) & (np.abs(gx) <= cx[-1] + dl.PAD_RADIUS + 0.045)
        inside, around = wide & (dist <= dl.PAD_RADIUS - 0.008), wide & (dist >= dl.PAD_RADIUS + 0.008)
        if inside.sum() < 200 or around.sum() < 200:
            return None
        g = f[..., :channels]
        pad, table = np.median(g[inside], axis=0), np.median(g[around], axis=0)
        like = np.linalg.norm(g - pad, axis=2) < np.linalg.norm(g - table, axis=2)
        disc = dist <= dl.PAD_RADIUS
        return float((like & disc & wide).sum()) / max(1, int(((like | disc) & wide).sum())), float(np.linalg.norm(pad - table))

    best = None
    for y0 in np.arange(LAYOUT_Y_M[0], LAYOUT_Y_M[1] + 1e-9, LAYOUT_STEP_M):
        for count in PAD_COUNTS:
            got = agree(float(y0), count, 4)
            if got is not None and got[1] >= LAYOUT_CONTRAST and (best is None or got[0] > best["iou"]):
                best = {"count": count, "y": float(y0), "iou": round(got[0], 3), "contrast": round(got[1], 2)}
    if best is None or best["iou"] < LAYOUT_IOU:
        return None
    fine = [(got[0], float(y0)) for y0 in np.arange(best["y"] - LAYOUT_REFINE_M, best["y"] + LAYOUT_REFINE_M + 1e-9, LAYOUT_FINE_M)
            for got in [agree(float(y0), best["count"], 3)] if got is not None]
    if fine:
        best["y"] = round(max(fine)[1], 4)
    return best


def first_look_masks(view, glyphs, name, masks) -> list:
    """The masks that teach a colour: of one object's size in pixels, and shaped like one (a digit's outline, face up, or the pad's disc,
    fitted to the mask itself at FIT_LOW or better)."""
    lo, hi = MASK_PX[name]
    known = np.ones(geo.SHAPE, bool)
    kept = []
    for mask, score in masks:
        if score < MASK_SCORE or not lo <= mask.sum() <= hi:
            continue
        fit = dl.fit_digit(view, mask, known, glyphs, faces=(False,)) if name == "digit" else dl.fit_pad(view, mask, known)
        if fit is not None and fit["iou"] >= dl.FIT_LOW:
            kept.append(mask)
    return kept


def teach_digit_masks(view, glyphs, masks) -> list:
    """First-look digit masks that fit a digit face up at TEACH_DIGIT_IOU or better, of one object's size, one per place."""
    lo, hi = MASK_PX["digit"]
    known = np.ones(geo.SHAPE, bool)
    kept, places = [], []
    for mask, score in masks:
        if score < MASK_SCORE or not lo <= mask.sum() <= hi:
            continue
        fit = dl.fit_digit(view, mask, known, glyphs, faces=(False,))
        if fit is None or fit["iou"] < TEACH_DIGIT_IOU or any(math.dist((fit["x"], fit["y"]), p) < TEACH_DIGIT_M for p in places):
            continue
        places.append((fit["x"], fit["y"]))
        kept.append(mask)
    return kept


def digit_colour(image, kept) -> tuple:
    """dl.colour_model of the kept masks, its tolerance widened to cover TEACH_SPREAD_PCT of their own pixels (at most TEACH_TOL_MOST)."""
    here, tolerance, use_l, there = dl.colour_model(image, np.logical_or.reduce(kept))
    lab = cv2.cvtColor(np.ascontiguousarray(image).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    core = cv2.erode(np.logical_or.reduce(kept).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if core.sum() < 30:
        core = np.logical_or.reduce(kept)
    spread = float(np.percentile(np.linalg.norm((lab[core] - here)[:, 1:], axis=-1), TEACH_SPREAD_PCT))
    return here, float(min(max(tolerance, spread), TEACH_TOL_MOST)), use_l, there


def first_look_pads(view, image, kept, t) -> list:
    """One disc fit per pad among the first look's kept pad masks (the best of masks within FIRST_PAD_M), fitted at FIT_HIGH or better."""
    known = ~shape.dark_robot(image)
    fits = []
    for mask in kept:
        fit = dl.fit_pad(view, mask, known)
        if fit is not None and fit["iou"] >= dl.FIT_HIGH:
            fit["confidence"] = round(dl._confidence(fit["iou"], fit["visible"]), 3)
            fits.append(dict(fit, t=t))
    out = []
    for f in sorted(fits, key=lambda f: -f["iou"]):
        if all(math.dist((f["x"], f["y"]), (g["x"], g["y"])) > FIRST_PAD_M for g in out):
            out.append(f)
    return sorted(out, key=lambda f: f["x"])


def _pad_x(k, count):
    return (k - (count - 1) / 2.0) * PAD_GAP_M


def _pad_slot(x, count):
    """The slot nearest x on the row of ``count`` pads, and how far it is."""
    k = int(round(x / PAD_GAP_M + (count - 1) / 2.0))
    if not 0 <= k < count:
        return None, None
    return k, abs(x - _pad_x(k, count))


def _pad_count(xs):
    """4 or 5: the lattice the seen centres sit on (4 pads at +-0.0425, +-0.1275; 5 at 0, +-0.085, +-0.17)."""
    def miss(count):
        return sum(min(abs(x - _pad_x(k, count)) for k in range(count)) for x in xs)
    return min(PAD_COUNTS, key=miss)


class ArrangeLocator:
    def __init__(self, labels=("digit", "pad"), glyphs=None):
        self.labels = tuple(labels)
        self.reader = dl.DigitReader(glyphs or dl.load_glyphs())
        self.detail: dict | None = None
        self.flat_colours: dict = {}  # what the service reports as learned
        self.last: dict = {}  # value -> where it was last read in this attempt
        self.views, self.source, self.t = {}, None, None
        self.pad_xy: list | None = None  # this observation's pad centres, read once when a digit needs them
        self.pad_row: dict | None = None  # {"count", "y"} once pads were seen in this attempt
        self.pad_seen: dict = {}  # pad index -> its fit when last seen, with the step
        self.first_pads: list = []  # disc fits of the first look's pad masks (one per pad), with the step
        self.layout_row: dict | None = None  # the pad row read from the layout rule on the attempt's first head image (pad_row_by_layout)
        self.layout_tried, self.layout_checked = False, False

    # ------------------------------------------------------------------------------------------ observation

    def observe(self, t, state, source, box_near=None):
        self.t, self.source, self.pad_xy = t, source, None
        self.views = geo.views_of({k: np.asarray(v, dtype=float).ravel() for k, v in state.items()})
        self._first_look()

    def _first_look(self):
        if not hasattr(self.source, "image") or self.source.image("cam_head") is None or "cam_head" not in self.views:
            return
        image = np.ascontiguousarray(self.source.image("cam_head"))[..., :3].astype(np.uint8)
        if not self.layout_tried:  # once an attempt, on its first head image: later a hand or the digits cover the pads
            self.layout_tried = True
            self.layout_row = pad_row_by_layout(self.views["cam_head"], image, shape.dark_robot(image))
        for name, attr, use_l in (("digit", "digit_model", False), ("pad", "pad_model", True)):
            if getattr(self.reader, attr) is not None:
                continue
            masks = self.source.masks(name, "cam_head")
            kept = first_look_masks(self.views["cam_head"], self.reader.glyphs, name, masks)
            if not kept and name in MORE:
                masks = self.source.masks(MORE[name], "cam_head")
                kept = first_look_masks(self.views["cam_head"], self.reader.glyphs, name, masks)
            taught = teach_digit_masks(self.views["cam_head"], self.reader.glyphs, masks) if name == "digit" and kept else []
            if taught:
                self.reader.digit_model = digit_colour(image, taught)
                self.flat_colours[name] = len(taught)
            elif kept:
                setattr(self.reader, attr, dl.colour_model(image, np.logical_or.reduce(kept), use_l=use_l))
                self.flat_colours[name] = len(kept)
                if name == "pad":
                    self.first_pads = first_look_pads(self.views["cam_head"], image, kept, self.t)

    def _image(self, cam):
        return None if not hasattr(self.source, "image") else np.ascontiguousarray(self.source.image(cam))[..., :3].astype(np.uint8)

    # ------------------------------------------------------------------------------------------ readings

    def locate(self, label, cameras=None, near=None, crops=False) -> dict | None:
        self.detail = None
        cams = [c for c in (cameras or ["cam_head"]) if c in self.views and self._image(c) is not None]
        if not cams:
            return None
        near = None if near is None else np.asarray(near, dtype=float)
        parts = label.split()
        if parts[0] == "pads" or parts[0] == "pad":
            row = self._pads(cams)
            if parts[0] == "pads":
                return self._list(row)
            k = int(parts[1])
            return row[k] if 0 <= k < len(row) else None
        if parts[0] == "digits":
            return self._list(self._digits(cams, None, None))
        if parts[0] == "digit":
            value = int(parts[1]) if len(parts) > 1 else None
            if len(parts) > 2 and (parts[2] != "up" or len(parts) > 3):
                raise ValueError(f"arrange locate: digit <v> takes only 'up' after it, not {label!r}")
            faces = (False,) if len(parts) > 2 else (False, True)
            if near is None and value is not None and value in self.last:
                near = self.last[value]
            found = self._digits(cams, near, value, faces)
            if not found:
                return None
            if near is not None:
                found = sorted(found, key=lambda r: math.dist(r["pos"][:2], near[:2]))
            elif value is not None:
                found = sorted(found, key=lambda r: -next((e["score"] for e in r["values"] if e["value"] == value), 0.0))
            best = found[0]
            if value is not None:
                self.last[value] = np.array(best["pos"])
            return best
        raise ValueError(f"arrange locate knows pads, pad <k>, digits, digit, digit <v>, digit <v> up; not {label!r}")

    def _list(self, items):
        if not items:
            return None
        return dict(items=items, confidence=min(i["confidence"] for i in items), views=max(i["views"] for i in items),
                    note=f"{len(items)} found")

    def _pads(self, cams) -> list:
        """The pad row. Pads seen now (a disc of the pad's size and colour, in one row: other wood-coloured things are not pads) fix the
        row; the layout rule (public configuration: one row symmetric about x = 0, PAD_GAP_M apart, as many pads as digits, 4 or 5) gives
        each its place, and which of the two lattices the seen ones sit on gives the count. A pad not seen now (under a hand or a digit) is
        where it was last seen in this attempt, else where the row puts it; its note says which. Nothing seen yet in this attempt: none."""
        cam = "cam_head" if "cam_head" in cams else cams[0]
        fits = [f for f in self.reader.pads(self.views[cam], self._image(cam)) if f["confidence"] > 0.0]
        seen = self._on_row(fits)
        if self.pad_row is None and not seen and self.first_pads:
            self._on_row(self.first_pads)  # fixes the row only; these are kept in pad_seen below, not as seen now
        if self.layout_row is not None and not self.layout_checked:  # once: no row from the discs, or one that is not the layout's
            self.layout_checked = True
            row, layout = self.pad_row, self.layout_row
            if row is None or row["count"] != layout["count"] or abs(row["y"] - layout["y"]) > ROW_AGREE_M:
                self.pad_row = {"count": layout["count"], "y": layout["y"], "by": "layout", "discs": None if row is None else dict(row)}
                self.pad_seen = {}
                self.first_pads = [f for f in self.first_pads if abs(f["y"] - layout["y"]) <= ROW_Y_M]
                seen = self._on_row(fits)
        if self.pad_row is None:
            self.detail = dict(camera=cam, fitted=len(fits), row=0)
            return []
        count = self.pad_row["count"]
        for k, f in seen.items():
            self.pad_seen[k] = dict(f, t=self.t)
        for f in self.first_pads:  # a pad the colour has not seen yet: where the first look's mask put it
            k, off = _pad_slot(f["x"], count)
            if k is not None and off <= PAD_SLOT_M and k not in self.pad_seen:
                self.pad_seen[k] = dict(f, by="first look")
        if seen:
            self.pad_row["y"] = float(np.median([f["y"] for f in self.pad_seen.values()]))
        out = []
        for k in range(count):
            if k in seen:
                reading = dl.reading(seen[k], geo.TABLE_Z, "pad")
            elif k in self.pad_seen:
                f = self.pad_seen[k]
                reading = dl.reading(dict(f, confidence=round(0.8 * f["confidence"], 3)), geo.TABLE_Z, "pad")
                reading["note"] = (f"not seen by colour; where the first look's pad mask showed it at step {f['t']}" if f.get("by") else
                                   f"not seen now (covered?); where it was seen at step {f['t']}")
            else:
                x = _pad_x(k, count)
                reading = dl.reading({"x": x, "y": self.pad_row["y"], "confidence": 0.3, "iou": 0.0, "visible": 0.0}, geo.TABLE_Z, "pad")
                reading["note"] = "never seen in this attempt; placed by the row (pads 8.5 cm apart, symmetric about x = 0)"
            reading["pad"] = k
            out.append(reading)
        self.detail = dict(camera=cam, fitted=len(fits), seen_now=sorted(seen), count=count, row_y=round(self.pad_row["y"], 4),
                           row_by=self.pad_row.get("by", "discs"), layout_row=self.layout_row)
        return out

    def _on_row(self, fits) -> dict:
        """Pad index -> fit for the discs on the row (one per slot, the most confident): the row's y is the median of the sure ones (or the
        row already fixed), the count the lattice they sit on. The first fits on a row fix it for the attempt."""
        seen = {}
        if not fits:
            return seen
        sure = [f for f in fits if f["confidence"] >= PAD_SURE] or fits
        middle = float(np.median([f["y"] for f in sure])) if self.pad_row is None else self.pad_row["y"]
        row = [f for f in fits if abs(f["y"] - middle) <= ROW_Y_M]
        count = self.pad_row["count"] if self.pad_row is not None else _pad_count([f["x"] for f in row])
        for f in sorted(row, key=lambda f: -f["confidence"]):
            k, off = _pad_slot(f["x"], count)
            if k is not None and off <= PAD_SLOT_M and k not in seen:
                seen[k] = f
        if seen and self.pad_row is None:
            self.pad_row = {"count": count, "y": float(np.median([f["y"] for f in seen.values()]))}
        return seen

    def _digits(self, cams, near, value, faces=(False, True)) -> list:
        """Digit readings in the first camera that has any (the head's first by default), nearest ``near`` only when given."""
        glyphs = self.reader.glyphs if value is None else {value: self.reader.glyphs[value]}
        for cam in cams:
            view, image = self.views[cam], self._image(cam)
            if self.reader.digit_model is None:
                return []
            hide = shape.dark_robot(image)
            regions = shape.learned_regions(image, self.reader.digit_model, hide, *(dl.WRIST_REGION_PX if cam.endswith("_wrist") else dl.REGION_PX))
            if near is not None:
                regions = [r for r in regions if self._near(view, r, near)]
            out = []
            for region in regions:
                base = self._base_z(view, region)
                fit = dl.fit_digit(view, region, ~hide, glyphs, base_z=base, faces=faces)
                if fit is None:
                    continue
                fit["confidence"] = round(dl._confidence(fit["iou"], fit["visible"]), 3)
                if fit["iou"] < dl.FIT_LOW or not 0.5 < fit["ratio"] < 2.2:
                    continue
                reading = dl.reading(fit, base + self.reader.glyphs[fit["value"]].half, "digit")
                reading["camera"] = cam
                out.append(reading)
            if out:
                self.detail = dict(camera=cam, regions=len(regions), readings=len(out), value_given=value)
                return sorted(out, key=lambda r: -r["confidence"])
        return []

    @staticmethod
    def _near(view, region, near) -> bool:
        rows, cols = np.nonzero(region)
        middle = shape._on_table(view, rows, cols, geo.TABLE_Z + 0.008).mean(axis=0)
        return float(np.linalg.norm(middle - near[:2])) <= NEAR_M

    def _base_z(self, view, region) -> float:
        """What the digit rests on: a pad's top where the region's middle lies on a pad read in this observation, else the table."""
        if self.pad_xy is None:
            self.pad_xy = [r["pos"][:2] for r in self._pads(["cam_head"])] if self.reader.pad_model is not None and "cam_head" in self.views else []
        rows, cols = np.nonzero(region)
        middle = shape._on_table(view, rows, cols, geo.TABLE_Z + 0.008).mean(axis=0)
        on_pad = any(math.dist(middle, xy) < dl.PAD_RADIUS for xy in self.pad_xy)
        return DIGIT_ON_PAD_Z if on_pad else geo.TABLE_Z
