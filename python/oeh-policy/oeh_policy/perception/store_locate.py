"""StoreLocator: store_laptop_and_headphones' laptop, its vertical rack, the headphones and their stand, behind the same calls as
pose_locate.Locator (``observe`` once per observation, then ``locate(label, cameras, near, crops)``), so the perception provider of
``api.locate`` and its service protocol carry it unchanged. A new file: the public core (pose_locate, locate_service) is not changed.

Labels (the service's ``label`` string):

- ``"rack"``: the vertical laptop rack (a white plate with two wooden walls; the slot between them runs along the rack's own x). From the
  head camera: the rack's published outline (base plate and walls) fitted to the mask over position and heading (``rack_fit``),
  ``pos`` its middle, ``yaw`` the slot's heading (both ways round: the slot is symmetric). The rack does not
  move unless it is pushed: the first sure reading in an attempt is kept, and a later sure one replaces it only when it moved by more than
  RACK_MOVED_M with no hand near it. A wrist camera's reading of the slot (below) also replaces it, being finer.
- ``"slot"`` (cameras ``["cam_right_wrist"]`` or ``["cam_left_wrist"]``, the arm holding the laptop above the rack): what a hand needs to put
  a held flat thing into the slot. ``pos``/``yaw`` the slot; ``held``: ``rel_yaw_deg`` (the held plate's heading less the slot's, folded to
  +-90; the plate must be within about 1 degree to enter), ``plate_yaw_deg``, ``tcp_local_m`` (the tool centre in the slot's frame: along,
  across, above the wall tops), ``strip_px`` (the plate's band in the image), ``lines`` (how many image lines were read as the plate's and
  as the rack's), ``classified`` ("seen": the rack's lines are in this image; "kept": the plate hides the rack and its heading is the one the
  wrist last read; "lid_only": the plate's edges are not seen, no heading, ``yaw`` empty, only the two fields after), ``lid_px`` and ``plate_rel_tilt_deg`` (how far the plate's normal tilts up off the fingers' line, its lid face toward
  the camera: the camera rides on the hand, so this is the plate's tilt in the hand, not in the world; None when the lid is not seen: see
  ``_lid_px``). How the headings are read: every straight image line is taken as a horizontal line in the world (the plate's long edges
  while it stands, the walls' edges), and its heading follows from the camera's known pose alone, without its depth: the plane through the
  camera and the image line meets the horizontal in that heading. The rack's lines are told from the plate's by the kept rack reading
  (where the walls are); a hand reads the rack beside the plate first, then aligns the plate over it. The slot's middle across is not read
  from the wrist (the walls' top and lower edges, the base plate's and shadows pair up ambiguously: 3-5 mm off on R08's frames against a
  slot mouth 0.5 mm wider than the closed laptop): ``pos`` is the kept reading's, and a hand finds the mouth by contact.
  Read from 13 cm or more over the wall tops: lower, with the rack in view beside the laptop, the walls' edges grow as long as the laptop's
  and pass as its own (on a synthetic view 1 degree read as 0.3).
- ``"laptop"``: from the head camera, ``pos``, ``place`` (``"hand"`` at a closed gripper above the table, ``"rack"`` at the rack, ``"stand"``
  where it started, ``"table"`` elsewhere), ``area_px``, and at the rack ``standing`` (the outline of the closed laptop upright in the slot
  fits the mask better than leaning or lying outlines: ``fit`` per pose).
- ``"headset"``, ``"stand"``: from the head camera, ``pos``; the headset's ``place`` is ``"stand"`` when its mask's middle is within
  HANG_NEAR_M of the stand's cradle seen from the head camera, else ``"table"``.
- ``"pole"``: the stand's cradle from its black post (SAM3 "black pole": 12 of 12 replay frames, 0.85-0.93; "headphone stand" found the
  stand in 6 of 12): the post box's top-left corner on the plane POLE_BELOW_M under the cradle, moved by POLE_TO_CRADLE_M (the post leans
  back under the saddle; along world y sd 0.4 cm, along x sd 1.0 cm on the 12 replays, truth offline). The stand does not move: the first
  reading is kept (read it before the headphones come near: a cup may hide the post's top) and returned after; ``store.cradle``.
- ``"headset_hang"`` (``near`` [x, y, z]: z the band's bridge height the caller knows, e.g. after lowering the band onto the saddle): the
  bridge from the "headphones" box's top row and middle column on the plane of that height, against the kept cradle: ``pos`` the bridge,
  ``store.cradle``, ``store.across_m`` (the bridge less the cradle along world y, less BRIDGE_READ_BIAS_M: +2.2 cm mean over 58 held
  frames, +0.4..+3.1 by model; p90 1.6 cm about it) and ``store.along_m`` (along x, coarse). A height off by 1 cm moves the reading
  1.7 cm (1 cm across is 3.6 px up the image, 1 cm up 6 px).
- ``"headset_side"`` (cameras ``["cam_right_wrist"]``, the free right hand holding its wrist camera beside the stand, looking along -x):
  the held headphones' box middle column met with the plane x = the cradle's x, against the kept cradle (the post's box in that image
  sat 5 cm off, out-hv2): ``store.across_m`` (world y; ``store.across_from`` "head cradle", or "head cradle, weak box" for a box of
  HEADSET_SIDE_SCORE..HEADSET_SCORE, taken within HANG_SIDE_WEAK_NEAR_M of the cradle only), ``store.band_z`` (the box's top on that
  plane) and ``top_px``. From the side a cm across is about 14 px at 28 cm and the band's height does not move the columns, which is
  what the head camera cannot tell apart (out-ht3: 1 cm of height read 1.8 cm across). Offline against the truth (out-hv2, hv_sum.py):
  within the 1.6 cm hang tolerance on standard layouts 15 of 15, random 26 of 32.

The task's own fields (``held``, ``place``, ``area_px``, ``standing``, ``fit``, ``cradle``) ride under one key, ``store``, so the
service's reading passes them through rescue_locate.READING_MORE with one name.

Masks come from the source (SAM3's, in the service: ``PROMPTS``); geometry from the published assets (store_assets.json, extracted from
the public asset meshes and metadata) and the public cameras (pose_geometry). No simulator, no truth.
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

from . import pose_geometry as geo

PROMPTS = {"laptop": ("laptop",), "rack": ("white tray", "laptop stand", "rack"), "headset": ("headphones",), "stand": ("headphone stand",),
           "pole": ("black pole",)}
ASSETS = os.path.join(os.path.dirname(__file__), "store_assets.json")
RACK_HALF_Z = 0.0244  # the rack's half height: its origin is its middle
TABLE_Z = 0.79 - RACK_HALF_Z  # the table top the layout's objects stand on (the rack's origin is at z 0.79)
RACK_Z = TABLE_Z + RACK_HALF_Z
MASK_SCORE = 0.2
RACK_DIMS = ((0.10, 0.20), (0.03, 0.09))  # the long and short sides a rack footprint may read (0.137 x 0.053 published)
RACK_REGION = ((0.10, 0.55), (-0.35, 0.10))  # x, y on the table where a rack can be (layout: x 0.30-0.35, y -0.15..-0.05)
RACK_SURE = 0.5
RACK_FIT_MIN = 0.6  # the fitted outline's overlap with the mask (0.72-0.80 on R08's and OpenWAM's head frames)
RACK_MASK_SCORE = 0.03  # SAM3 scores the rack low (0.05-0.6 over its three prompts): the outline's fit judges it
RACK_CANDIDATES = 4  # the best-scored candidates in the rack's region fitted
RACK_LINE_PX = 12.0  # head-camera lines of the walls and plate at least this long refine the fitted heading
RACK_LINE_DEG = 15.0
RACK_MOVED_M = 0.01
HAND_NEAR_M = 0.12  # a hand this near the rack may hide or push it: a new head reading of the rack is not kept then
LAPTOP_HAND_M = 0.10
LAPTOP_HELD_OPENING = (0.05, 0.6)  # the measured opening of a hand holding the laptop (closed on it: 0.25-0.31); open reads 1.0, empty closed 0
LAPTOP_RACK_M = 0.09
LAPTOP_START_M = 0.08
HOLD_MAX = 0.75  # a gripper command at most this is a grip (rescue_skills.HOLD_MAX)
HANG_NEAR_M = 0.06
POLE_SCORE = 0.5
POLE_BELOW_M = 0.02  # the post's top under the cradle point, the plane its box's top-left corner is put on
POLE_TO_CRADLE_M = (-0.021, 0.013)  # that point to the cradle, world x and y (12 replay frames, truth offline: -2.1 +-1.0, +1.3 +-0.4 cm)
BRIDGE_READ_BIAS_M = 0.022  # the headphones box's top read on the bridge's plane lies this much farther along world y than the bridge
HEADSET_SCORE = 0.5
HOLD_AXIS_MIN = 0.3  # the left gripper's approach this far from the vertical (its horizontal part), for the plane of _hold_elev
HEADSET_SIDE_SCORE = 0.3  # the side view only, a fallback for the white model B (out-hv2: its best "headphones" box 0.08-0.48 in 8 of 8)
HANG_SIDE_WEAK_NEAR_M = 0.10  # ... and such a box only this near the cradle (WallX's hand-overs sat within 5 cm across, 4.5 along)
STAND_REGION = ((-0.40, -0.20), (-0.07, 0.10))  # x, y of a cradle on the table: the layouts' stand origin x -0.35..-0.25, y -0.02..0.05, 5 cm round
HANG_NEAR_READ_M = 0.20  # the held headphones' box centre this near the cradle (at its distance from the camera) when read for the hang: out-ht1's 7 hand-overs 0.08-0.12 m
# POLE_SCORE and HEADSET_SCORE against SAM3's own scores, by layout (round 2, sam3p's 12 replay frames and out-ht1's 7 runs): the post
# 0.87-0.93 standard, 0.68-0.88 random, the next candidate at most 0.27 / 0.29; the held headphones 0.87-0.96 standard, 0.91-0.96 random,
# the next at most 0.24 / 0.31. 0.5 keeps 0.18 under the lowest post and 0.19 over the highest wrong box in both layouts.
# the wrist slot reading
SEG_MIN_PX = 60
PRIOR_ACROSS_M = 0.030  # a rack line lies within this of the slot's middle (across) at the wall tops, by the head reading
PRIOR_DEG = 6.0
RACK_LINES_MIN = 2  # fewer rack lines than this beside the plate: the rack is taken as hidden
# store round 7 (store/round7/README.md, class R1): the rack's place across the slot from the wrist view. The base plate's two long edges
# lie 2 x base_y apart at the base's top; seen either side of the held laptop from 15-20 cm over them, their middle is the slot's middle.
# Against the truth (offline) over the 53 wrist frames of out-ht13: read in 37, each 0.4-0.6 mm from the true middle, where the head
# camera's reading at row 0 was 6.8-7.5 mm off on random g0 (0.5-2.6 mm on the other layouts) and the laptop went down outside a wall.
BASE_EDGE_ALONG_M = 0.085  # a base edge line spans at least this much of the base's 137 mm (the walls' lines on that view span 93)
BASE_EDGE_END_M = 0.012  # and ends within this beyond the base's ends
BASE_EDGE_PARALLEL_DEG = 1.5
BASE_PAIR_TOL_M = 0.003  # the outermost such lines either side: 2 x base_y apart within this, or no reading
BASE_EDGE_BIAS_M = 0.0005  # the pair's middle read this much to the slot frame's +y of the truth (0.4-0.6 mm, all 37)
BASE_SHIFT_MAX_M = 0.015  # a middle further than this from the kept reading is not the head reading's error: not used
PLATE_LINES_MIN = 2  # the plate's two long edges at least (one line alone may be a wall's or a shadow's: 4.6 for 2 degrees on a synthetic view)
PLATE_BAND_PX = 8.0
PLATE_DEG = 12.0  # a plate line's heading within this of the slot's (the fingers' edges are 30-60 degrees off)
LID_ROWS = (0.125, 0.5)  # the wrist image's rows (shares of its height) over the fingers where the held plate's lid face shows
LID_COLS = (0.39, 0.625)  # and its columns about the middle, where the plate hangs from the fingers
LID_V, LID_S = 170, 60  # a lid pixel: value over LID_V and saturation under LID_S (HSV, 0-255; the table's wood is saturated)
LID_PX_LEVEL = 16.5  # the lid's width (median over rows) with the plate's normal along the fingers' line, and the tilt in the hand per pixel
LID_DEG_PER_PX = 0.213  # beyond: fitted on the round-3 reads tilted over 2 degrees in the hand (store debug 2026-11-02, the truth offline):
# corr 0.94, residual median 0.9, p90 2.0 degrees. Under 2 degrees the width is 22-39 px (the rack's white frame adds a few): read as 1-5
LID_SEEN_PX = 12.0  # narrower than this the lid is not seen (the plate tilts the other way in the hand; not met over 103 reads)


def load_assets(path=ASSETS):
    with open(path) as f:
        raw = json.load(f)
    lap = raw["laptop"]
    thickness = float(lap["base"]["z"][1] - lap["base"]["z"][0]) + float(lap["lid_thickness"])
    width = float(lap["base"]["x"][1] - lap["base"]["x"][0])
    depth = float(lap["base"]["y"][1] - lap["base"]["y"][0])
    return {"rack": raw["rack"], "slot": raw["rack"]["slot"], "plate": {"width": width, "depth": depth, "thickness": thickness},
            "stand": raw["stand"]}


_ASSETS = None


def assets():
    global _ASSETS
    if _ASSETS is None:
        _ASSETS = load_assets()
    return _ASSETS


def _box(dx, dy, dz):
    """A box's 8 corners and 12 triangles, centred."""
    v = np.array([[sx * dx / 2, sy * dy / 2, sz * dz / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    return v, faces


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def plane_points(view, mask, z):
    """The mask's pixels on the horizontal plane ``z`` (world xy), vectorised."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.zeros((0, 2))
    local = np.stack([(cols - view.cx) / view.focal, -(rows - view.cy) / view.focal, -np.ones(len(rows))], axis=1)
    rays = local @ view.rot.T
    ok = rays[:, 2] < -1e-6
    t = (z - view.pos[2]) / rays[ok, 2]
    pts = view.pos[None, :] + rays[ok] * t[:, None]
    return pts[t > 0][:, :2]


def line_heading(view, p1, p2):
    """The heading (degrees, 0..180) of the horizontal world line that projects onto the image segment p1-p2 (col, row)."""
    r1, r2 = view.ray(p1[1], p1[0]), view.ray(p2[1], p2[0])
    d = np.cross(np.cross(r1, r2), [0.0, 0.0, 1.0])
    if np.linalg.norm(d) < 1e-12:
        return None
    return (math.degrees(math.atan2(d[1], d[0])) + 360.0) % 180.0


def fold90(deg):
    return (float(deg) + 90.0) % 180.0 - 90.0


def segments(image):
    """Straight lines of a colour image: [(x1, y1, x2, y2, length)], longest first."""
    grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    found = cv2.createLineSegmentDetector(0).detect(grey)[0]
    if found is None:
        return []
    out = [(float(a), float(b), float(c), float(d), math.hypot(c - a, d - b)) for a, b, c, d in found.reshape(-1, 4)]  # (N, 1, 4) or (N, 4) by version
    return sorted([s for s in out if s[4] >= SEG_MIN_PX], key=lambda s: -s[4])


def slot_frame(pos, yaw_deg):
    """World <-> the slot's frame: x along the slot, y across, z up; origin at the rack's middle."""
    a = math.radians(yaw_deg)
    return np.asarray(pos, dtype=float), np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


_RACK_PARTS = None


def _rack_parts():
    """The rack's outline as boxes in its own frame (origin at its middle): the base plate and the two walls."""
    global _RACK_PARTS
    if _RACK_PARTS is None:
        slot = assets()["slot"]
        parts = [(_box(0.137, 2 * slot["base_y"], slot["floor_z"] + RACK_HALF_Z), np.array([0.0, 0.0, (slot["floor_z"] - RACK_HALF_Z) / 2.0]))]
        for side in (-1, 1):
            parts.append((_box(2 * slot["x"][1], slot["outer_y_top"] - slot["inner_y_top"], slot["top_z"] - slot["floor_z"]),
                          np.array([0.0, side * (slot["inner_y_top"] + slot["outer_y_top"]) / 2.0, (slot["top_z"] + slot["floor_z"]) / 2.0])))
        _RACK_PARTS = parts
    return _RACK_PARTS


def _rack_silhouette(view, x, y, yaw_deg, crop):
    rot = geo.rz(yaw_deg)
    out = np.zeros(crop.shape, bool)
    for (v, f), off in _rack_parts():
        out |= geo.silhouette(view, v, f, rot, np.array([x, y, RACK_Z]) + rot @ off, crop)
    return out


def rack_fit(view, mask):
    """(overlap, x, y, yaw_deg) of the rack's outline best fitting ``mask``, standing on the table: a coarse search about the mask's middle
    (+-4 cm, +-20 degrees about both sides of its footprint's rectangle), then finer; None for a mask too small."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 100:
        return None
    crop = geo.bbox_crop((rows, cols), 15)
    cut = crop.cut(mask)
    pts = plane_points(view, mask, RACK_Z)
    if len(pts) < 20:
        return None
    cx, cy = pts.mean(axis=0)
    (_, _), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    yaw0 = ang if w >= h else ang + 90.0
    best = (-1.0, float(cx), float(cy), yaw0)
    for side in (yaw0, yaw0 + 90.0):
        for dx in np.arange(-0.04, 0.041, 0.01):
            for dy in np.arange(-0.04, 0.041, 0.01):
                for dyaw in range(-20, 21, 5):
                    iou = _iou(_rack_silhouette(view, cx + dx, cy + dy, side + dyaw, crop), cut)
                    if iou > best[0]:
                        best = (iou, float(cx + dx), float(cy + dy), side + dyaw)
    for step, ystep in ((0.004, 2.0), (0.0015, 0.75), (0.0005, 0.25)):
        _, x, y, yaw = best
        for dx in np.arange(-2, 3) * step:
            for dy in np.arange(-2, 3) * step:
                for dyaw in np.arange(-2, 3) * ystep:
                    iou = _iou(_rack_silhouette(view, x + dx, y + dy, yaw + dyaw, crop), cut)
                    if iou > best[0]:
                        best = (iou, float(x + dx), float(y + dy), float(yaw + dyaw))
    return best


def rack_lines(view, image, mask, yaw_deg):
    """[(heading, length px)] of the head camera's straight lines over the rack's mask within RACK_LINE_DEG of the fitted heading: the walls'
    and plate's long edges, read as horizontal lines (``line_heading``), on the mask's box enlarged 3 times (the rack is 40-60 px long)."""
    if image is None:
        return []
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = max(0, rows.min() - 6), rows.max() + 7, max(0, cols.min() - 6), cols.max() + 7
    grey = cv2.cvtColor(np.ascontiguousarray(image[r0:r1, c0:c1, :3]), cv2.COLOR_RGB2GRAY)
    found = cv2.createLineSegmentDetector(0).detect(cv2.resize(grey, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))[0]
    out = []
    for a, b, c, d in ([] if found is None else found.reshape(-1, 4)):
        length = math.hypot(c - a, d - b) / 3.0
        if length < RACK_LINE_PX:
            continue
        heading = line_heading(view, (a / 3.0 + c0, b / 3.0 + r0), (c / 3.0 + c0, d / 3.0 + r0))
        if heading is None:
            continue
        off = fold90(heading - yaw_deg)
        if abs(off) < RACK_LINE_DEG:
            out.append((yaw_deg + off, length))
    return out


def base_shift(lines):
    """How far across the slot (m, in the kept reading's slot frame) the rack's middle lies from the kept reading, from the base plate's two
    long edges among ``lines`` (each with "off" and "base": its ends on the base's top plane in that frame); None when the pair is not seen."""
    slot = assets()["slot"]
    half = slot["x"][1]
    edges = []
    for line in lines:
        local = line.get("base")
        if local is None or abs(line["off"]) > PRIOR_DEG:
            continue
        lo, hi = sorted(float(v) for v in local[:, 0])
        if lo < -half - BASE_EDGE_END_M or hi > half + BASE_EDGE_END_M or hi - lo < BASE_EDGE_ALONG_M:
            continue
        edges.append((float(local[:, 1].mean()), line["off"]))
    if len(edges) < 2:
        return None
    (y_lo, off_lo), (y_hi, off_hi) = min(edges), max(edges)
    if abs((y_hi - y_lo) - 2 * slot["base_y"]) > BASE_PAIR_TOL_M or abs(off_hi - off_lo) > BASE_EDGE_PARALLEL_DEG:
        return None
    shift = (y_lo + y_hi) / 2.0 - BASE_EDGE_BIAS_M
    return shift if abs(shift) <= BASE_SHIFT_MAX_M else None


def _weighted_median(values, weights):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2.0)])


def _on_x(view, row, col, x):
    """Where a pixel's ray meets the plane at world ``x`` (a camera looking along x), or None."""
    d = view.ray(row, col)
    if abs(d[0]) < 1e-6:
        return None
    t = (x - view.pos[0]) / d[0]
    return view.pos + d * t if t > 0 else None


def _lined(rack):
    """A rack reading whose heading came from its lines in the head picture, not from the outline's fit alone."""
    return str(rack.get("yaw_from", "")).endswith("lines")


class StoreLocator:
    """Readings of one attempt. ``observe`` once per observation; ``locate`` as often as asked."""

    def __init__(self):
        self.t, self.state, self.source, self.views, self.detail = None, None, None, None, {}
        self.rack = None  # the kept rack reading: {"pos", "yaw_deg", "confidence", "t", "from"}
        self.laptop_start = None
        self.pole = None  # the kept cradle from the stand's post: {"cradle", "confidence", "t"}

    # -- the protocol -----------------------------------------------------------------------------------------------
    def observe(self, t, state, source, box_near=None):
        self.t, self.state, self.source = t, {k: np.asarray(v, dtype=float) for k, v in state.items()}, source
        self.views = geo.views_of(self.state)
        self.detail = {"t": t}

    def locate(self, label, cameras=None, near=None, crops=False):
        if label == "rack":
            if self.pole is None:  # primed with the rack at the first look: the stand's post is also kept then, before a hand covers it
                self._read_pole()
            return self._read_rack(near)
        if label == "slot":
            arm = "left" if cameras and cameras[0] == "cam_left_wrist" else "right"
            return self._read_slot(arm, near)
        if label == "laptop":
            return self._read_laptop()
        if label in ("headset", "stand"):
            return self._read_headset() if label == "headset" else self._read_stand()
        if label == "pole":
            return self._read_pole()
        if label == "headset_hang":
            return self._read_hang(near)
        if label == "headset_side":
            return self._read_side(cameras[0] if cameras else "cam_right_wrist")
        self.detail["error"] = f"no label {label}"
        return None

    # -- head camera ------------------------------------------------------------------------------------------------
    def _masks(self, name, cam="cam_head", floor=MASK_SCORE):
        try:
            found = self.source.masks(name, cam)
        except Exception as exc:  # noqa: BLE001 - a failed measurement, said in the detail
            self.detail[f"masks_{name}"] = f"{type(exc).__name__}: {exc}"[:200]
            return []
        return [(m, s) for m, s in found if s >= floor and m.sum() >= 30]

    def _tcps(self):
        out = {}
        for arm in ("left", "right"):
            pose = self.state.get(f"{arm}_ee_pose")
            if pose is None:
                continue
            grip = self.state.get(f"{arm}_ee_joint_state")
            out[arm] = (geo.tool_center(pose), None if grip is None else float(np.asarray(grip).ravel()[0]))
        return out

    def _read_rack(self, near=None):
        head = geo.head_view()
        best, tried = None, 0
        for mask, score in sorted(self._masks("rack", floor=RACK_MASK_SCORE), key=lambda ms: -ms[1]):
            pts = plane_points(head, mask, RACK_Z)
            if len(pts) < 20:
                continue
            centre = pts.mean(axis=0)
            if not (RACK_REGION[0][0] <= centre[0] <= RACK_REGION[0][1] and RACK_REGION[1][0] <= centre[1] <= RACK_REGION[1][1]):
                continue
            tried += 1
            if tried > RACK_CANDIDATES:
                break
            fit = rack_fit(head, mask)
            if fit is None:
                continue
            iou, x, y, yaw = fit
            if best is None or iou > best["iou"]:
                best = {"pos": [x, y, RACK_Z], "yaw_deg": yaw % 180.0, "confidence": round(iou if iou >= RACK_FIT_MIN else 0.4 * iou, 3), "iou": round(iou, 3),
                        "score": round(float(score), 3), "mask": mask}
        if best is not None:
            mask = best.pop("mask")
            lines = rack_lines(head, self.source.image("cam_head"), mask, best["yaw_deg"])
            best["yaw_from"] = "outline"
            if len(lines) >= 2:
                best["yaw_deg"] = _weighted_median([h for h, _ in lines], [n for _, n in lines]) % 180.0
                best["yaw_from"] = f"{len(lines)} lines"
        self.detail["rack_head"] = best
        hands_near = any(np.linalg.norm(tcp[:2] - np.asarray(best["pos"][:2])) < HAND_NEAR_M for tcp, _ in self._tcps().values()) if best else True
        if best is not None and best["confidence"] >= RACK_SURE:
            kept = self.rack
            # an outline-only heading (p90 11 degrees off, 17-26 off while the arm carried the laptop: std g2 l14, round 7c) never replaces one
            # read from the rack's lines, however far its middle moved: it turned the hand 21 degrees off the slot and the wrist lost the rack
            better = _lined(best) or not _lined(kept or {})
            if kept is None or (not hands_near and kept["from"] == "head" and better and math.dist(kept["pos"][:2], best["pos"][:2]) > RACK_MOVED_M):
                self.rack = dict(best, t=self.t, **{"from": "head"})
        if self.rack is None:
            return None if best is None else self._rack_out(dict(best, t=self.t, **{"from": "head"}), "unsure")
        return self._rack_out(self.rack, "kept" if self.rack.get("t") != self.t else "clear")

    @staticmethod
    def _rack_out(rack, note):
        yaw = rack["yaw_deg"]
        return {"pos": [float(v) for v in rack["pos"]], "yaw": [{"deg": geo.wrap(yaw), "score": 0.5}, {"deg": geo.wrap(yaw + 180.0), "score": 0.5}],
                "confidence": rack["confidence"], "views": 1, "note": f"{note} ({rack['from']} reading at t={rack.get('t')}); the slot runs along yaw"}

    def _read_laptop(self):
        head = geo.head_view()
        masks = self._masks("laptop")
        if not masks:
            return None
        mask, score = max(masks, key=lambda ms: ms[1])
        rows, cols = np.nonzero(mask)
        tcps = self._tcps()
        place, pos = "table", None
        for arm, (tcp, grip) in tcps.items():
            if tcp[2] < TABLE_Z + 0.08 or grip is None:
                continue
            pts = plane_points(head, mask, float(tcp[2]) - 0.05)
            if len(pts) and np.linalg.norm(pts.mean(axis=0) - tcp[:2]) < LAPTOP_HAND_M and self._closed(arm):
                place, pos = "hand", [*pts.mean(axis=0).tolist(), float(tcp[2]) - 0.05]
                break
        out = {"confidence": round(float(score), 3), "views": 1}
        more = {"area_px": int(mask.sum())}
        if place != "hand":
            rack = self.rack
            on_rack = plane_points(head, mask, TABLE_Z + 0.06)
            centre = on_rack.mean(axis=0) if len(on_rack) else None
            if rack is not None and centre is not None and np.linalg.norm(centre - np.asarray(rack["pos"][:2])) < LAPTOP_RACK_M:
                place, pos = "rack", [*centre.tolist(), TABLE_Z + 0.06]
                more.update(self._standing(head, mask, rack))
            else:
                on_stand = plane_points(head, mask, TABLE_Z + 0.09)
                c = on_stand.mean(axis=0) if len(on_stand) else None
                if c is not None and (self.laptop_start is None and self.t is not None and self.t <= 5):
                    self.laptop_start = c.tolist()
                if c is not None and self.laptop_start is not None and np.linalg.norm(c - np.asarray(self.laptop_start)) < LAPTOP_START_M:
                    place, pos = "stand", [*c.tolist(), TABLE_Z + 0.09]
                else:
                    flat = plane_points(head, mask, TABLE_Z + 0.01)
                    pos = [*flat.mean(axis=0).tolist(), TABLE_Z + 0.01] if len(flat) else None
        if pos is None:
            return None
        out.update(pos=[float(v) for v in pos], yaw=[], note=place, store=dict(more, place=place))
        return out

    def _closed(self, arm):
        grip = self.state.get(f"{arm}_ee_joint_state")
        # the measured opening under a closed command: something held. Open reads 1.0: with only a floor, the open hand 12 cm over the laptop it
        # had just let go into the rack read as holding it (round 4: 5 of 15 standing laptops reported "hand")
        return grip is not None and LAPTOP_HELD_OPENING[0] < float(np.asarray(grip).ravel()[0]) <= LAPTOP_HELD_OPENING[1]

    def _standing(self, head, mask, rack):
        """Which outline of the closed laptop at the rack fits the mask: upright in the slot, leaning either way across it, lying on it."""
        plate = assets()["plate"]
        v, f = _box(plate["width"], plate["thickness"], plate["depth"])
        origin, frame = slot_frame(rack["pos"], rack["yaw_deg"])
        top = assets()["slot"]["top_z"]
        crop = geo.bbox_crop(np.nonzero(mask), 40)
        cut = crop.cut(mask)
        fits = {}
        for name, lean in (("upright", 0.0), ("lean+30", 30.0), ("lean-30", -30.0), ("lean+60", 60.0), ("lean-60", -60.0), ("lean+80", 80.0), ("lean-80", -80.0)):
            a = math.radians(lean)
            rot = frame @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
            # the bottom edge in the slot, 1.5 cm under the wall tops; the plate leans about that edge
            centre = origin + frame @ np.array([0.0, 0.0, top - 0.015]) + rot @ np.array([0.0, 0.0, plate["depth"] / 2.0])
            fits[name] = round(_iou(geo.silhouette(head, v, f, rot, centre, crop), cut), 3)
        best = max(fits, key=fits.get)
        return {"standing": best == "upright" and fits[best] >= 0.4, "fit": fits}

    def _read_stand(self):
        head = geo.head_view()
        masks = self._masks("stand")
        if not masks:
            return None
        mask, score = max(masks, key=lambda ms: ms[1])
        rows, cols = np.nonzero(mask)
        foot = rows >= np.percentile(rows, 90)
        foot_mask = np.zeros(mask.shape, bool)
        foot_mask[rows[foot], cols[foot]] = True
        base = plane_points(head, foot_mask, TABLE_Z)
        if not len(base):
            return None
        c = base.mean(axis=0)
        cradle = [float(c[0]), float(c[1]), TABLE_Z + assets()["stand"]["extents"][2] / 2.0 + assets()["stand"]["cradle"][2]]
        return {"pos": [float(c[0]), float(c[1]), TABLE_Z + assets()["stand"]["extents"][2] / 2.0], "yaw": [], "confidence": round(float(score), 3),
                "views": 1, "note": "foot of the mask", "store": {"cradle": cradle}}

    def _read_headset(self):
        head = geo.head_view()
        masks = self._masks("headset")
        if not masks:
            return None
        mask, score = max(masks, key=lambda ms: ms[1])
        stand = self._read_pole() if self.pole is not None else self._read_stand()  # the post's cradle when kept ("headphone stand" finds
        place, z = "table", TABLE_Z + 0.04  # the stand in 6 of 12 replay frames)
        if stand is not None:
            r, c, _ = head.project(np.asarray(stand["store"]["cradle"])[None])
            rows, cols = np.nonzero(mask)
            if np.hypot(rows.mean() - r[0], cols.mean() - c[0]) < HANG_NEAR_M * head.focal / max(1e-6, np.linalg.norm(np.asarray(stand["store"]["cradle"]) - head.pos)):
                place, z = "stand", stand["store"]["cradle"][2]
        pts = plane_points(head, mask, z)
        if not len(pts):
            return None
        c = pts.mean(axis=0)
        return {"pos": [float(c[0]), float(c[1]), z], "yaw": [], "confidence": round(float(score), 3), "views": 1, "note": place, "store": {"place": place}}

    def _cradle_z(self):
        return TABLE_Z + assets()["stand"]["extents"][2] / 2.0 + assets()["stand"]["cradle"][2]

    def _read_pole(self):
        if self.pole is None:
            masks = self._masks("pole", floor=POLE_SCORE)
            if not masks:
                self.detail["pole"] = "no post mask"
                return None
            for mask, score in sorted(masks, key=lambda ms: -ms[1]):  # the best scored whose cradle is where a stand can be
                rows, cols = np.nonzero(mask)
                point = geo.head_view().on_plane(float(rows.min()), float(cols.min()), self._cradle_z() - POLE_BELOW_M)
                if point is None:
                    continue
                cradle = [float(point[0]) + POLE_TO_CRADLE_M[0], float(point[1]) + POLE_TO_CRADLE_M[1], self._cradle_z()]
                if STAND_REGION[0][0] <= cradle[0] <= STAND_REGION[0][1] and STAND_REGION[1][0] <= cradle[1] <= STAND_REGION[1][1]:
                    self.pole = {"cradle": cradle, "confidence": round(float(score), 3), "t": self.t, "corner_px": [int(rows.min()), int(cols.min())]}
                    break
            if self.pole is None:
                self.detail["pole"] = "no post where a stand can be"
                return None
        c = self.pole["cradle"]
        return {"pos": list(c), "yaw": [], "confidence": self.pole["confidence"], "views": 1, "note": f"post top, kept from t {self.pole['t']}",
                "store": {"cradle": list(c)}}

    def _read_hang(self, near):
        pole = self._read_pole()
        if pole is None:
            self.detail["headset_hang"] = "no cradle"
            return None
        cradle = np.asarray(pole["store"]["cradle"], dtype=float)
        z = float(near[2]) if near is not None and len(near) >= 3 else float(cradle[2]) + 0.03
        head = geo.head_view()
        r, c, _ = head.project(cradle[None])
        near_px = HANG_NEAR_READ_M * head.focal / max(1e-6, float(np.linalg.norm(cradle - head.pos)))
        masks = [(m, s) for m, s in self._masks("headset", floor=HEADSET_SCORE)
                 if np.hypot(np.nonzero(m)[0].mean() - r[0], np.nonzero(m)[1].mean() - c[0]) <= near_px]
        if not masks:
            self.detail["headset_hang"] = "no headphones mask near the stand"
            return None
        mask, score = max(masks, key=lambda ms: ms[1])
        rows, cols = np.nonzero(mask)
        top = rows.min()
        band = cols[rows <= top + 3]  # the band's top: the columns of its highest rows
        point = head.on_plane(float(top), float(np.median(band)), z)
        if point is None:
            return None
        bridge = [float(point[0]), float(point[1]) - BRIDGE_READ_BIAS_M, z]
        store = {"cradle": cradle.tolist(), "across_m": round(bridge[1] - float(cradle[1]), 4),
                 "along_m": round(bridge[0] - float(cradle[0]), 4), "top_px": [int(top), int(np.median(band))]}
        hold = self._hold_elev(float(top), float(np.median(band)))
        if hold is not None:
            store["hold_elev_deg"] = round(hold, 1)
        return {"pos": bridge, "yaw": [], "confidence": round(float(score), 3), "views": 1, "note": f"band top at z {z:.3f}", "store": store}

    def _hold_elev(self, row, col):
        """Store round 9: how high the band's top stands over the left tool point, as an angle, in the vertical plane through that point
        across the gripper's approach (the band's own plane when the left hand holds it by one end). The pixel's ray meets that plane at
        the band's top whatever its height. At WallX's hand-overs (round9/README.md, offline): 26.5-26.9 degrees on standard g0's three
        (the headphones lean 27-29 degrees in the grip, the free end low), 36.3-58.8 on the twelve of the five other cases. None without
        the left hand's pose or with the gripper pointing nearly straight down."""
        pose = None if self.state is None else self.state.get("left_ee_pose")
        if pose is None:
            return None
        tcp = np.asarray(geo.tool_center(pose), dtype=float)
        ax = np.asarray(geo.quat_matrix(pose[3:7]), dtype=float)[:, 0]
        size = float(np.hypot(ax[0], ax[1]))
        if size < HOLD_AXIS_MIN:
            return None
        n = np.array([ax[0] / size, ax[1] / size, 0.0])
        head = geo.head_view()
        d = head.ray(row, col)
        if abs(float(d @ n)) < 1e-6:
            return None
        t = float((tcp - head.pos) @ n) / float(d @ n)
        if t <= 0:
            return None
        v = head.pos + d * t - tcp
        return math.degrees(math.atan2(float(v[2]), abs(float(v @ np.cross([0.0, 0.0, 1.0], n)))))

    def _read_side(self, cam):
        pole = self._read_pole()
        if pole is None:
            self.detail["headset_side"] = "no cradle"
            return None
        cradle = np.asarray(pole["store"]["cradle"], dtype=float)
        view = self.views[cam]
        r, c, depth = view.project(cradle[None])
        if depth[0] <= 0:
            self.detail["headset_side"] = "the cradle is behind the camera"
            return None
        near = [(m, s, float(np.hypot(np.nonzero(m)[0].mean() - r[0], np.nonzero(m)[1].mean() - c[0]))) for m, s in
                self._masks("headset", cam, floor=HEADSET_SIDE_SCORE)]
        found = [(m, s) for m, s, d in near if d <= (HANG_NEAR_READ_M if s >= HEADSET_SCORE else HANG_SIDE_WEAK_NEAR_M) * view.focal / float(depth[0])]
        if not found:
            self.detail["headset_side"] = "no headphones box near the stand"
            return None
        box = max(found, key=lambda ms: ms[1])
        rows, cols = np.nonzero(box[0])
        band = _on_x(view, 0.5 * (rows.min() + rows.max()), 0.5 * (cols.min() + cols.max()), float(cradle[0]))
        top = _on_x(view, float(rows.min()), 0.5 * (cols.min() + cols.max()), float(cradle[0]))
        if band is None or top is None:
            self.detail["headset_side"] = "the band's ray misses the stand's plane"
            return None
        across, came = float(band[1] - cradle[1]), "head cradle" if box[1] >= HEADSET_SCORE else "head cradle, weak box"
        return {"pos": [float(band[0]), float(band[1]), float(top[2])], "yaw": [], "confidence": round(float(box[1]), 3), "views": 1,
                "note": f"side view ({came})", "store": {"cradle": cradle.tolist(), "across_m": round(across, 4), "across_from": came,
                                                         "band_z": round(float(top[2]), 4), "top_px": [int(rows.min()), int(0.5 * (cols.min() + cols.max()))]}}

    # -- the wrist's slot reading ------------------------------------------------------------------------------------
    def _read_slot(self, arm, near):
        cam = f"cam_{arm}_wrist"
        image = self.source.image(cam)
        pose = self.state.get(f"{arm}_ee_pose")
        if image is None or pose is None:
            self.detail["slot"] = "no wrist image"
            return None
        view = self.views[cam]
        prior = self.rack if self.rack is not None else ({"pos": list(near), "yaw_deg": 90.0, "confidence": 0.3, "from": "near"} if near else None)
        if prior is None:
            self._read_rack()
            prior = self.rack
        if prior is None:
            self.detail["slot"] = "no rack reading to read the slot against"
            return None
        top_z = float(prior["pos"][2]) + assets()["slot"]["top_z"]
        base_z = float(prior["pos"][2]) + assets()["slot"]["base_top_z"]
        origin, frame = slot_frame(prior["pos"], prior["yaw_deg"])
        lines = []
        for x1, y1, x2, y2, length in segments(image):
            heading = line_heading(view, (x1, y1), (x2, y2))
            if heading is None:
                continue
            a, b = view.on_plane(y1, x1, top_z), view.on_plane(y2, x2, top_z)
            local = None if a is None or b is None else (np.stack([a, b]) - origin) @ frame
            a, b = view.on_plane(y1, x1, base_z), view.on_plane(y2, x2, base_z)
            base = None if a is None or b is None else (np.stack([a, b]) - origin) @ frame
            lines.append({"seg": (x1, y1, x2, y2), "len": length, "heading": heading, "local": local, "base": base,
                          "off": fold90(heading - prior["yaw_deg"])})
        hand, world = self._classify(lines)
        # round 7: the rack's place across the slot as the wrist sees it (the base's two long edges); the kept reading moves there
        shift = base_shift(lines)
        if shift is not None:
            moved = [float(v) for v in origin + frame @ np.array([0.0, shift, 0.0])]
            prior = dict(prior, pos=moved)
            if self.rack is not None:
                self.rack = dict(self.rack, pos=moved)
        across = None if shift is None else round(float(shift), 4)
        if len(hand) < PLATE_LINES_MIN:  # no heading; the lid's width needs no lines: the tilt in the grip alone (round 4: a plate swung 10
            # degrees in the grip showed one edge, and the reads after the move that swung it gave nothing)
            self.detail["slot"] = {"lines": len(lines), "hand": len(hand), "world": len(world), "note": "the plate's edges are not seen"}
            lid = self._lid_px(image)
            held = {"classified": "lid_only", "lines": {"plate": len(hand), "rack": len(world)}, "lid_px": lid, "rack_across_m": across,
                    "plate_rel_tilt_deg": None if lid < LID_SEEN_PX else round(max(0.0, LID_DEG_PER_PX * (lid - LID_PX_LEVEL)), 1)}
            return {"pos": [float(v) for v in prior["pos"]], "yaw": [], "confidence": 0.1, "views": 1, "note": "wrist (lid only)",
                    "store": {"held": held}}
        pos = [float(v) for v in prior["pos"]]
        if world:
            rack_yaw = _weighted_median([prior["yaw_deg"] + l["off"] for l in world], [l["len"] for l in world]) % 180.0
            self.rack = {"pos": pos, "yaw_deg": rack_yaw, "confidence": min(1.0, 0.25 * len(world)), "t": self.t, "from": "wrist"}
            classified = "seen"
        elif prior.get("from") == "wrist":
            rack_yaw, classified = prior["yaw_deg"], "kept"  # the plate hides the rack: its heading as the wrist last read it
        else:
            self.detail["slot"] = {"lines": len(lines), "hand": len(hand), "world": 0, "note": "the rack is hidden and no wrist reading of it is kept"}
            return None
        plate_yaw = _weighted_median([rack_yaw + fold90(l["heading"] - rack_yaw) for l in hand], [l["len"] for l in hand]) % 180.0
        o2, f2 = slot_frame(pos, rack_yaw)
        tcp_local = (geo.tool_center(pose) - o2) @ f2 - np.array([0.0, 0.0, assets()["slot"]["top_z"]])
        spread = float(np.std([fold90(l["heading"] - plate_yaw) for l in hand])) if len(hand) > 1 else None
        held = {"rel_yaw_deg": round(fold90(plate_yaw - rack_yaw), 2), "plate_yaw_deg": round(plate_yaw, 2), "tcp_local_m": [round(float(v), 4) for v in tcp_local],
                "strip_px": self._strip_px(hand), "lines": {"plate": len(hand), "rack": len(world)}, "classified": classified,
                "plate_spread_deg": None if spread is None else round(spread, 2), "rack_across_m": across}
        lid = self._lid_px(image)
        held.update(lid_px=lid, plate_rel_tilt_deg=None if lid < LID_SEEN_PX else round(max(0.0, LID_DEG_PER_PX * (lid - LID_PX_LEVEL)), 1))
        conf = min(1.0, 0.3 * min(len(hand), 2) + 0.2 * min(len(world), 2)) * (1.0 if classified == "seen" else 0.8)
        if spread is not None and spread > 1.0:
            conf *= 0.5  # the plate's lines disagree: one of them is not the plate's
        self.detail["slot"] = {"held": held}
        return {"pos": [float(v) for v in pos], "yaw": [{"deg": geo.wrap(rack_yaw), "score": 0.5}, {"deg": geo.wrap(rack_yaw + 180.0), "score": 0.5}],
                "confidence": round(conf, 3), "views": 1, "note": f"wrist ({classified})", "store": {"held": held}}

    @staticmethod
    def _classify(lines):
        """(the plate's lines, the rack's lines), by the kept rack reading. The plate's lines run near the slot's heading (the fingers' edges
        are 30-60 degrees off) and span at least half the image's height. A rack line runs along the slot's heading within PRIOR_DEG, lies at
        the wall tops within PRIOR_ACROSS_M of the slot's middle and within the walls' length, and lies outside the plate's band in the
        image (PLATE_BAND_PX beyond its outer lines at the same row): the plate's own short edges and shadow lie over the slot as well."""
        near_heading = [l for l in lines if abs(l["off"]) <= PLATE_DEG]
        hand = [l for l in near_heading if l["len"] >= 0.5 * geo.SHAPE[0]]
        half = assets()["slot"]["x"][1] + 0.02
        world = [l for l in near_heading if l not in hand and l["local"] is not None and abs(l["off"]) <= PRIOR_DEG
                 and np.abs(l["local"][:, 1]).max() <= PRIOR_ACROSS_M and np.abs(l["local"][:, 0]).max() <= half
                 and not StoreLocator._in_band(l, hand)]
        return hand, (world if len(world) >= RACK_LINES_MIN else [])

    @staticmethod
    def _in_band(line, hand):
        x1, y1, x2, y2 = line["seg"]
        row = (y1 + y2) / 2.0
        xs = [hx1 + (row - hy1) * (hx2 - hx1) / (hy2 - hy1) for hx1, hy1, hx2, hy2 in (l["seg"] for l in hand) if abs(hy2 - hy1) > 1e-6]
        return bool(xs) and min(xs) - PLATE_BAND_PX <= (x1 + x2) / 2.0 <= max(xs) + PLATE_BAND_PX

    @staticmethod
    def _lid_px(image):
        """The held plate's lid face across, in pixels: the median over rows in LID_ROWS of the bright, unsaturated pixels in LID_COLS. The
        wrist camera rides on the hand and looks down the plate from over its gripped edge; with the plate's normal along the fingers' line it
        sees the edge (a dark band); with the plate turned in the grip, the lid face widens beside it, about 4.7 pixels a degree (corr 0.94
        with the truth over the reads tilted over 2 degrees in the hand). The lid shows only one way round: a tilt the other way reads 0."""
        img = np.asarray(image)[..., :3].astype(int)
        h, w = img.shape[:2]
        v, lo = img.max(axis=2), img.min(axis=2)
        lid = (v > LID_V) & ((v - lo) * 255 < LID_S * np.maximum(v, 1))
        cols = slice(int(LID_COLS[0] * w), int(LID_COLS[1] * w))
        rows = range(int(LID_ROWS[0] * h), int(LID_ROWS[1] * h), 4)
        return float(np.median([int(lid[y, cols].sum()) for y in rows]))

    @staticmethod
    def _strip_px(hand):
        """The plate's band across, in pixels, at the image's middle row: the spread of its lines there."""
        row = geo.SHAPE[0] / 2.0
        xs = []
        for l in hand:
            x1, y1, x2, y2 = l["seg"]
            if min(y1, y2) <= row <= max(y1, y2) and abs(y2 - y1) > 1e-6:
                xs.append(x1 + (row - y1) * (x2 - x1) / (y2 - y1))
        return round(float(max(xs) - min(xs)), 1) if len(xs) >= 2 else None
