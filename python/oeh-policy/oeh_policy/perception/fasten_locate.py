"""fasten_screws' locator (round 1, experiments/precision/fasten_screws/round1-plan.md S4): the nuts and bolts from the fixed head camera by
colour, with one table-plane homography calibrated offline against the round-0 truth replay (11 first frames, 49 RANSAC inliers; the bolt's
xy leave-one-layout-out median 4.5 mm, p90 8.1 mm). No SAM3, no truth at run time.

Labels: ``bolt_<colour>`` and ``nut_<colour>`` for red, blue, pink, yellow (asset categories 1, 2, 4, 0; category 3 unseen so far). Of a
colour's blobs the larger is the standing bolt in the episode's first observation; a bolt reading is kept from the first observation that
shows it clearly (the bolts do not move) and returned afterwards, as push_T keeps its pad. A nut is the colour's other blob in the current
observation, or the only one.
"""
from __future__ import annotations

import cv2
import numpy as np

H = np.array([[0.00477, -2e-05, -1.52736], [6e-05, -0.0062, 1.24875], [-0.00016, 0.00527, 1.0]])  # pixel -> table xy (m)
ROI = (slice(80, 430), slice(60, 600))  # the table in the head frame
AREA = (20, 2500)  # a lifted nut near the camera can read up to ~2000 px
BOLT_TOP_Z = 0.8175  # bolt centre 0.765 + the nut's seat on the tip (dz 58 mm) - half a nut: where a nut's centre sits on the tip
NUT_REST_Z = 0.7736
COLOURS = ("red", "blue", "pink", "yellow")
CATEGORY = {"yellow": 0, "red": 1, "blue": 2, "pink": 4}
KEEP_MIN_AREA = 150  # a bolt blob this large in the first frames is unobstructed: keep it


def colour_mask(hsv, colour):
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    if colour == "red":
        return ((h <= 3) | (h >= 176)) & (s > 170) & (v > 60)
    if colour == "blue":
        return (np.abs(h - 120) <= 8) & (s > 120) & (v > 50)
    if colour == "pink":
        return (np.abs(h - 150) <= 8) & (s > 40) & (v > 120)
    if colour == "yellow":
        return (np.abs(h - 27) <= 5) & (s > 150) & (v > 120)
    raise ValueError(f"no colour {colour}")


def to_table(px):
    p = np.array([px[0], px[1], 1.0]) @ H.T
    return [float(p[0] / p[2]), float(p[1] / p[2])]


def blobs(image_rgb, colour):
    """The colour's blobs on the table, largest first: {cx, cy, area, h}."""
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    m[ROI] = colour_mask(hsv, colour)[ROI].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    found = [{"cx": float(ce[i][0]), "cy": float(ce[i][1]), "area": int(st[i, cv2.CC_STAT_AREA]), "h": int(st[i, cv2.CC_STAT_HEIGHT])}
             for i in range(1, n) if AREA[0] <= st[i, cv2.CC_STAT_AREA] <= AREA[1]]
    found.sort(key=lambda b: -b["area"])
    return found


X_REACH, Y_RANGE, PART_AREA = 0.455, (-0.30, 0.0), (20, 700)   # where the task puts nuts and bolts on the table (config ranges + margin)


BOLT_X, BOLT_Y, BOLT_MARGIN = (0.15, 0.35), (-0.20, -0.15), 0.025   # the task config's range for a bolt (|x|, y); nuts: |x| <= 0.45, y -0.25..-0.05


def _bolt_place(xy):
    """Whether a blob's table place is where the task's config puts bolts (with the blob-centre error of a standing bolt, up to 7 mm)."""
    return BOLT_X[0] - BOLT_MARGIN <= abs(xy[0]) <= BOLT_X[1] + BOLT_MARGIN and BOLT_Y[0] - BOLT_MARGIN <= xy[1] <= BOLT_Y[1] + BOLT_MARGIN


def _white_mask(hsv):
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return (s < 45) & (v > 170)


def table_parts(image_rgb):
    """Every colour's bolt and nut in a head frame with the hands away (the episode's first observation): {colour: {"bolt": [x, y],
    "nut": [x, y], "areas": [bolt, nut]}}. Five colours: red, blue, pink, yellow as elsewhere in this file, and white (asset category
    3), whose blobs are kept only where no pink part is (pink parts have white highlights) and off the robot's own white housings
    (outside the parts' range or larger than any part). Of a colour's two blobs the one in the bolts' range of the task config is the bolt when only one is there, else the larger."""
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb[..., :3]), cv2.COLOR_RGB2HSV)
    masks = {c: colour_mask(hsv, c).astype(np.uint8) for c in COLOURS}
    near_pink = cv2.dilate(masks["pink"], np.ones((15, 15), np.uint8))
    masks["white"] = (_white_mask(hsv) & (near_pink == 0)).astype(np.uint8)
    out = {}
    for colour, raw in masks.items():
        m = np.zeros(raw.shape, np.uint8)
        m[ROI] = raw[ROI]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
        found = []
        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            xy = to_table([float(ce[i][0]), float(ce[i][1])])
            if PART_AREA[0] <= area <= PART_AREA[1] and abs(xy[0]) <= X_REACH and Y_RANGE[0] <= xy[1] <= Y_RANGE[1]:
                found.append((area, xy))
        found.sort(key=lambda t: -t[0])
        if len(found) >= 2:
            # the two largest: where only one lies where the task puts bolts, that one is the bolt; else the larger (round 1c, hold-out
            # standard g1 l11 and g1 l17: the red nut's blob was the larger and the two were taken for each other)
            if _bolt_place(found[1][1]) and not _bolt_place(found[0][1]):
                found[0], found[1] = found[1], found[0]
            out[colour] = {"bolt": found[0][1], "nut": found[1][1], "areas": [found[0][0], found[1][0]]}
    return out


def _reading(blob, z, note, confidence):
    xy = to_table([blob["cx"], blob["cy"]])
    return {"pos": [xy[0], xy[1], z], "yaw": [], "confidence": round(float(confidence), 3), "views": 1, "note": note,
            "px": [round(blob["cx"], 1), round(blob["cy"], 1)], "area": blob["area"]}


class FastenLocator:
    """Readings of one attempt. ``observe`` once per observation; ``locate`` as often as asked."""

    labels = tuple(f"{kind}_{c}" for kind in ("bolt", "nut") for c in COLOURS) + tuple(f"{k}_{c}" for k in ("seat", "lying") for c in COLOURS + ("white",)) + ("parts",)
    flat_colours = ()

    def __init__(self):
        self.t, self.state, self.source, self.detail = None, None, None, {}
        self.bolts = {}  # colour -> kept reading from the first clear observation
        self.parts = None  # every colour's bolt and nut xy from the attempt's first head frame (round 2: the pick's coarse places)

    def observe(self, t, state, source, box_near=None):
        self.t, self.state, self.source = t, {k: np.asarray(v, dtype=float) for k, v in state.items()}, source
        self.detail = {"t": t}
        image = self.source.image("cam_head")
        if image is None:
            self.detail["error"] = "no head camera"
            return
        if self.parts is None:
            self.parts = table_parts(image)
            self.detail["parts_kept"] = {c: v["areas"] for c, v in self.parts.items()}
        for colour in COLOURS:
            if colour in self.bolts:
                continue
            found = blobs(image, colour)
            if len(found) >= 2 and found[0]["area"] >= KEEP_MIN_AREA:
                self.bolts[colour] = _reading(found[0], BOLT_TOP_Z, f"kept from t={t}: the larger {colour} blob; the bolts do not move",
                                              min(1.0, found[0]["area"] / 300.0))
                self.detail[f"bolt_{colour}_kept"] = self.bolts[colour]["px"]

    def locate(self, label, cameras=None, near=None, crops=False):
        kind, _, colour = label.partition("_")
        if label == "parts":
            return self._parts(current=bool(cameras) and cameras[0] == "cam_head")
        if kind == "seat":
            return self._seat(colour, cameras, near)
        if kind == "lying":
            return self._lying(colour, cameras, near)
        if kind not in ("bolt", "nut") or colour not in COLOURS:
            self.detail["error"] = f"no label {label}"
            return None
        image = None if self.source is None else self.source.image("cam_head")
        if image is None:
            self.detail["error"] = "no head camera"
            return None
        found = blobs(image, colour)
        self.detail[f"{colour}_blobs"] = [(round(b["cx"]), round(b["cy"]), b["area"]) for b in found[:3]]
        if kind == "bolt":
            if colour in self.bolts:
                return dict(self.bolts[colour])
            if not found:
                return None
            # not kept yet: with two blobs the lower one in the image is the one on the table (a lifted nut appears higher)
            blob = max(found[:2], key=lambda b: b["cy"]) if len(found) >= 2 else found[0]
            return _reading(blob, BOLT_TOP_Z, "unkept reading from the current frame", 0.5 * min(1.0, blob["area"] / 300.0))
        if not found:
            return None
        if len(found) >= 2 and colour in self.bolts:
            kept = self.bolts[colour]["px"]
            blob = max(found[:2], key=lambda b: (b["cx"] - kept[0]) ** 2 + (b["cy"] - kept[1]) ** 2)  # the one that is not the bolt
        else:
            blob = found[1] if len(found) >= 2 else found[0]
        return _reading(blob, NUT_REST_Z, "the colour's other blob (a lifted nut reads high: use the arm for a held nut)", 0.5)

    def _seat(self, colour, cameras, near):
        """``seat_<colour>`` with cameras=["cam_<arm>_wrist"]: where the nut that arm holds is over its bolt, from that arm's wrist frame
        (fasten_wrist: round 2). ``pos`` is the bolt's tip; ``seat`` carries nut-minus-bolt (world xy), the nut's place in the hand, how
        well the drawn parts matched and whether the reading is usable (the bolt in view). The head camera is not needed; ``near`` or a
        kept head reading of the bolt only starts the search."""
        from . import fasten_wrist
        cam = (cameras or [None])[0]
        arm = {"cam_left_wrist": "left", "cam_right_wrist": "right"}.get(cam)
        if arm is None or colour not in fasten_wrist.COLOURS:
            self.detail["error"] = f"seat_{colour} takes one of the five colours and cameras=[cam_left_wrist] or [cam_right_wrist]"
            return None
        image = None if self.source is None else self.source.image(cam)
        pose = None if self.state is None else self.state.get(f"{arm}_ee_pose")
        if image is None or pose is None:
            self.detail["error"] = f"no {cam} frame or no {arm}_ee_pose"
            return None
        pose = np.asarray(pose, dtype=float).ravel()
        prior = None
        if near is not None:
            prior = [float(near[0]), float(near[1])]
        elif colour in self.bolts:
            prior = self.bolts[colour]["pos"][:2]
        out = fasten_wrist.read(image, colour, pose[:3], pose[3:7], prior)
        self.detail[f"seat_{colour}"] = {k: out[k] for k in ("ok", "joint_iou", "bolt_visible_px")}
        return {"pos": [out["bolt_xy"][0], out["bolt_xy"][1], fasten_wrist.TABLE_Z + fasten_wrist.BOLT_H], "yaw": [],
                "confidence": round(out["joint_iou"] if out["ok"] else 0.0, 3), "views": 1,
                "note": "the bolt's tip from the wrist camera" if out["ok"] else "the bolt is not in the wrist camera's view (hidden by the nut or out of frame)",
                "seat": {"ok": out["ok"], "arm": arm, "offset": out["offset"], "nut_xy": out["nut_xy"], "nut_in_hand": out["nut_in_hand"],
                         "joint_iou": out["joint_iou"], "bolt_visible_px": out["bolt_visible_px"]}}


    def _parts(self, current=False):
        """``parts``: every colour's bolt and nut xy as the attempt's first head frame showed them (hands at home), in ``seat``. With
        cameras=["cam_head"] a colour's places are taken from the current head frame instead when it shows both of that colour's parts
        and its bolt where the first frame had it (within 15 mm: the bolts do not move, so anything else is a hand or a lifted nut)."""
        if not self.parts:
            self.detail["error"] = "no first-frame parts"
            return None
        out = {c: {"bolt": [float(v) for v in p["bolt"]], "nut": [float(v) for v in p["nut"]], "from": "first"} for c, p in self.parts.items()}
        image = self.source.image("cam_head") if current and self.source is not None else None
        if image is not None:
            seen = table_parts(image)
            for colour, first in self.parts.items():
                now = seen.get(colour)
                if now and float(np.hypot(now["bolt"][0] - first["bolt"][0], now["bolt"][1] - first["bolt"][1])) <= 0.015:
                    out[colour] = {"bolt": [float(v) for v in first["bolt"]], "nut": [float(v) for v in now["nut"]], "from": "current"}
                else:
                    # not two parts of this colour with the bolt where it was: the nut is on its bolt (one blob), hidden, or held
                    out[colour]["skip"] = "not_seen_apart"
        return {"pos": [0.0, 0.0, BOLT_TOP_Z], "yaw": [], "confidence": 0.8, "views": 1, "note": "the bolts' and nuts' places from the head camera", "seat": out}

    def _lying(self, colour, cameras, near):
        """``lying_<colour>`` with cameras=["cam_<arm>_wrist"] and near=[x, y, z]: a nut lying on the table under that hand (the pick)."""
        from . import fasten_wrist
        cam = (cameras or [None])[0]
        arm = {"cam_left_wrist": "left", "cam_right_wrist": "right"}.get(cam)
        if arm is None or colour not in fasten_wrist.COLOURS or near is None:
            self.detail["error"] = f"lying_{colour} takes one of the five colours, cameras=[cam_<arm>_wrist] and near=[x, y, z]"
            return None
        image = None if self.source is None else self.source.image(cam)
        pose = None if self.state is None else self.state.get(f"{arm}_ee_pose")
        if image is None or pose is None:
            self.detail["error"] = f"no {cam} frame or no {arm}_ee_pose"
            return None
        pose = np.asarray(pose, dtype=float).ravel()
        out = fasten_wrist.read_table_nut(image, colour, pose[:3], pose[3:7], near[:2], search_m=0.03)
        self.detail[f"lying_{colour}"] = {k: out.get(k) for k in ("ok", "iou", "area_px", "border", "note")}
        if out.get("nut_xy") is None:
            return None
        return {"pos": [out["nut_xy"][0], out["nut_xy"][1], fasten_wrist.NUT_REST_Z], "yaw": [], "confidence": round(out["iou"] if out["ok"] else 0.0, 3),
                "views": 1, "note": "a nut on the table from the wrist camera", "seat": {"ok": out["ok"], "arm": arm, "iou": out["iou"], "yaw_deg": out["yaw_deg"]}}
