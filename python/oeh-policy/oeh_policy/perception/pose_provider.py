"""PerceptionPoseProvider: what ``oeh_policy.sim_truth.SimTruthProbe.read`` reports, from the public observation alone.

Input per step: the three colour images (through a mask source: SAM3 live, or masks stored offline) and the robot's public state
(end-effector poses, arm joints, gripper commands). No depth, no camera matrices at run time, no simulator read, no reward signal.

Method per object, in the order the evidence allows:

- ``template``: the object's public mesh (pose_library) fitted to its SAM3 masks by silhouette overlap (pooled IoU over the views
  that see it, robot and other objects' pixels unknown). At rest the search is x, y, yaw at the metadata's resting attitude on the
  table or the box floor, the height following that plane (one camera cannot measure depth along its ray). The instance of the class
  and which way round it lies are chosen on first sight, blind, by the silhouette and by the published texture against the image;
  that comparison is repeated while it is free, with tumbled attitudes once it has moved, because an arm can turn it unseen.
  ``ambiguous`` says when neither settled the 180-degree question.
- ``held``: from the step a gripper command closes around the object until it opens, its pose follows the end effector (kinematics
  from the public state), the position corrected by the masks when they agree. The rotation is the one it had when gripped.
- ``colour``: the T and its mat are one flat colour each; once fitted, that colour against the table's gives a crisper mask than
  SAM3 at their 40 pixels, and SAM3 joins the T to the mat when it lies on it. T and mat are told apart by saturation. The mat does
  not move: its pose is the mean of its fits (``static``).
- ``memory``: nothing usable this step: the last pose stands, its confidence decaying with age. An object left in the air falls.

Failure modes reported through ``confidence`` / ``source``: the arm in front of the object (few known pixels), one view only, an object
leaning in the box or on another (its attitude is the nearest searched one, not measured). What the provider cannot report is a turn
in the fingers: the calibration in experiments/review-ladder/perception says which quantities that leaves out of reach.

Judgements (``qualifies``, ``checks``, push_T's three conditions, pack's stages) are the task's rules recomputed from these poses
(``judge_pack``, ``judge_push_t``). One field differs from the probe in meaning: ``arms[arm]['opening']`` is the gripper *command*
(``<arm>_ee_joint_state``), the measured opening being outside the observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import pose_geometry as geo
from .locate_definition import LiveMasks, sam3_candidates  # noqa: F401 - the Service Definition scene.locate owns them; this path stays
from .pose_library import CLASS_OF, Item, Library

SCHEMA = "oeh.perception_pose.v1"
ARMS = ("left", "right")
WRIST = {"cam_left_wrist": "left", "cam_right_wrist": "right"}
FINE = {"t", "t_cushion"}  # flat, small in the head image: compared at three times the pixels
FINE_LABELS = {"t", "target_t"}
UNGRASPED = {"t", "target_t", "box"}  # pushed, never carried: closed fingers near them are not a grasp
STATIC = {"target_t"}
MIN_SCORE = 0.1
MAX_AREA_SHARE = 0.3
HOLD_COMMAND = 0.75  # as the truth triggers' min_hold
GRIP_RADIUS_M = 0.10
NEAR_M = 0.12  # a free object does not jump further than this between steps
ACCEPT_IOU = 0.55  # below it the local search gave up: try other yaws
USABLE_IOU = 0.35  # below it no pose comes from the masks
LOST_STEPS = 6  # steps in memory before the whole image may be searched again
MEMORY_HALF_LIFE_ROWS = 60
BOX_WALL = (0.083, 0.095, 0.0934)  # half width, half length, height of the box's walls (its collision cubes)
BOX_FLOOR_M = 0.004
STACK_DZ_M = 0.025
PHOTO_WEIGHT = 0.01  # IoU per Lab unit of texture disagreement
NO_TEXTURE_ERROR = 40.0  # what an instance without a published texture is charged: about a wrong instance's disagreement
BOX_NEAR_M = 0.04  # the box is only ever nudged
FOUND_TOTAL = 0.35  # silhouette and texture together must say this much before a lost object is believed to be somewhere else
WORKSPACE_MIN_Y = -0.45  # the platform at the robot's base begins here: nothing the tasks place lies on it
AMBIGUOUS_MARGIN = 0.01
FLIP_MARGIN = 0.03  # how much better the other way round must look, in two steps running, to turn a tracked object
ROBOT_MASK_PX = 5000  # a candidate this large and mostly on the robot's outline is the robot


@dataclass
class Track:
    label: str
    item: Item
    rot: np.ndarray
    pos: np.ndarray
    confidence: float
    source: str
    iou: float = 0.0
    views: int = 0
    ambiguous: bool = False
    held: str | None = None
    grip_rot: np.ndarray | None = None
    grip_pos: np.ndarray | None = None
    seen_at: int = 0
    in_box: bool = False
    lost: int = 0
    flip_votes: int = 0
    judged_at: np.ndarray | None = None  # where the attitude was last searched in full
    left_rot: np.ndarray | None = None  # the pose it had when the fingers closed: where it stays if they closed beside it
    left_pos: np.ndarray | None = None
    fits: list = field(default_factory=list)  # a static object's accepted positions and rotations


class StoredMasks:
    """Masks computed beforehand (experiments/review-ladder/perception/node/masks.py)."""

    def __init__(self, meta, arrays, t, frame_dir=None):
        self.by, self.t, self.frame_dir, self.images = {}, t, frame_dir, {}
        shape = tuple(meta["shape"])
        for entry in meta["index"]:
            if entry["t"] == t:
                mask = np.unpackbits(arrays[entry["key"]])[:shape[0] * shape[1]].reshape(shape).astype(bool)
                self.by.setdefault((entry["name"], entry["cam"]), []).append((mask, float(entry["score"])))

    def masks(self, name, cam):
        return self.by.get((name, cam), [])

    def image(self, cam):
        if self.frame_dir is None:
            return None
        if cam not in self.images:
            self.images[cam] = cv2.cvtColor(cv2.imread(f"{self.frame_dir}/f{self.t:04d}_{cam}.png"), cv2.COLOR_BGR2RGB)
        return self.images[cam]


def robot_unknown(views, state):
    """Per view, the pixels that may show the robot (pyrualean's outline from the public joints); empty when it is unavailable."""
    out = {cam: np.zeros(geo.SHAPE, dtype=bool) for cam in views}
    try:
        from pyrualean.hosts import robodojo_sight as sight
    except ImportError:
        return out
    for cam, view in views.items():
        pinhole = sight.View([[view.focal, 0, view.cx], [0, view.focal, view.cy], [0, 0, 1]], view.pose)
        try:
            # tight: an object between the open fingers is seen, and at the start it is often there
            out[cam] = sight.robot_pixels(pinhole, state, own=WRIST.get(cam), pad_px=0.0, between=False)
        except Exception:  # noqa: BLE001 - an outline we cannot draw is an empty outline, reported by a lower IoU
            pass
    return out


def _centroid(mask):
    r, c = np.nonzero(mask)
    return float(r.mean()), float(c.mean())


def _about(axis, deg) -> np.ndarray:
    return geo.rotvec(np.asarray(axis, dtype=float) * math.radians(deg))


TUMBLES = tuple(_about(axis, deg) for axis, deg in (((1, 0, 0), 180), ((0, 1, 0), 180), ((1, 0, 0), 90), ((1, 0, 0), -90), ((0, 1, 0), 90), ((0, 1, 0), -90)))


class PerceptionPoseProvider:
    """One episode's estimates. ``step(t, state, source)`` after each observation; call in time order."""

    def __init__(self, labels, library: Library):
        self.labels = list(labels)
        self.library = library
        self.tracks: dict = {}
        self.origin = None  # the end-effector poses of the first observation: the "back to origin" reference
        self.colours = {}  # label -> (Lab median, tolerance, whether lightness counts)
        self.commands = {}  # arm -> the gripper command of the previous step
        self.t = 0

    # ------------------------------------------------------------------------------------------ one step

    def step(self, t, state, source) -> dict:
        self.t = t
        state = {k: np.asarray(v, dtype=float) for k, v in state.items()}
        if self.origin is None:
            self.origin = {arm: state[f"{arm}_ee_pose"].copy() for arm in ARMS}
        self.views = geo.views_of(state)
        self.state, self.source = state, source
        self.robot = robot_unknown(self.views, state)
        self.unknown_extra = {cam: np.zeros(geo.SHAPE, dtype=bool) for cam in self.views}
        self.claimed = {cam: np.zeros(geo.SHAPE, dtype=bool) for cam in self.views}
        self.mask_cache, self.lab_cache, self.colour_cache = {}, {}, {}
        self.closing = self._closing()
        if "t" in self.labels and "t" not in self.tracks:
            self._first_push_t()
        order = sorted(self.labels, key=lambda label: (label != "box", label))  # the box first: it occludes what is in it
        new = [label for label in order if label not in self.tracks]
        if new:
            self._first_many(new)
        for label in order:
            if label not in new and label in self.tracks:
                self._update(label)
            self._note_occluder(label)
        self.commands = {arm: self._command(arm) for arm in ARMS}
        return self.read()

    def read(self) -> dict:
        objects = {}
        for label in self.labels:
            track = self.tracks.get(label)
            if track is None:
                objects[label] = {"pos": None, "quat": None, "confidence": 0.0, "source": "none"}
                continue
            objects[label] = {"pos": [round(float(v), 6) for v in track.pos], "quat": [round(float(v), 6) for v in geo.matrix_quat(track.rot)],
                              "confidence": round(track.confidence, 3), "source": track.source, "iou": round(track.iou, 3),
                              "views": track.views, "ambiguous": track.ambiguous, "instance": track.item.name,
                              "held": track.held, "age_rows": self.t - track.seen_at}
        arms = {}
        for arm in ARMS:
            pose = self.state[f"{arm}_ee_pose"]
            arms[arm] = {"pos": [float(v) for v in pose[:3]], "quat": [float(v) for v in pose[3:7]], "opening": self._command(arm), "opening_is_command": True}
        out = {"schema": SCHEMA, "objects": objects, "arms": arms, "native_step": self.t}
        if "box" in self.labels and "box" in self.tracks:
            judged = judge_pack(self.tracks, arms)
            for label, entry in judged["groups"].items():
                objects[label].update(entry)
            out.update(stages=judged["stages"], stage_count=sum(judged["stages"]), success_checks=judged["success_checks"], success=None)
        elif "t" in self.labels and "t" in self.tracks and "target_t" in self.tracks:
            checks = judge_push_t(self.tracks, arms, self.origin)
            out.update(stages=[], stage_count=None, success_checks=checks, success=all(checks))
        else:
            out.update(stages=[], stage_count=None, success_checks=[], success=None)
        return out

    # ------------------------------------------------------------------------------------------ what the arms do

    def _command(self, arm) -> float:
        return float(np.ravel(self.state[f"{arm}_ee_joint_state"])[0])

    def _closing(self) -> dict:
        """label -> arm: the object nearest the tool centre of an arm whose command closed since the last step."""
        out = {}
        for arm in ARMS:
            if self._command(arm) > HOLD_COMMAND or self.commands.get(arm, 1.0) <= HOLD_COMMAND:
                continue
            tcp = geo.tool_center(self.state[f"{arm}_ee_pose"])
            best, best_d = None, GRIP_RADIUS_M
            for label, track in self.tracks.items():
                if label in UNGRASPED or track.held:
                    continue
                d = float(np.linalg.norm(tcp - track.pos))
                if d <= best_d:
                    best, best_d = label, d
            if best is not None:
                out[best] = arm
        return out

    # ------------------------------------------------------------------------------------------ masks and scores

    def _masks(self, label, cam):
        key = (label, cam)
        if key not in self.mask_cache:
            name = "bowl" if CLASS_OF[label] == "bowl" else label
            out = []
            for mask, score in self.source.masks(name, cam):
                area = mask.sum()
                if score < MIN_SCORE or area > MAX_AREA_SHARE * mask.size or area < 12:
                    continue
                if area > ROBOT_MASK_PX and (mask & self.robot[cam]).sum() > 0.6 * area:
                    continue
                if cam == "cam_head":
                    on_table = self.views[cam].on_plane(*_centroid(mask), geo.TABLE_Z)
                    if on_table is not None and on_table[1] < WORKSPACE_MIN_Y:
                        continue
                out.append((mask, score))
            colour = self._colour_mask(label, cam)
            self.colour_cache[key] = colour
            if colour is not None:
                out.append((colour, 0.9))
            self.mask_cache[key] = out
        claimed = self.claimed[cam]
        return [(m, s) for m, s in self.mask_cache[key] if (m & claimed).sum() < 0.5 * m.sum()]

    def _lab(self, cam):
        if cam not in self.lab_cache:
            image = self.source.image(cam) if hasattr(self.source, "image") else None
            self.lab_cache[cam] = None if image is None else cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        return self.lab_cache[cam]

    def _learn_colour(self, label, mask):
        """This flat object's colour against the table around it, from its first fitted head mask."""
        lab = self._lab("cam_head")
        if lab is None:
            return
        core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.sum() < 30:
            core = mask
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        here, there = np.median(lab[core], axis=0), np.median(lab[ring], axis=0)
        use_l = label in STATIC  # the T's own shading spans its lightness; the mat is one lightness
        axes = slice(0, 3) if use_l else slice(1, 3)
        self.colours[label] = (here, float(np.clip(0.5 * np.linalg.norm((here - there)[axes]), 8.0, 30.0)), use_l)

    def _colour_mask(self, label, cam):
        """The pixels of this object's colour, the part nearest where it should be; None without a model or a part."""
        model, track, lab = self.colours.get(label), self.tracks.get(label), self._lab(cam)
        if model is None or track is None or lab is None:
            return None
        row, col, depth = self.views[cam].project(track.pos)
        if depth <= 0.03:
            return None
        here, tolerance, use_l = model
        diff = lab - here
        distance = np.linalg.norm(diff if use_l else diff[..., 1:], axis=-1)
        hit = (distance < tolerance) & ~self.robot[cam]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8), connectivity=8)
        reach = 90.0 if cam == "cam_head" else 350.0
        best, best_d = 0, reach
        for k in range(1, count):
            if not 25 <= stats[k, cv2.CC_STAT_AREA] <= 40000:
                continue
            ys, xs = np.nonzero(labels == k)
            d = float(np.min(np.hypot(ys - row, xs - col)))
            if d < best_d:
                best, best_d = k, d
        return labels == best if best else None

    def _known(self, cam):
        return ~self.robot[cam] & ~self.unknown_extra[cam]

    def _note_occluder(self, label):
        """What this object shows is unknown to the objects judged after it, and its masks are theirs no more."""
        track = self.tracks.get(label)
        if track is None or track.source == "memory" or CLASS_OF[label] == "box":
            return
        for cam, view in self.views.items():
            bounds = geo.mesh_bounds(view, track.item.vertices, track.rot, track.pos)
            if bounds is None:
                continue
            crop = geo.Crop(*bounds)
            sil = geo.silhouette(view, track.item.vertices, track.item.faces, track.rot, track.pos, crop)
            self.unknown_extra[cam][crop.r0:crop.r1, crop.c0:crop.c1] |= sil
            self.claimed[cam][crop.r0:crop.r1, crop.c0:crop.c1] |= sil

    def _box_walls(self, cam):
        """The silhouette of the box's walls in this view: what stands in front of an object inside it."""
        box = self.tracks.get("box")
        out = np.zeros(geo.SHAPE, dtype=bool)
        if box is None:
            return out
        hx, hy, h = BOX_WALL
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        view = self.views[cam]
        crop = geo.Crop(0, geo.SHAPE[0], 0, geo.SHAPE[1])
        for (x0, y0), (x1, y1) in (((-hx, -hy), (hx, -hy)), ((hx, -hy), (hx, hy)), ((hx, hy), (-hx, hy)), ((-hx, hy), (-hx, -hy))):
            v = np.array([[x0, y0, 0.003], [x1, y1, 0.003], [x1, y1, h], [x0, y0, h]])
            if (view.project(v @ box.rot.T + box.pos)[2] > 0.03).all():
                out |= geo.silhouette(view, v, faces, box.rot, box.pos, crop)
        return out

    def _score(self, item, rot, pos, picks) -> float:
        inter = union = 0
        scale = 3 if item.cls in FINE else 1
        for cam, (mask, known) in picks.items():
            view = self.views[cam]
            bounds = geo.mesh_bounds(view, item.vertices, rot, pos)
            r, c = np.nonzero(mask)
            if bounds is None:
                union += len(r)
                continue
            crop = geo.Crop(min(bounds[0], r.min()), max(bounds[1], r.max() + 1), min(bounds[2], c.min()), max(bounds[3], c.max() + 1), scale)
            sil = geo.silhouette(view, item.vertices, item.faces, rot, pos, crop)
            m, k = crop.cut(mask), crop.cut(known)
            inter += int((sil & m & k).sum())
            union += int(((sil | m) & k).sum())
        return inter / union if union else 0.0

    def _photo_error(self, item, rot, pos, cam, mask):
        """How far the published texture is from the image over the visible surface inside the mask (Lab units, global tint
        removed); None without a texture, an image or enough samples."""
        lab = self._lab(cam)
        if lab is None or item.points is None:
            return None
        view = self.views[cam]
        r, c, d = view.project(item.points @ rot.T + pos)
        ok = (d > 0.03) & (r >= 0) & (c >= 0) & (r < geo.SHAPE[0]) & (c < geo.SHAPE[1])
        if ok.sum() < 30:
            return None
        ri, ci, di, colours = r[ok].astype(int), c[ok].astype(int), d[ok], item.colours[ok]
        cell = (ri // 4) * 1000 + ci // 4  # the nearest surface in each 4-pixel cell is the visible one
        nearest = np.full(cell.max() + 1, np.inf)
        np.minimum.at(nearest, cell, di)
        use = (di <= nearest[cell] + 0.012) & mask[ri, ci] & ~self.robot[cam][ri, ci]
        if use.sum() < 30:
            return None
        diff = lab[ri[use], ci[use]] - colours[use]
        bias = np.median(diff, axis=0)
        return float(np.median(np.abs(diff - bias) * np.array([0.5, 1.0, 1.0]), axis=0).sum() + 0.2 * np.abs(bias[1:]).sum())

    def _total(self, item, rot, pos, iou, mask) -> float:
        """Silhouette and texture as one number, in the head view."""
        error = self._photo_error(item, rot, pos, "cam_head", mask)
        if error is None:
            error = NO_TEXTURE_ERROR if item.points is None else 0.0
        return iou - PHOTO_WEIGHT * error

    def _picks(self, label, item, rot, pos, floor_head=0.2, floor_wrist=0.3):
        """Per view the mask that is this object at this pose: the candidate overlapping its predicted silhouette best."""
        picks = {}
        track = self.tracks.get(label)
        for cam, view in self.views.items():
            if geo.mesh_bounds(view, item.vertices, rot, pos) is None:
                continue
            known = self._known(cam)
            if track is not None and track.in_box:
                known = known & ~self._box_walls(cam)
            best, best_iou = None, 0.0
            candidates = self._masks(label, cam)
            colour = self.colour_cache.get((label, cam))
            if colour is not None and self._score(item, rot, pos, {cam: (colour, known)}) >= 0.3:
                candidates = [(colour, 0.9)]  # a T on its mat: SAM's mask is the two together, which pulls the fit to the mat's centre
            for mask, score in candidates:
                iou = self._score(item, rot, pos, {cam: (mask, known)})
                if iou > best_iou:
                    best, best_iou = mask, iou
            if best is not None and best_iou >= (floor_head if cam == "cam_head" else floor_wrist):
                picks[cam] = (best, known)
        return picks

    # ------------------------------------------------------------------------------------------ search

    def _refine(self, item, rot, pos, picks, mode="xyy", plane=None, levels=None):
        """Pattern search. 'xyy': x, y, yaw; 'tilt': and the two tilts; 'pos': x, y, z only. With a plane the height follows it."""
        best = self._score(item, rot, pos, picks)
        fine = item.cls in FINE
        levels = levels or (((0.003, 2.0), (0.001, 0.7), (0.0004, 0.3)) if fine else ((0.008, 5.0), (0.003, 2.0), (0.001, 1.0)))
        for dxy, dang in levels:
            for _ in range(3):
                moved = False
                proposals = [("x", dxy), ("x", -dxy), ("y", dxy), ("y", -dxy)]
                if mode == "pos":
                    proposals += [("z", dxy), ("z", -dxy)]
                else:
                    proposals += [("yaw", dang), ("yaw", -dang)]
                if mode == "tilt":
                    proposals += [("rx", dang), ("rx", -dang), ("ry", dang), ("ry", -dang)]
                for kind, step in proposals:
                    r, p = rot, pos.copy()
                    if kind == "x":
                        p[0] += step
                    elif kind == "y":
                        p[1] += step
                    elif kind == "z":
                        p[2] += step
                    elif kind == "yaw":
                        r = geo.rz(step) @ rot
                    elif kind == "rx":
                        r = geo.rotvec((math.radians(step), 0, 0)) @ rot
                    else:
                        r = geo.rotvec((0, math.radians(step), 0)) @ rot
                    if plane is not None:
                        p[2] = item.rest_z(r, plane)
                    score = self._score(item, r, p, picks)
                    if score > best + 1e-4:
                        best, rot, pos, moved = score, r, p, True
                if not moved:
                    break
        return rot, pos, best

    def _recentre(self, item, rot, pos, cam, mask):
        """Shift x, y so the silhouette's centroid falls on the mask's, keeping the height."""
        view = self.views[cam]
        target = _centroid(mask)
        for _ in range(2):
            bounds = geo.mesh_bounds(view, item.vertices, rot, pos, pad=2)
            if bounds is None:
                return pos
            crop = geo.Crop(*bounds)
            sil = geo.silhouette(view, item.vertices, item.faces, rot, pos, crop)
            if not sil.any():
                return pos
            r, c = np.nonzero(sil)
            here = view.on_plane(r.mean() + crop.r0, c.mean() + crop.c0, pos[2])
            there = view.on_plane(target[0], target[1], pos[2])
            if here is None or there is None:
                return pos
            pos = pos.copy()
            pos[:2] += (there - here)[:2]
        return pos

    def _wide(self, items, plane, mask, yaw_step=15.0):
        """One head mask, every instance, attitude and yaw: per instance its best pose, best instance first."""
        cam = "cam_head"
        known = ~self.unknown_extra[cam]  # whole-image search: where the arm is, a mask of the arm must not fit for lack of pixels
        row, col = _centroid(mask)
        results = []
        for item in items:
            best = None
            for rest in item.places.values():
                for yaw in np.arange(0.0, 360.0, yaw_step):
                    rot = geo.rz(yaw) @ rest
                    start = self.views[cam].on_plane(row, col, item.rest_z(rot, plane))
                    if start is None:
                        continue
                    pos = self._recentre(item, rot, start, cam, mask)
                    iou = self._score(item, rot, pos, {cam: (mask, known)})
                    if best is None or iou > best["iou"]:
                        best = {"iou": iou, "item": item, "rot": rot, "pos": pos, "mask": mask, "plane": plane}
            if best is not None:
                results.append(best)
        results.sort(key=lambda x: -x["iou"])
        return results

    def _decide(self, results):
        """The wide search's best instances refined, each both ways round; silhouette and texture choose."""
        hypotheses = []
        for entry in results:
            item, mask, plane = entry["item"], entry["mask"], entry["plane"]
            picks = {"cam_head": (mask, ~self.unknown_extra["cam_head"])}
            rot, pos, iou = self._refine(item, entry["rot"], entry["pos"], picks, plane=plane)
            flip = geo.rz(180.0) @ rot
            flip_pos = pos.copy()
            flip_pos[2] = item.rest_z(flip, plane)
            flip_pos = self._recentre(item, flip, flip_pos, "cam_head", mask)
            flip, flip_pos, flip_iou = self._refine(item, flip, flip_pos, picks, plane=plane)
            pair = []
            for r, p, i in ((rot, pos, iou), (flip, flip_pos, flip_iou)):
                pair.append({"item": item, "rot": r, "pos": p, "iou": i, "total": self._total(item, r, p, i, mask), "plane": plane})
            pair.sort(key=lambda x: -x["total"])
            pair[0]["ambiguous"] = pair[0]["total"] - pair[1]["total"] < AMBIGUOUS_MARGIN
            hypotheses.append(pair[0])
        hypotheses.sort(key=lambda x: -x["total"])
        return hypotheses[0] if hypotheses else None

    def _set(self, label, item, rot, pos, iou, views, source, ambiguous=False, in_box=False, held=None):
        previous = self.tracks.get(label)
        track = Track(label, item, rot, pos, confidence=float(np.clip((iou - 0.3) / 0.5, 0.05, 1.0)), source=source, iou=float(iou), views=views,
                      ambiguous=ambiguous, seen_at=self.t, in_box=in_box, held=held)
        if previous is not None:
            for kept in ("grip_rot", "grip_pos", "fits", "flip_votes", "judged_at", "left_rot", "left_pos"):
                setattr(track, kept, getattr(previous, kept))
        self.tracks[label] = track
        return track

    def _in_box_xy(self, pos) -> bool:
        box = self.tracks.get("box")
        if box is None:
            return False
        local = box.rot.T @ (np.asarray(pos, dtype=float) - box.pos)
        return abs(local[0]) < BOX_WALL[0] and abs(local[1]) < BOX_WALL[1]

    def _plane(self, label, pos) -> float:
        """The plane this object rests on where it is: the table, the box floor, or the bowls below it."""
        if label != "box" and self._in_box_xy(pos):
            return float(self.tracks["box"].pos[2] + BOX_FLOOR_M)
        if CLASS_OF[label] == "bowl":
            below = sum(1 for other, track in self.tracks.items() if other != label and not track.held
                        and np.linalg.norm(track.pos[:2] - np.asarray(pos)[:2]) < 0.06 and track.pos[2] < pos[2] - 0.005)
            return geo.TABLE_Z + STACK_DZ_M * below
        return geo.TABLE_Z

    # ------------------------------------------------------------------------------------------ first sight

    def _first_many(self, labels):
        """Objects not yet seen: each takes one head mask, best fit first, so 'tool' cannot take the toothbrush from it."""
        pairs = []
        cam = "cam_head"
        for label in labels:
            items = self._instances(label)
            for mask, score in sorted(self._masks(label, cam), key=lambda x: -x[1])[:5]:
                results = self._wide(items, geo.TABLE_Z, mask, yaw_step=120.0 if CLASS_OF[label] == "bowl" else 30.0)
                if results:
                    pairs.append((results[0]["iou"] + 0.2 * score, label, mask, results[0]["iou"]))
        pairs.sort(key=lambda x: -x[0])
        taken, done = [], set()
        for _, label, mask, iou in pairs:
            if label in done or iou < USABLE_IOU:
                continue
            if any((mask & other).sum() > 0.5 * min(mask.sum(), other.sum()) for other in taken):
                continue
            chosen = self._decide(self._wide(self._instances(label), geo.TABLE_Z, mask, yaw_step=120.0 if CLASS_OF[label] == "bowl" else 15.0))
            if chosen is None:
                continue
            self._set(label, chosen["item"], chosen["rot"], chosen["pos"], chosen["iou"], 1, "template", ambiguous=chosen.get("ambiguous", False))
            taken.append(mask)
            done.add(label)
            if label in FINE_LABELS:
                self._learn_colour(label, mask)
            if label in STATIC:
                self.tracks[label].fits.append((chosen["pos"].copy(), chosen["rot"].copy()))

    def _instances(self, label):
        """The instances this label may be: three bowls are one instance, once one of them is known."""
        if CLASS_OF[label] == "bowl":
            for other, track in self.tracks.items():
                if CLASS_OF[other] == "bowl":
                    return [track.item]
        return self.library.of_label(label)

    def _first_push_t(self):
        """T and mat on first sight: their prompts find both; of the shapes that fit, the more saturated is the T."""
        image = self.source.image("cam_head") if hasattr(self.source, "image") else None
        pool = [(m, s) for m, s in self.source.masks("t", "cam_head") + self.source.masks("target_t", "cam_head") if 50 <= m.sum() <= 6000]
        if image is None or not pool:
            return
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        fits = []
        t_items = self.library.of_label("t")[:1]
        for mask, _ in pool:
            results = self._wide(t_items, geo.TABLE_Z, mask, yaw_step=30.0)
            if results:
                fits.append((results[0]["iou"], float(np.median(hsv[..., 1][mask])), mask))
        best_fit = max((f[0] for f in fits), default=0.0)
        shaped = [f for f in fits if f[0] >= max(0.45, best_fit - 0.25)]
        if not shaped:
            return
        t_mask = max(shaped, key=lambda f: f[1])[2]
        mat_mask, mat_fit = None, 0.45
        for _, mask in {id(f[2]): (f, f[2]) for f in fits}.values():  # the mat by its own shape
            if (mask & t_mask).sum() < 0.3 * mask.sum():
                results = self._wide(self.library.of_label("target_t"), geo.TABLE_Z, mask, yaw_step=30.0)
                if results and results[0]["iou"] > mat_fit:
                    mat_mask, mat_fit = mask, results[0]["iou"]
        for label, chosen in (("t", t_mask), ("target_t", mat_mask)):
            if chosen is None:
                continue
            decided = self._decide(self._wide(self.library.of_label(label), geo.TABLE_Z, chosen, yaw_step=15.0))
            if decided is None:
                continue
            self._set(label, decided["item"], decided["rot"], decided["pos"], decided["iou"], 1, "template", ambiguous=decided.get("ambiguous", False))
            self._learn_colour(label, chosen)
            if label in STATIC:
                self.tracks[label].fits.append((decided["pos"].copy(), decided["rot"].copy()))

    # ------------------------------------------------------------------------------------------ later steps

    def _update(self, label):
        track = self.tracks[label]
        if label in STATIC and track.fits:
            self._update_static(track, label)
            return
        released = False
        if label not in UNGRASPED:
            arm = track.held
            if arm is not None and self._command(arm) > HOLD_COMMAND:
                track.held, arm, released = None, None, True
            if arm is None and label in self.closing:
                arm = self.closing[label]
                ee = self.state[f"{arm}_ee_pose"]
                rot_ee = geo.quat_matrix(ee[3:7])
                track.grip_rot, track.grip_pos, track.held = rot_ee.T @ track.rot, rot_ee.T @ (track.pos - ee[:3]), arm
                track.left_rot, track.left_pos = track.rot, track.pos.copy()
            if arm is not None:
                if self._update_held(track, arm):
                    return
                track.held = None
        self._update_free(track, label, released)

    def _update_held(self, track, arm) -> bool:
        """The pose that follows the end effector, the rotation as gripped (a partial mask in the fingers cannot correct it: it
        would drift). False when the images deny it: the hand has moved on and a confident head mask of this object still lies
        where it was when the fingers closed (they closed beside it, or it slipped at once)."""
        ee = self.state[f"{arm}_ee_pose"]
        rot_ee = geo.quat_matrix(ee[3:7])
        rot, pos = rot_ee @ track.grip_rot, ee[:3] + rot_ee @ track.grip_pos
        picks = self._picks(track.label, track.item, rot, pos)
        if "cam_head" not in picks and np.linalg.norm(pos - track.left_pos) > 0.03:
            known = self._known("cam_head")
            if any(score >= 0.5 and self._score(track.item, track.left_rot, track.left_pos, {"cam_head": (mask, known)}) >= 0.5
                   for mask, score in self._masks(track.label, "cam_head")):
                return False
        if picks:
            _, pos2, iou = self._refine(track.item, rot, pos, picks, "pos", levels=((0.004, 3.0), (0.002, 1.5)))
            if iou >= ACCEPT_IOU and np.linalg.norm(pos2 - pos) < 0.03:
                track.grip_pos = rot_ee.T @ (pos2 - ee[:3])
                self._set(track.label, track.item, rot, pos2, iou, len(picks), "held_masks", held=arm)
                return True
            base = self._score(track.item, rot, pos, picks)
            self._set(track.label, track.item, rot, pos, max(base, 0.3), len(picks), "held_kinematic", held=arm)
            return True
        self._set(track.label, track.item, rot, pos, 0.4, 0, "held_kinematic", held=arm)
        return True

    def _flat(self, item, rot):
        """The resting attitude with this rotation's heading: what a released object lands as on the table."""
        best = None
        forward = rot @ np.array([1.0, 0.0, 0.0])
        for rest in item.places.values():
            candidate = geo.rz(geo.wrap(geo.heading(forward) - geo.heading(rest @ np.array([1.0, 0.0, 0.0])))) @ rest
            if best is None or np.trace(candidate.T @ rot) > np.trace(best.T @ rot):
                best = candidate
        return best if best is not None else rot

    def _update_free(self, track, label, released=False):
        item = track.item
        before = track.pos.copy()
        lost = track.lost
        reach = (BOX_NEAR_M if label == "box" else NEAR_M) * (1.0 + 0.5 * lost)
        track.in_box = label != "box" and self._in_box_xy(track.pos)
        plane = self._plane(label, track.pos)
        mode = "tilt" if label == "box" else "xyy"
        starts = [(track.rot, track.pos.copy())]
        if released or abs(track.pos[2] - item.rest_z(track.rot, plane)) > 0.03:
            starts.append((self._flat(item, track.rot), track.pos.copy()))
        best = None
        cam = "cam_head"
        for rot, pos in starts:
            pos[2] = item.rest_z(rot, plane)
            picks = self._picks(label, item, rot, pos, floor_head=0.1, floor_wrist=0.35)
            if cam not in picks:
                near = self._near_mask(label, pos, reach)
                if near is not None:
                    picks[cam] = (near, self._known(cam) & ~self._box_walls(cam) if track.in_box else self._known(cam))
            if not picks:
                continue
            if cam in picks:
                pos = self._recentre(item, rot, pos, cam, picks[cam][0])
                pos[2] = item.rest_z(rot, plane)
            rot2, pos2, iou = self._refine(item, rot, pos, picks, mode, plane=plane)
            if iou < ACCEPT_IOU and cam in picks:
                for turn in (-40.0, -20.0, 20.0, 40.0):
                    r = geo.rz(turn) @ rot
                    p = self._recentre(item, r, pos, cam, picks[cam][0])
                    p[2] = item.rest_z(r, plane)
                    r3, p3, i3 = self._refine(item, r, p, picks, mode, plane=plane)
                    if i3 > iou:
                        rot2, pos2, iou = r3, p3, i3
            if np.linalg.norm(pos2[:2] - before[:2]) > reach:
                continue
            if best is None or iou > best[2]:
                best = (rot2, pos2, iou, len(picks), picks.get(cam, (None,))[0])
        if best is not None and best[2] >= USABLE_IOU:
            rot, pos, iou, views, mask = best
            if lost >= 2 and mask is not None and label != "box":  # it was out of sight: it may have turned any way
                decided = self._decide(self._wide([item], plane, mask, yaw_step=30.0))
                if decided is not None and decided["iou"] >= iou - 0.05 and np.linalg.norm(decided["pos"][:2] - before[:2]) <= reach:
                    rot, pos, iou = decided["rot"], decided["pos"], decided["iou"]
            if lost >= 1 and mask is not None and np.linalg.norm(pos[:2] - before[:2]) > NEAR_M and self._total(item, rot, pos, iou, mask) < FOUND_TOTAL:
                best = None  # further than a step away, and it does not look like the thing
        if best is not None and best[2] >= USABLE_IOU:
            track = self._set(label, item, rot, pos, iou, views, "template", ambiguous=track.ambiguous, in_box=label != "box" and self._in_box_xy(pos))
            if mask is not None and label != "box" and CLASS_OF[label] != "bowl":
                self._rejudge(track, label, mask, plane, urgent=released or lost >= 2)
            return
        # nothing near: the last pose stands; an object left in the air at least falls
        if released or track.pos[2] > item.rest_z(track.rot, plane) + 0.03:
            track.rot = self._flat(item, track.rot) if not track.in_box else track.rot
            track.pos = track.pos.copy()
            track.pos[2] = item.rest_z(track.rot, plane)
        track.lost += 1
        track.source = "memory"
        track.confidence = float(max(0.05, track.confidence * 0.5 ** (10.0 / MEMORY_HALF_LIFE_ROWS)))
        if track.lost >= LOST_STEPS:
            self._reacquire(track, label)

    def _rejudge(self, track, label, mask, plane, urgent=False):
        """Which way round, again, from the mask it has now: an arm can turn it, or tumble it, while no step sees the turn. The other
        way round is compared every step; the tumbled attitudes when it has moved since they were last searched."""
        item = track.item
        levels = ((0.003, 2.0), (0.001, 1.0))
        picks = {"cam_head": (mask, self._known("cam_head"))}
        here = self._total(item, track.rot, track.pos, self._score(item, track.rot, track.pos, picks), mask)
        starts = [geo.rz(180.0) @ track.rot]
        moved = track.judged_at is None or np.linalg.norm(track.pos - track.judged_at) > 0.015
        if (urgent or moved) and item.cls not in FINE:
            track.judged_at = track.pos.copy()
            quick = []
            for tumble in TUMBLES:
                for yaw in np.arange(0.0, 360.0, 30.0):
                    rot = geo.rz(yaw) @ track.rot @ tumble
                    pos = track.pos.copy()
                    pos[2] = item.rest_z(rot, plane)
                    pos = self._recentre(item, rot, pos, "cam_head", mask)
                    quick.append((self._score(item, rot, pos, picks), len(quick), rot))
            starts += [entry[2] for entry in sorted(quick, key=lambda x: (-x[0], x[1]))[:3]]
        best = None
        for start in starts:
            pos = track.pos.copy()
            pos[2] = item.rest_z(start, plane)
            pos = self._recentre(item, start, pos, "cam_head", mask)
            rot, pos, iou = self._refine(item, start, pos, picks, plane=plane, levels=levels)
            there = self._total(item, rot, pos, iou, mask)
            if best is None or there > best[0]:
                best = (there, rot, pos, iou)
        there, rot, pos, iou = best
        track.ambiguous = abs(there - here) < AMBIGUOUS_MARGIN
        track.flip_votes = track.flip_votes + 1 if there > here + FLIP_MARGIN else 0
        if track.flip_votes >= (1 if urgent else 2):
            track.rot, track.pos, track.iou, track.flip_votes = rot, pos, iou, 0

    def _near_mask(self, label, pos, reach=NEAR_M):
        """The candidate head mask whose centre lies within reach of this position on its plane; the nearest."""
        best, best_d = None, reach
        view = self.views["cam_head"]
        for mask, _ in self._masks(label, "cam_head"):
            row, col = _centroid(mask)
            hit = view.on_plane(row, col, pos[2])
            if hit is None:
                continue
            d = float(np.linalg.norm(hit[:2] - pos[:2]))
            if d < best_d:
                best, best_d = mask, d
        return best

    def _reacquire(self, track, label):
        """Lost for a while: a confident mask anywhere that fits this instance well is this object."""
        planes = [geo.TABLE_Z] + ([float(self.tracks["box"].pos[2] + BOX_FLOOR_M)] if "box" in self.tracks and label != "box" else [])
        for mask, score in sorted(self._masks(label, "cam_head"), key=lambda x: -x[1])[:3]:
            if score < 0.2:
                continue
            for plane in planes:
                decided = self._decide(self._wide([track.item], plane, mask, yaw_step=15.0))
                if decided is not None and decided["iou"] >= 0.6 and decided["total"] >= FOUND_TOTAL:
                    self._set(label, track.item, decided["rot"], decided["pos"], decided["iou"], 1, "template", ambiguous=decided.get("ambiguous", False), in_box=self._in_box_xy(decided["pos"]))
                    return

    def _update_static(self, track, label):
        """The mat: refined while the T is off it, its pose the mean of those fits."""
        item = track.item
        t = self.tracks.get("t")
        covered = t is not None and float(np.linalg.norm(t.pos[:2] - track.pos[:2])) < 0.12
        if not covered and len(track.fits) < 20:
            picks = self._picks(label, item, track.rot, track.pos, floor_head=0.3, floor_wrist=0.9)
            if picks:
                rot, pos, iou = self._refine(item, track.rot, track.pos, picks, plane=geo.TABLE_Z)
                if iou >= 0.75 and float(np.linalg.norm(pos[:2] - track.fits[0][0][:2])) < 0.01:
                    track.fits.append((pos, rot))
        positions = np.array([p for p, _ in track.fits])
        yaws = [geo.heading(r @ np.array([1.0, 0.0, 0.0])) for _, r in track.fits]
        mean_yaw = yaws[0] + float(np.mean([geo.wrap(y - yaws[0]) for y in yaws]))
        attitude = next(iter(item.places.values()))
        track.rot = geo.rz(mean_yaw - geo.heading(attitude @ np.array([1.0, 0.0, 0.0]))) @ attitude
        track.pos = positions.mean(axis=0)
        track.source, track.seen_at = "static", self.t
        track.confidence = 1.0 if len(track.fits) >= 3 else 0.7


# ---------------------------------------------------------------------------------------------- judgements

RULE_AXIS_SIGN = {"car": -1.0, "electric_toothbrush": -1.0, "hammer": -1.0, "shoe": 1.0}  # world_facing's axis in the rule's frame
BOX_ALIGN_DEG, WORLD_FACING_DEG, BOX_UP_DEG, BOX_WORLD_DEG = 45.0, 60.0, 15.0, 40.0


def rule_frame(rot, item):
    """The rotation whose x axis the pack rules read: the checkpoint frame where the asset has one, else the root."""
    return rot @ item.checkpoint if item.checkpoint is not None else rot


def rule_heading(rot, item, label) -> float:
    """The world_facing axis's heading in the xy plane, degrees."""
    return geo.heading(rule_frame(rot, item) @ np.array([RULE_AXIS_SIGN[label], 0.0, 0.0]))


def _angle_xy(a, b) -> float:
    a2, b2 = np.asarray(a[:2], dtype=float), np.asarray(b[:2], dtype=float)
    na, nb = np.linalg.norm(a2), np.linalg.norm(b2)
    if na < 1e-8 or nb < 1e-8:
        return 180.0
    return math.degrees(math.acos(float(np.clip(a2 @ b2 / (na * nb), -1.0, 1.0))))


def in_polygon(point, corners) -> bool:
    """Four unordered corners, sorted by polar angle around their centroid as the task's rule does."""
    xy = np.asarray(corners, dtype=float)[:, :2]
    centre = xy.mean(axis=0)
    xy = xy[np.argsort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))]
    x, y = float(point[0]), float(point[1])
    inside = False
    for i in range(len(xy)):
        (x0, y0), (x1, y1) = xy[i], xy[(i + 1) % len(xy)]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def pack_rules(label, pos, rot, item, box_pos, box_rot, box_item) -> dict:
    """One object's four rules from poses; the keys are the probe's check names."""
    corners = box_pos + box_item.box_bottom @ box_rot.T
    frame = rule_frame(rot, item)
    front = frame @ np.array([1.0, 0.0, 0.0])
    box_y = box_rot @ np.array([0.0, 1.0, 0.0])
    world = _angle_xy(frame @ np.array([RULE_AXIS_SIGN[label], 0.0, 0.0]), (1.0, 0.0))
    box_rel = min(_angle_xy(box_y, front), _angle_xy(-box_y, front))
    up = math.degrees(math.acos(float(np.clip((box_rot @ np.array([0.0, 0.0, 1.0]))[2], -1.0, 1.0))))
    return {"in_box": in_polygon(pos, corners), "box_rel": box_rel < BOX_ALIGN_DEG, "world_facing": world < WORLD_FACING_DEG, "box_up": up < BOX_UP_DEG,
            "world_deg": world, "box_rel_deg": box_rel, "box_up_deg": up}


def judge_pack(tracks, arms) -> dict:
    box = tracks["box"]
    groups = {}
    count = 0
    for label in ("car", "electric_toothbrush", "hammer", "shoe"):
        track = tracks.get(label)
        if track is None:
            groups[label] = {"qualifies": False, "checks": {}}
            continue
        rules = pack_rules(label, track.pos, track.rot, track.item, box.pos, box.rot, box.item)
        checks = {k: rules[k] for k in ("in_box", "box_rel", "world_facing", "box_up")}
        groups[label] = {"qualifies": all(checks.values()), "checks": checks, "angles": {k: round(rules[k], 2) for k in ("world_deg", "box_rel_deg", "box_up_deg")}}
        count += groups[label]["qualifies"]
    box_y = box.rot @ np.array([0.0, 1.0, 0.0])
    aligned = min(_angle_xy(box_y, (1, 0)), _angle_xy(-box_y, (1, 0))) < BOX_WORLD_DEG
    open_hands = all(arm["opening"] > 0.8 for arm in arms.values())
    stages = [open_hands and aligned and count >= n for n in (1, 2, 3, 4)]
    return {"groups": groups, "stages": stages, "success_checks": []}


def push_t_errors(t_pos, t_rot, m_pos, m_rot) -> dict:
    relative = t_rot.T @ m_rot
    angle = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))
    return {"xy_m": float(np.linalg.norm(np.asarray(t_pos[:2]) - np.asarray(m_pos[:2]))), "angle_deg": angle}


def back_to_origin(arms, origin) -> bool:
    """all_robot_back_to_origin: each arm within 0.15 m per axis and 20 degrees of its first pose."""
    for arm, pose in arms.items():
        first = origin[arm]
        if (np.abs(np.asarray(pose["pos"]) - first[:3]) > 0.15).any():
            return False
        relative = geo.quat_matrix(first[3:7]).T @ geo.quat_matrix(pose["quat"])
        if math.degrees(math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))) > 20.0:
            return False
    return True


def judge_push_t(tracks, arms, origin) -> list:
    t, mat = tracks["t"], tracks["target_t"]
    errors = push_t_errors(t.pos, t.rot, mat.pos, mat.rot)
    return [errors["angle_deg"] < 7.0, errors["xy_m"] < 0.007, back_to_origin(arms, origin)]
