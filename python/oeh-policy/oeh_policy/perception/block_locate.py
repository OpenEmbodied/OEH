"""stack_blocks' block locate (experiments/review-ladder/L3N/round7-fold-hem.md, stack S1): the task's blocks as the head camera sees them,
from the observation only. SAM3 boxes for "block" (masks rebuilt from the boxes by the service) -> an opening and the largest piece -> pixels
back-projected onto the table (pose_geometry.head_view, the public camera) -> per box, its width across the camera ray and its centre. A box
is a task block when that width is a block's (ACROSS_M): the public block assets are 3.0 and 3.5 cm cubes; the clutter on random tables (an
8 cm patterned cube, glasses, bottles) reads 6 cm or more.

Why across the ray: the head camera looks down at about 60 deg, so a cube's side faces, back-projected onto the top plane, stretch the blob
toward the camera; across the ray nothing stretches. The centre is the mean of the pixels back-projected at the cube's mid height, where the
near (side) and far (top) faces' offsets cancel.

The reading's ``blocks``: a list of {xy, across_m, px, score}, highest score first, one per place (boxes within SAME_M are one block), and
``other_boxes`` (boxes of another width), ``arm_boxes`` (boxes where an arm's light part is: see below). Ported unchanged from the scripted skill's reader (stack-s1/blocks.py; offline on the step-0 head
frames of random g0-g2 and standard g0: 12 of 12 blocks found, every clutter box rejected, centre error 0.1-0.4 cm, one block 1.2 cm; S1 v1-v5
trials 2026-11-03). No truth, no task check.

Round 8 (2026-11-03, ladder-L3N5S-r8b standard g0 and g2): the left gripper's light grey part read as a block (score 0.20-0.70, 3-5 cm
across) in 10 reads of the round-8 frames, with that arm lowered or turned, and the program took it for one of the three. Its place on the
arm is fixed: fitted from those 10 reads (each read's pixel ray against the commanded wrist pose), it sits at CAP_EE in the wrist frame, and
the fitted point projects within 14 px of every one of them; no block box of the 26 round-8 frames lies within 40 px of it. A box centred
within CAP_PX of an arm's projected part is that arm's, not a block. The right arm's long white housing reads 7.5-9 cm across, outside
ACROSS_M.

Round 8 validation (standard g0 step 170, tree-s8f): with the right arm raised on its way home (wrist at 1.06 m), the right gripper's own
light cap read as a block 4.6 cm across at (0.253, 0.088), where no block was, and the program built on it. The two grippers are the same
part mirrored, so the right cap sits at CAP_EE['left'] with its wrist-frame y negated: that point projects 21 px from the read (a free fit
moves it 0.5-0.6 cm and leaves 14 px). A block right under the raised right hand in the same trial (step 310) projects 84 px from it.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import pose_geometry as geo

PROMPTS = {"blocks": ["block"]}  # offline, "cube" and "small block" returned the same boxes
LABELS = ("blocks",)
Z_TOP, Z_MID = 0.795, 0.780  # a 3 cm cube's top and middle on the 0.765 table (3.5 cm cubes: 2-5 mm higher, inside the error)
ACROSS_M = (0.020, 0.050)
SAME_M = 0.02                # boxes whose centres are this close are one block
OPEN_PX = 7                  # opening kernel of _clean (as the garment locate)
CAM_XY = np.array([0.0, -0.41])  # the public head camera's floor position (pose_geometry.head_view)
CAP_EE = {"left": np.array([0.0925, -0.0268, 0.0622]), "right": np.array([0.0925, 0.0268, 0.0622])}  # each gripper's light cap in its wrist frame ({arm}_ee_pose), see the module's text
CAP_PX = 24


def _clean(mask):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if count < 2:
        return mask
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


class BlockLocator:
    def __init__(self, labels=LABELS):
        self.labels = tuple(labels)
        self.detail: dict | None = None
        self.source, self.t = None, None
        self.view = geo.head_view()

    def observe(self, t, state, source, box_near=None):
        self.t, self.source, self.state = t, source, state or {}

    def _caps(self):
        """Where each arm's light part shows in the head image: {arm: (row, col)}."""
        out = {}
        for arm, offset in CAP_EE.items():
            pose = self.state.get(f"{arm}_ee_pose")
            if pose is None or len(pose) < 7:
                continue
            pose = np.asarray(pose, dtype=float)
            row, col, depth = self.view.project(pose[:3] + geo.quat_matrix(pose[3:7]) @ offset)
            if depth > 0:
                out[arm] = (float(row), float(col))
        return out

    def _measure(self, mask):
        rows, cols = np.nonzero(mask)
        top = np.array([self.view.on_plane(r, c, Z_TOP)[:2] for r, c in zip(rows, cols)])
        mid = np.array([self.view.on_plane(r, c, Z_MID)[:2] for r, c in zip(rows, cols)])
        u = top.mean(0) - CAM_XY
        u /= np.linalg.norm(u)
        lo, hi = np.percentile(top @ np.array([-u[1], u[0]]), [2, 98])
        return {"xy": [round(float(v), 4) for v in mid.mean(0)], "across_m": round(float(hi - lo), 4), "px": int(mask.sum()),
                "rc": [round(float(rows.mean()), 1), round(float(cols.mean()), 1)]}

    def locate(self, label, cameras=None, near=None, crops=False) -> dict | None:
        self.detail = None
        if label != "blocks":
            self.detail = {"note": f"this locate reads only {list(self.labels)}"}
            return None
        masks = self.source.masks("blocks", "cam_head") if hasattr(self.source, "masks") else []
        found, others, arm_boxes = [], 0, []
        caps = self._caps()
        for mask, score in sorted(masks, key=lambda ms: -ms[1]):
            mask = np.asarray(mask, bool)
            if not mask.any():
                continue
            b = self._measure(_clean(mask))
            b["score"] = round(float(score), 3)
            if not ACROSS_M[0] <= b["across_m"] <= ACROSS_M[1]:
                others += 1
                continue
            arm = next((a for a, rc in caps.items() if np.hypot(b["rc"][0] - rc[0], b["rc"][1] - rc[1]) < CAP_PX), None)
            if arm is not None:
                arm_boxes.append({"arm": arm, "xy": b["xy"], "score": b["score"]})
                continue
            if all(np.hypot(b["xy"][0] - k["xy"][0], b["xy"][1] - k["xy"][1]) > SAME_M for k in found):
                found.append(b)
        self.detail = {"camera": "cam_head", "boxes": len(masks), "blocks": len(found), "other_boxes": others, "arm_boxes": len(arm_boxes)}
        if not found:
            return None
        mid = np.mean([b["xy"] for b in found], 0)
        return {"pos": [round(float(mid[0]), 4), round(float(mid[1]), 4), Z_MID], "confidence": max(b["score"] for b in found),
                "views": ["cam_head"], "note": f"{len(found)} blocks", "blocks": found, "other_boxes": others, "arm_boxes": arm_boxes}
