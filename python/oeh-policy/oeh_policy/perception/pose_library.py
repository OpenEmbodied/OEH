"""The shape priors of the perception pose provider: every public asset of a class as a small mesh in its root frame, its resting
attitudes and the axis the task's rules read. Built once offline from RoboDojo's published Assets
(experiments/review-ladder/perception/node/build_library.py); nothing here reads the simulator or knows which instance a scene uses."""
from __future__ import annotations

from dataclasses import dataclass, field
import json

import cv2
import numpy as np

from .pose_geometry import TABLE_Z, quat_matrix

CLASS_OF = {"car": "car", "electric_toothbrush": "electric_toothbrush", "hammer": "hammer", "shoe": "shoe", "box": "box",
            "bowl0": "bowl", "bowl1": "bowl", "bowl2": "bowl", "t": "t", "target_t": "t_cushion"}


@dataclass
class Item:
    name: str
    cls: str
    vertices: np.ndarray
    faces: np.ndarray
    places: dict = field(default_factory=dict)  # resting attitudes (3x3), by the metadata's name for them
    checkpoint: np.ndarray | None = None  # the checkpoint frame's rotation in the root frame (the rules' axis)
    box_bottom: np.ndarray | None = None  # the box's four bottom corners in its root frame
    points: np.ndarray | None = None  # surface samples in the root frame ...
    colours: np.ndarray | None = None  # ... and their base colour in Lab (the published texture), None where there is none

    def rest_z(self, rot, plane=TABLE_Z) -> float:
        """The root's height when this attitude's lowest point is on the plane."""
        return float(plane - (self.vertices @ rot.T)[:, 2].min())


class Library:
    def __init__(self, path: str):
        meta = json.load(open(f"{path}/library.json"))
        arrays = np.load(f"{path}/library.npz")
        self.items, self.classes = {}, {}
        for name, entry in meta.items():
            points, colours = None, None
            if f"{name}__p" in arrays.files:
                rgb = arrays[f"{name}__c"].astype(np.float32)
                keep = np.isfinite(rgb[:, 0])
                if keep.sum() >= 100:
                    points = arrays[f"{name}__p"][keep].astype(float)
                    colours = cv2.cvtColor(rgb[keep][None].clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            item = Item(name, entry["class"], arrays[f"{name}__v"].astype(float), arrays[f"{name}__f"].astype(np.int32),
                        {k: quat_matrix(q) for k, q in entry["places"].items()},
                        quat_matrix(entry["checkpoint"][3:7]) if entry.get("checkpoint") else None,
                        np.asarray(entry["box_bottom"], dtype=float)[:, :3] if entry.get("box_bottom") else None, points, colours)
            self.items[name] = item
            self.classes.setdefault(item.cls, []).append(item)

    def of_label(self, label: str) -> list:
        return self.classes[CLASS_OF[label]]
