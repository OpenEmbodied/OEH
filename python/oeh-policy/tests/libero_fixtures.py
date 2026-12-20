"""Fixtures mirroring pinned LIBERO code paths; not LIBERO itself.

``mirror_convert`` copies OpenWAM fa431ec ``native_eef10_to_libero7d``
(benchmarks/libero/openwam2libero_interface.py over benchmarks/utils/action_conversion.py)
and is compared with the real file whenever the pinned source is available. ``Plant``
follows robosuite's OSC_POSE delta semantics (goal = achieved pose plus the scaled delta)
with a first-order tracking lag.
"""
from pathlib import Path

import numpy as np

from oeh_policy.osc_controller import OscScale, read_osc_pose
from oeh_policy.single_arm import matrix_rotvec, rotvec_matrix

FIXTURE = Path(__file__).with_name("fixtures") / "robosuite-1.4.0/controllers/config/osc_pose.json"


def _rot6d_to_quat_xyzw(r6d):
    a1, a2 = r6d[:3], r6d[3:6]
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-8)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    r = np.stack([b1, b2, np.cross(b1, b2)], axis=1)
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w, x, y, z = 0.25 / s, (r[2, 1] - r[1, 2]) * s, (r[0, 2] - r[2, 0]) * s, (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)


def _quat_xyzw_to_axis_angle(quat):
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.zeros(3, dtype=np.float32)
    q = q / n
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    vn = np.linalg.norm(v)
    if vn < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return ((v / vn) * (2.0 * np.arctan2(vn, q[3]))).astype(np.float32)


def mirror_convert(action):
    value = np.asarray(action, dtype=np.float32).reshape(-1)
    rotation = _quat_xyzw_to_axis_angle(_rot6d_to_quat_xyzw(np.asarray(value[3:9], dtype=np.float64)))
    gripper = np.array([float(np.clip(-float(value[9]), -1.0, 1.0))], dtype=np.float32)
    return np.concatenate([np.clip(value[:3], -1, 1), np.clip(rotation.astype(np.float32), -1, 1),
                           np.clip(gripper, -1, 1)]).astype(np.float32)


class Plant:
    """robosuite OSC_POSE delta semantics with a first-order lag toward each step's goal."""

    def __init__(self, position, rotation=None, lag=.5):
        self.scale = OscScale(read_osc_pose(FIXTURE))
        self.p = np.asarray(position, dtype=float)
        self.r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        self.goal_r = self.r.copy()
        self.lag = lag
        self.goals = []

    def eef10(self):
        return np.concatenate([self.p, self.r[:, 0], self.r[:, 1], [1.0]]).astype(np.float32).tolist()

    def step(self, row):
        physical = self.scale.to_physical(np.asarray(row, dtype=float)[:6])
        goal = self.p + physical[:3]
        if np.any(physical[3:] != 0):  # robosuite keeps the old orientation goal on an exact zero
            self.goal_r = rotvec_matrix(physical[3:]) @ self.r
        self.goals.append(goal)
        self.p = self.p + self.lag * (goal - self.p)
        self.r = rotvec_matrix(self.lag * matrix_rotvec(self.goal_r @ self.r.T)) @ self.r
