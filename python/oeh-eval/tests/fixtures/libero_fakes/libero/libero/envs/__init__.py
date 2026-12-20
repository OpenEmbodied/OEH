"""Test stub of `libero.libero.envs.OffScreenRenderEnv`.

Deterministic frames and proprioception derived from the seed, the selected init
state and the applied OSC7 actions; native `done` after 30 settle steps plus
`FAKE_LIBERO_SUCCESS_AFTER` (default 3) policy steps. Its observation also carries
an evaluator-only key that the official client must never send to a policy.
"""

import os
from pathlib import Path

import numpy as np

SETTLE_STEPS = 30


class OffScreenRenderEnv:
    def __init__(self, bddl_file_name, camera_heights=128, camera_widths=128, **kwargs):
        if not Path(bddl_file_name).is_file():
            raise FileNotFoundError(bddl_file_name)
        self.height, self.width = int(camera_heights), int(camera_widths)
        self.success_after = int(os.environ.get("FAKE_LIBERO_SUCCESS_AFTER", "3"))
        self.seed_value = None
        self.state = None
        self.steps = 0
        self.position = np.zeros(3)
        self.gripper = 0.02

    def seed(self, seed):
        self.seed_value = int(seed)

    def reset(self):
        self.steps = 0
        return self._obs()

    def set_init_state(self, state):
        self.state = list(state)
        self.steps = 0
        self.position = np.asarray(self.state[:3], dtype=np.float64) * 0.01
        return self._obs()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (7,) or not np.all(np.abs(action) <= 1.0):
            raise ValueError("LIBERO OSC7 action in [-1, 1] required")
        self.steps += 1
        self.position = self.position + 0.01 * action[:3]
        self.gripper = float(np.clip(self.gripper - 0.005 * action[6], 0.0, 0.04))
        done = self.steps >= SETTLE_STEPS + self.success_after
        return self._obs(), float(done), done, {"fixture": True}

    def _frame(self, offset):
        base = (np.arange(self.height * self.width * 3) % 251).reshape(self.height, self.width, 3)
        shade = (self.steps * 7 + (self.seed_value or 0) + offset + int(1000 * self.position[0])) % 256
        return ((base + shade) % 256).astype(np.uint8)

    def _obs(self):
        return {"agentview_image": self._frame(0), "robot0_eye_in_hand_image": self._frame(97),
                "robot0_eef_pos": self.position.astype(np.float64).copy(),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([self.gripper, -self.gripper]),
                "oracle_task_success": self.steps >= SETTLE_STEPS + self.success_after,
                "oracle_object_state": "EVALUATOR_ONLY object poses"}

    def close(self):
        pass
