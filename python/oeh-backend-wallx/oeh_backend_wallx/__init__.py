"""WALL-OSS-1.0-lite behind oeh_policy's backend seam (cfg["backend"] = {"plugin": "wallx", ...}).

The model runs in XPolicyLab's WallX policy server (policy/WallX at the pinned XPolicyLab, wall-x
starrick/robodojo-serving 39fa65b). That server is stateless: the keyframe memory is held here, client side, as
XPolicyLab's memory_client.KFMemClientState, fed with every native step's head frame (OEH_ACK_HEAD_FRAME=1 makes the
gateway forward it through after_action) and sent with each request. Same Model surface the runtime uses for
OpenWAM: reset, update_obs, get_action, recover_session.
"""
from __future__ import annotations

import uuid

import numpy as np

from .lossless import Encoder, call as lossless_call
from oeh_policy.contracts import backend_checkpoint_identity

ACTION_KEYS = {"left_ee_pose": 7, "right_ee_pose": 7, "left_ee_joint_state": 1, "right_ee_joint_state": 1}
DEFAULTS = {"chunk": 32, "replan": 16, "capacity": 22, "protocol": "ws", "timeout_s": 60}


def _client(url, attempt):
    from XPolicyLab.client_server.ws.model_client import WsModelClient
    return WsModelClient(url=url, evaluation_id=attempt, trial_id=attempt)


def _memory(capacity, context_key):
    from .memory_client import KFMemClientState
    return KFMemClientState(context_key, capacity=capacity)


def _image(color):
    """The ring travels inside kfmem_client_state_v1, which the server never decodes: decode here (reference deploy.py)."""
    if isinstance(color, np.ndarray) and color.dtype == np.uint8 and color.ndim == 3:
        return color
    from XPolicyLab.utils.process_data import decode_image_bit
    return decode_image_bit(color)


class WallXBackend:
    """cfg["backend"]: plugin, url (ws://host:port of the WallX server), ckpt_dir, optional replan/capacity.

    The frozen checkpoint_sha256 and normalization_sha256 follow oeh_policy.contracts.backend_checkpoint_identity."""

    def __init__(self, cfg, model_cfg, *, client_factory=None, memory_factory=None):
        self.spec = {**DEFAULTS, **cfg["backend"]}
        if not self.spec.get("url"):
            raise ValueError("backend.url must name the WallX policy server")
        checkpoint_sha256, normalization_sha256 = backend_checkpoint_identity(self.spec["ckpt_dir"])
        if checkpoint_sha256 != cfg["checkpoint_sha256"]:
            raise ValueError("WallX checkpoint directory identity mismatch")
        if normalization_sha256 != cfg["normalization_sha256"]:
            raise ValueError("WallX normalization identity mismatch")
        if not 1 <= int(self.spec["replan"]) <= int(self.spec["chunk"]) <= cfg["max_chunk_steps"]:
            raise ValueError("WallX replan/chunk must fit max_chunk_steps")
        self.model_cfg = dict(model_cfg)
        self.attempt = str(model_cfg.get("run_id") or uuid.uuid4().hex)
        # Reference deploy.py: task_id = obs task_id, else the environment's task name.
        self.task_id = str(model_cfg.get("task_name") or (cfg.get("review") or {}).get("task") or self.attempt)
        # backend.task_id (review.profile general and its WallX-alone baseline): one fixed string sent as task_id for
        # every task. The server keys two memory settings on the task's name (wall-x 39fa65b
        # serving/keyframe_memory/config.py: box_tasks, short_term); a fixed string selects neither, so every task takes
        # the same server path. Absent, the request is the reference's, byte for byte.
        self.fixed_task_id = self.spec.get("task_id")
        if self.fixed_task_id is not None:
            if not isinstance(self.fixed_task_id, str) or not 0 < len(self.fixed_task_id) <= 64:
                raise ValueError("backend.task_id must be a short non-empty string")
            self.task_id = self.fixed_task_id
        self.client_factory, self.memory_factory = client_factory or _client, memory_factory or _memory
        self.client = self.client_factory(self.spec["url"], self.attempt)
        # backend.lossless: memory frames as PNG + references (oeh_backend_wallx.lossless); the server must run
        # policy/WallXLossless. Absent = the upstream WallX request, byte for byte.
        self.encoder = Encoder() if self.spec.get("lossless") else None
        self.memory = None
        self.obs = None
        self.frame = 0
        self.catch_up_calls = 0  # requests made only to bring the memory up to date after non-WallX rows

    def official_arguments(self):
        return {"backend": "wallx", **{k: v for k, v in self.spec.items() if k != "plugin"}}

    def reset(self):
        state = self.client.call(func_name="reset")  # the upstream client refuses an obs payload on reset
        self.memory = self.memory_factory(int(self.spec["capacity"]), self.attempt)
        self.memory.reset(state)
        self.obs, self.frame = None, 0

    def record_frame(self, image, state=None):
        """One native step's head image (gateway after_action); the server needs every frame."""
        self.frame += 1
        if self.memory is not None:
            self.memory.record_frame(self.frame, _image(image))

    def update_obs(self, obs):
        self.obs = obs
        if self.frame == 0 and self.memory is not None:
            self.memory.record_frame(0, _image(obs["vision"]["cam_head"]["color"]))

    def get_action(self):
        if self.obs is None:
            raise RuntimeError("get_action before update_obs")
        # The server takes at most `replan` new frames a request (wall_x memory_protocol: "sim_frame must advance by the
        # executed chunk length"), full ring or sparse. When rows that did not come from WallX ran since the last call
        # (a host hold, a takeover, a fallback), catch up first: one request per `replan` frames over the frames the
        # episode really showed, actions discarded, so the keyframe memory evolves as it would have had WallX been
        # asked every `replan` steps, as in the official loop. A pure WallX episode advances exactly `replan` a call
        # and never enters the loop.
        step = int(self.spec["replan"])
        prev = self.memory.prev_sim_frame
        mark = 0 if prev is None else prev
        while self.frame - mark > step:
            mark += step
            self._infer(mark)
            self.catch_up_calls += 1
        return self._chunk(self._infer(self.frame))

    def _infer(self, frame):
        request = dict(self.obs)
        request.update({"task_id": self.fixed_task_id or request.get("task_id") or self.task_id, "sim_frame": frame,
                        "kfmem_client_state_v1": self.memory.request_state(frame),
                        "kfmem_history": self.memory.history(frame)})
        if self.encoder is not None:
            result = lossless_call(self.client, self.encoder, "infer", request)
        else:
            result = self.client.call("infer", request)
        if not isinstance(result, dict) or not isinstance(result.get("kfmem_state"), dict):
            raise ValueError("WallX infer must return the updated kfmem_state")
        actions = result.get("actions")
        if not isinstance(actions, (list, tuple)) or len(actions) != int(self.spec["chunk"]):
            raise ValueError(f"WallX infer must return the full {self.spec['chunk']}-step chunk")
        self.memory.accept_result(result["kfmem_state"])
        return actions

    def _chunk(self, actions):
        rows = []
        for row in list(actions)[: int(self.spec["replan"])]:
            out = {}
            for key, width in ACTION_KEYS.items():
                value = np.asarray(row[key], dtype=np.float64).reshape(-1)
                if value.shape != (width,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"WallX returned an invalid {key}")
                if key.endswith("_joint_state"):
                    value = np.clip(value, 0.0, 1.0)  # RoboDojo eval_env clips the opening to [0,1] itself
                elif np.linalg.norm(value[3:]) > 0:
                    value = np.concatenate([value[:3], value[3:] / np.linalg.norm(value[3:])])  # unit wxyz
                out[key] = value
            rows.append(out)
        if not rows:
            raise ValueError("WallX returned an empty chunk")
        return rows

    def recover_session(self, *_, **__):
        """Transport failure: reconnect. The memory is ours, so the episode continues."""
        self.client = self.client_factory(self.spec["url"], self.attempt)
        if self.encoder is not None:
            self.encoder.forget()  # a restarted server holds none of our frames
        return True


BACKEND = WallXBackend  # oeh_policy.model.load_backend("wallx") without an installed entry point
