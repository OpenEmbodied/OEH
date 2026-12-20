"""XPolicyLab's official OpenWAM adapter (fixtures/xpolicylab_openwam_model.py, fa431ec, unmodified) over stubs.

`build(root)` writes an importable tree under `root`:

    XPolicyLab/                      model_template, utils.checkpoint_resolver, utils.process_data (stubs)
    XPolicyLab/policy/OpenWAM/       model.py (the official adapter), deploy.yml, OpenWAM/ (the source root):
        OpenWAM/openwam/             dataloader.robodojo_contract / transforms.multiview / utils.poses and
                                     deploy.server (stubs; the engine is FakeEngine below)
        OpenWAM/configs/deploy.yaml
    stubs/omegaconf                  only when omegaconf is not installed: update/select/create on plain dicts
    checkpoint/config.yaml

The fake engine's actions depend on every pixel, the prompt, the state and the seed (a hash seeds the numbers), so a
transport that changed any of them would change the actions. Its `generate_batch` records the thread it ran on.
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import shutil
import sys
import textwrap

FIXTURE = Path(__file__).resolve().parent / "fixtures/xpolicylab_openwam_model.py"
MODEL_MODULE = "XPolicyLab.policy.OpenWAM.model"

OMEGACONF = '''
class OmegaConf:
    """The three calls the official adapter and the fake server make, on nested dicts."""

    @staticmethod
    def create(value):
        return value

    @staticmethod
    def update(cfg, key, value, merge=False):
        *parents, last = key.split(".")
        for part in parents:
            cfg = cfg.setdefault(part, {})
        cfg[last] = value

    @staticmethod
    def select(cfg, key, default=None):
        for part in key.split("."):
            if not isinstance(cfg, dict) or part not in cfg:
                return default
            cfg = cfg[part]
        return cfg
'''

POSES = '''
import numpy as np


def env_relative_world_to_robot_base(pose, base_pos, base_quat_wxyz):
    out = np.asarray(pose, dtype=np.float64).copy()
    out[..., :3] -= np.asarray(base_pos, dtype=np.float64)
    return out


def robot_base_to_env_relative_world(pose, base_pos, base_quat_wxyz):
    out = np.asarray(pose, dtype=np.float64).copy()
    out[..., :3] += np.asarray(base_pos, dtype=np.float64)
    return out


def arms_to_eef20(left_pose, left_grip, right_pose, right_grip):
    pad = np.zeros(2)
    return np.concatenate([left_pose, pad, left_grip, right_pose, pad, right_grip])


def eef20_to_arms(chunk):
    chunk = np.asarray(chunk, dtype=np.float64)
    return chunk[:, 0:7], chunk[:, 9:10], chunk[:, 10:17], chunk[:, 19:20]
'''

SERVER = '''
import hashlib
import json
import threading
import time

import numpy as np
from omegaconf import OmegaConf


def _load_deploy_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return OmegaConf.create(json.load(handle))


class FakeEngine:
    """generate_batch -> {"actions": (B, T, 20) float32}, a pure function of each sample's conditions."""

    threads = []  # the thread of every generate_batch, across engines

    def __init__(self, cfg):
        self.cfg = cfg
        self.delay = float(OmegaConf.select(cfg, "fake.delay", default=0.0) or 0.0)
        self.horizon = int(OmegaConf.select(cfg, "fake.chunk", default=6))

    def generate_batch(self, conditions_list):
        if OmegaConf.select(self.cfg, "optimization.dit_cache.enabled"):
            raise RuntimeError("Batch inference requires optimization.dit_cache.enabled=false")
        FakeEngine.threads.append(threading.current_thread().name)
        if self.delay:
            time.sleep(self.delay)
        out = []
        for cond in conditions_list:
            image = np.ascontiguousarray(cond["first_frame_image"][0])
            state = np.asarray(cond["proprio"], dtype=np.float32)
            digest = hashlib.sha256(image.tobytes() + cond["prompt"].encode() + state.tobytes()
                                    + str(cond.get("seed", 42)).encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            chunk = np.tile(state, (self.horizon, 1)) + rng.normal(0, 0.01, (self.horizon, 20)).astype(np.float32)
            out.append(chunk.astype(np.float32))
        return {"actions": np.stack(out), "video": None}


class FakePolicy:
    @staticmethod
    def _project_binary_dims(actions):
        actions = np.asarray(actions).copy()
        actions[..., 9] = (actions[..., 9] > 0.5).astype(actions.dtype)
        actions[..., 19] = (actions[..., 19] > 0.5).astype(actions.dtype)
        return actions


class FakePreprocessor:
    """Composes the three cameras side by side, as the official multiview preprocessor composes them."""

    def preprocess(self, obs):
        images = [np.asarray(obs["images"][name]) for name in sorted(obs["images"])]
        return {"image": np.concatenate(images, axis=1), "prompt": obs["prompt"], "state": obs["state"]}


class FakeServer:
    def __init__(self, cfg, ckpt_dir, device):
        self.cfg, self.ckpt_dir, self.device = cfg, ckpt_dir, device
        self.engine = FakeEngine(cfg)
        self._policy = None
        self._obs_preprocessor = FakePreprocessor()

    def _init_policy(self):
        self._policy = FakePolicy()


def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
    return FakeServer(cfg, ckpt_dir, device)
'''


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


def build(root: Path, *, delay: float = 0.0, chunk: int = 6, horizon: int | None = 4) -> dict:
    """Write the tree; returns the paths and the model_cfg an exclusive launcher would hand the Model."""
    xpl = root / "XPolicyLab"
    official = xpl / "policy/OpenWAM"
    source = official / "OpenWAM"
    for package in (xpl, xpl / "policy", official, xpl / "utils"):
        _write(package / "__init__.py", "")
    _write(xpl / "model_template.py", "class ModelTemplate:\n    pass\n")
    _write(xpl / "utils/checkpoint_resolver.py", '''
        from pathlib import Path


        def resolve_checkpoint_root(model_cfg, checkpoints_dir, policy_dir=None, explicit_keys=(), must_exist=True):
            return Path(model_cfg["ckpt_dir"])
        ''')
    _write(xpl / "utils/process_data.py", '''
        def get_robot_action_dim_info(env_cfg_type):
            return {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        ''')
    shutil.copy2(FIXTURE, official / "model.py")
    _write(official / "deploy.yml", "policy_name: OpenWAM\neval_batch: true\ndevice: cuda\nreplan_steps: null\n")
    for package in ("openwam", "openwam/dataloader", "openwam/dataloader/transforms", "openwam/dataloader/utils",
                    "openwam/deploy"):
        _write(source / package / "__init__.py", "")
    _write(source / "openwam/dataloader/robodojo_contract.py", '''
        def arx_x5_calibration():
            return {"arms": {"left": {"base_pos_relative_to_env_origin": [0.0, 0.3, 0.1], "base_quat_wxyz": [1, 0, 0, 0]},
                             "right": {"base_pos_relative_to_env_origin": [0.0, -0.3, 0.1], "base_quat_wxyz": [1, 0, 0, 0]}}}
        ''')
    _write(source / "openwam/dataloader/transforms/multiview.py", '''
        def format_prompt_for_inference(instruction):
            return f"Instruction: {instruction}"
        ''')
    _write(source / "openwam/dataloader/utils/poses.py", POSES)
    _write(source / "openwam/deploy/server.py", SERVER)
    deploy = source / "configs/deploy.yaml"
    inference = {"denoise_steps": 10, "inference_horizon": horizon}
    _write(deploy, __import__("json").dumps({"inference": inference, "optimization": {"dit_cache": {"enabled": True}},
                                             "fake": {"delay": delay, "chunk": chunk}}))
    checkpoint = root / "checkpoint"
    _write(checkpoint / "config.yaml", "model: fixture\n")
    paths = [str(root), str(source)]
    if importlib.util.find_spec("omegaconf") is None:
        _write(root / "stubs/omegaconf/__init__.py", OMEGACONF)
        paths.append(str(root / "stubs"))
    model_cfg = {"action_type": "ee", "env_cfg_type": "arx_x5", "ckpt_dir": str(checkpoint),
                 "openwam_root": str(source), "openwam_deploy_config": str(deploy), "device": "cuda",
                 "replan_steps": None, "default_instruction": "follow the instruction", "allow_dummy_policy": False,
                 "task_name": "stack_bowls", "seed": 0}
    return {"root": root, "xpolicylab": xpl, "source": source, "deploy_config": deploy, "checkpoint": checkpoint,
            "paths": paths, "model_cfg": model_cfg}


def activate(world: dict, monkeypatch) -> object:
    """Put the tree on sys.path (fresh imports) and return the official adapter module."""
    forget()
    for path in reversed(world["paths"]):
        monkeypatch.syspath_prepend(path)
    importlib.invalidate_caches()
    return importlib.import_module(MODEL_MODULE)


def forget() -> None:
    for name in [n for n in sys.modules if n.split(".")[0] in ("XPolicyLab", "openwam", "omegaconf")]:
        del sys.modules[name]


def observation(step: int = 0) -> dict:
    """What RoboDojo's task env hands the adapter: float32 poses, one-element gripper lists, uint8 frames."""
    import numpy as np

    rng = np.random.default_rng(step)
    state = {"left_ee_pose": np.array([.21, .11 + .01 * step, .52, 1, 0, 0, 0], np.float32),
             "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32),
             "left_ee_joint_state": [0.25], "right_ee_joint_state": [0.9]}
    return {"vision": {camera: {"color": rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)}
                       for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            "state": state, "instruction": "Stack the bowls."}
