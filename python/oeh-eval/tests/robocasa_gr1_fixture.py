"""A RoboCasa GR1 campaign host in a temporary directory: pinned sources, fakes for everything else.

The pinned `benchmarks/robocasa_gr1/` loop and released client, OpenWAM's client utilities and configs, robocasa's
README, gym wrappers, GR1 robot classes and tabletop modules, and robosuite 1.5.1's GR1 model files are the vendored
upstream copies in `fixtures/robocasa_gr1` (see its README). Faked here: `gymnasium` (make, the registry, the spaces
the loop touches), the `robocasa` package the loop imports (a GR1 tabletop env with robocasa's GR00T observation keys,
action dict, seeding and success bookkeeping, no MuJoCo), OpenWAM's `gr1_kinematics` (the same API, exact on the fake
robot), `openwam.deploy.server` (same entry points and wire protocol, the sync executor's chunking, a deterministic
stand-in for the model) and the env prefixes. Nothing here is a benchmark result.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

FIXTURES = Path(__file__).resolve().parent / "fixtures/robocasa_gr1"
REPOSITORY = Path(__file__).resolve().parents[3]
TASK = "PnPCupToDrawerClose"
ROBOT = "GR1ArmsAndWaistFourierHands"
ENV_ID = f"gr1_unified/{TASK}_{ROBOT}_Env"
SEED = 7
CASE = f"{TASK}__s{SEED}"
CHECKPOINT = "OpenWAM-Alpha-Sim-RoboCasa-GR1"
WEIGHTS = "checkpoint_step_20000.safetensors"
LANGUAGE = "pick the cup from the counter and place it in the drawer, then close the drawer"
EEF33_FIELDS = ["left_xyz", "left_rot6d", "left_hand", "right_xyz", "right_rot6d", "right_hand", "waist"]
PILOT = {"case_id": CASE, "role": "dev", "domain": TASK, "family": "articulated", "task": TASK, "env_id": ENV_ID,
         "seed": SEED, "num_episodes": 1, "native_step_limit": 720}
TEACHER = "synthetic-teacher"
# What the review teacher is shown (oeh_eval.robocasa_gr1_matrix.TEACHER_INPUTS).
TEACHER_INPUTS = ["cam_ego_view", "ee_state", "hand_closure", "waist", "episode_start_ee_state", "task_instruction",
                  "task_context", "native_step", "openwam_candidate", "previous_decision_record"]
TRACKED_DIFF = ("-c", "core.quotePath=false", "diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty",
                "--binary", "HEAD")


def fixture_panel() -> dict:
    """A frozen panel holding the one RoboCasa GR1 case, independent of the repository's panel selection."""
    return {"schema": "oeh.eval.task_panel.v1",
            "benchmarks": {"robocasa_gr1": {"status": "frozen", "cases": [dict(PILOT)]}}}


GYMNASIUM_INIT = '''"""Fake gymnasium: make, the registry and the spaces the RoboCasa GR1 loop and released client touch."""
from . import spaces  # noqa: F401
from .envs.registration import make, register, registry  # noqa: F401

__version__ = "0.0.0+fixture"
'''

GYMNASIUM_SPACES = '''import numpy as np


class Box:
    def __init__(self, low, high, shape=None, dtype=np.float32):
        self.low, self.high, self.shape, self.dtype = low, high, tuple(shape), dtype


class Dict:
    def __init__(self, spaces=None):
        self.spaces = dict(spaces or {})

    def __getitem__(self, key):
        return self.spaces[key]

    def items(self):
        return self.spaces.items()
'''

GYMNASIUM_REGISTRATION = '''import importlib

registry = {}


def register(id, entry_point, **kwargs):
    registry[id] = (entry_point, kwargs)


def make(id, **kwargs):
    """gymnasium.make: the registered entry point, constructed with the registered and the given arguments."""
    entry_point, defaults = registry[id]
    module, name = entry_point.split(":")
    return getattr(importlib.import_module(module), name)(**{**defaults, **kwargs})
'''

ROBOCASA_INIT = '''"""Fake robocasa/__init__.py: the pinned one imports every tabletop environment (robosuite, MuJoCo) and asserts
their versions; the fixture host has none of them."""
__version__ = "0.2.0"
'''

GYM_UTILS = '''"""Fake robocasa.utils.gym_utils: the gr1_unified ids registered as robocasa 4840e67's gymnasium_groot registers them,
and a GR1 tabletop env with the surface the released loop, its client and the evaluator use: robocasa's GR00T
observation keys, the action dict, the robosuite env underneath (its seeded rng, sim, robots, episode metadata and
control rate) and gymnasium_basic's reset seeding and success bookkeeping. No MuJoCo: each arm's seven "joints" are
its hand's base-frame position and rotation vector (and a spare zero), which the fake gr1_kinematics reads and solves
exactly."""
import time

import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register

ROBOT = "GR1ArmsAndWaistFourierHands"
TASKS = __TASKS__
SUCCESS_AFTER = __SUCCESS_AFTER__
STEP_SECONDS = __STEP_SECONDS__
LANGUAGE = __LANGUAGE__
# The fake simulation's qpos: the 29 active joints (as GR00T's state orders them), then the scene's objects.
PARTS = {"action.left_arm": slice(0, 7), "action.left_hand": slice(7, 13), "action.right_arm": slice(13, 20),
         "action.right_hand": slice(20, 26), "action.waist": slice(26, 29)}
START = {"left": [0.30, 0.18, 0.10], "right": [0.30, -0.18, 0.10]}


class GR1ArmsAndWaistFourierHands:
    naming_prefix = "robot0_"


class _Robot:
    def __init__(self):
        self.robot_model = GR1ArmsAndWaistFourierHands()


class _Data:
    def __init__(self, qpos):
        self.qpos = qpos


class _Sim:
    def __init__(self, qpos):
        self.data = _Data(qpos)


class TabletopEnv:
    """The robosuite env (``env.unwrapped.env``). Its ``rng``, made from the seed it was constructed with, draws every
    scene (robosuite 1.5.1 environments/base.py); robocasa seeds a generated task's distractors from
    ``hash(class name)`` (tabletop_24dc.py), the same in every process only with hash randomization off."""

    control_freq = 20
    ignore_done = True

    def __init__(self, task, seed):
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.robots = [_Robot()]
        self.sim = self.meta = None
        self.reset()

    def reset(self):
        """A new simulation (robocasa rebuilds it on reset) holding the scene the rng draws."""
        layout, style = int(self.rng.integers(0, 10)), int(self.rng.integers(0, 12))
        objects = np.round(self.rng.uniform(-0.2, 0.2, size=(3, 3)), 6)
        self.meta = {"layout_id": layout, "style_id": style, "lang": LANGUAGE, "objects": objects.tolist(),
                     "distractor_seed": hash(self.task + "_distractors") & (2 ** 32 - 1)}
        qpos = np.zeros(29 + objects.size)
        qpos[0:3] = np.asarray(START["left"]) + objects[0] / 10
        qpos[13:16] = np.asarray(START["right"]) + objects[1] / 10
        qpos[29:] = objects.reshape(-1)
        self.sim = _Sim(qpos)

    def get_ep_meta(self):
        return dict(self.meta)


class GrootRoboCasaEnv:
    def __init__(self, env_name=None, robots_name=None, enable_render=True, seed=None):
        if robots_name != ROBOT:
            raise ValueError(f"the fixture builds {ROBOT} envs only, not {robots_name!r}")
        self.env = TabletopEnv(env_name, seed)
        self.enable_render = enable_render
        self.camera_names, self.camera_widths, self.camera_heights = ["egoview"], 1280, 800
        self.action_space = spaces.Dict({key: spaces.Box(-1, 1, shape=(part.stop - part.start,))
                                         for key, part in PARTS.items()})
        self.steps = 0

    @property
    def unwrapped(self):
        return self

    def reset(self, seed=None, options=None):
        np.random.seed(seed)  # gymnasium_basic.py: the reset seed seeds numpy's global RNG only
        self.env.reset()
        self.steps = 0
        return self._observation(), {"success": False, "grasp_distractor_obj": False}

    def step(self, action):
        if set(action) != set(PARTS):
            raise AssertionError(f"Unprocessed actions: {sorted(set(action) ^ set(PARTS))}")
        qpos = self.env.sim.data.qpos
        for key, part in PARTS.items():
            value = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if value.shape != (part.stop - part.start,) or not np.isfinite(value).all():
                raise ValueError(f"{key} must hold {part.stop - part.start} finite values")
            qpos[part] = value
        self.steps += 1
        if STEP_SECONDS:
            time.sleep(STEP_SECONDS)
        reward = 1.0 if SUCCESS_AFTER is not None and self.steps >= SUCCESS_AFTER else 0.0
        # gymnasium_basic.py: success is reward > 0, an env made with ignore_done is never done, never truncated.
        return self._observation(), reward, False, False, {"success": reward > 0, "grasp_distractor_obj": False}

    def _observation(self):
        qpos = self.env.sim.data.qpos
        shade = int(np.abs(qpos[:29]).sum() * 1000) % 200 + self.env.meta["layout_id"]
        image = ((np.arange(16 * 16 * 3).reshape(16, 16, 3) + shade) % 256).astype(np.uint8)
        observation = {"video.ego_view_pad_res256_freq20": image,
                       "video.ego_view_bg_crop_pad_res256_freq20": image[::-1].copy()}
        for name, part in PARTS.items():
            observation["state." + name.split(".", 1)[1]] = qpos[part].astype(np.float32)
        observation["annotation.human.coarse_action"] = f"unlocked_waist: {LANGUAGE}"
        # A canary: the released client reads the ego view, its FK of the live simulation and the prompt; nothing
        # else of an observation may reach a policy, its record or a teacher.
        observation["evaluator_only.scene"] = f"EVALUATOR_ONLY layout {self.env.meta['layout_id']}"
        return observation

    def close(self):
        pass


def _task_class(task):
    def __init__(self, **kwargs):
        GrootRoboCasaEnv.__init__(self, env_name=task, robots_name=ROBOT, **kwargs)

    return type(f"{task}_{ROBOT}_Env", (GrootRoboCasaEnv,), {"__init__": __init__})


for _task in TASKS:
    globals()[f"{_task}_{ROBOT}_Env"] = _task_class(_task)
    register(id=f"gr1_unified/{_task}_{ROBOT}_Env", entry_point=f"robocasa.utils.gym_utils:{_task}_{ROBOT}_Env")
'''

KINEMATICS = '''"""Fake openwam.dataloader.utils.gr1_kinematics: the released module's API (the EEF33 layout, GR1Kinematics.from_env,
observation_to_eef33, eef33_to_action_dict and its IKSolution) on the fixture's fake GR1, whose arm "joints" are each
hand's base-frame position and rotation vector: FK and IK are exact conversions. A target farther than REACH from the
base is not solved, and the arm holds its current joints, as the released solver's hold_on_failure does."""
from dataclasses import dataclass

import numpy as np

EEF33_DIM = 33
EEF33_SLICES = {"left_pose": slice(0, 9), "left_hand": slice(9, 15), "right_pose": slice(15, 24),
                "right_hand": slice(24, 30), "waist": slice(30, 33)}
STATE_KEYS = ("state.left_arm", "state.left_hand", "state.right_arm", "state.right_hand", "state.waist")
ARMS = {"left": slice(0, 7), "right": slice(13, 20)}
REACH = 1.0


def matrix_to_rot6d(matrix):
    mat = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    return np.concatenate([mat[:, 0], mat[:, 1]]).astype(np.float32)


def rot6d_to_matrix(rot6d):
    vec = np.asarray(rot6d, dtype=np.float64).reshape(6)
    first = vec[:3] / np.linalg.norm(vec[:3])
    second = vec[3:] - np.dot(first, vec[3:]) * first
    second /= np.linalg.norm(second)
    return np.stack([first, second, np.cross(first, second)], axis=1)


def _rotvec_to_matrix(vector):
    vector = np.asarray(vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _matrix_to_rotvec(matrix):
    angle = float(np.arccos(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        values, vectors = np.linalg.eigh((matrix + np.eye(3)) * 0.5)
        return vectors[:, int(np.argmax(values))] * angle
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    return axis / (2.0 * np.sin(angle)) * angle


@dataclass
class IKSolution:
    left_arm: np.ndarray
    right_arm: np.ndarray
    position_error: float
    rotation_error: float
    converged: bool


class GR1Kinematics:
    def __init__(self, sim_env):
        self.env, self.sim = sim_env, sim_env.sim

    @classmethod
    def from_env(cls, env):
        wrapper = getattr(env, "unwrapped", env)
        sim_env = getattr(wrapper, "env", wrapper)
        if not hasattr(sim_env, "sim") or not getattr(sim_env, "robots", None):
            raise TypeError("GR1Kinematics requires a live RoboCasa/robosuite environment")
        return cls(sim_env)

    def _pose(self, arm):
        joints = np.asarray(self.sim.data.qpos[ARMS[arm]], dtype=np.float64)
        return [joints[:3].astype(np.float32), matrix_to_rot6d(_rotvec_to_matrix(joints[3:6]))]

    def observation_to_eef33(self, obs):
        """The hands' poses from the live simulation, the hands and the waist from the observation."""
        missing = [key for key in STATE_KEYS if key not in obs]
        if missing:
            raise KeyError(f"GR1 observation missing state keys: {missing}")
        parts = [*self._pose("left"), np.asarray(obs["state.left_hand"], dtype=np.float32).reshape(6),
                 *self._pose("right"), np.asarray(obs["state.right_hand"], dtype=np.float32).reshape(6),
                 np.asarray(obs["state.waist"], dtype=np.float32).reshape(3)]
        return np.concatenate(parts).astype(np.float32)

    def eef33_to_action_dict(self, target, *, hold_on_failure=True, **ik_kwargs):
        tgt = np.asarray(target, dtype=np.float32).reshape(EEF33_DIM)
        joints, converged = {}, True
        for arm, pose in (("left", tgt[0:9]), ("right", tgt[15:24])):
            position = pose[:3].astype(np.float64)
            converged = converged and float(np.linalg.norm(position)) <= REACH
            rotation = _matrix_to_rotvec(rot6d_to_matrix(pose[3:9]))
            joints[arm] = np.concatenate([position, rotation, [0.0]]).astype(np.float32)
        if not converged:
            if not hold_on_failure:
                raise RuntimeError("GR1 IK failed")
            joints = {arm: np.asarray(self.sim.data.qpos[part], dtype=np.float32).copy() for arm, part in ARMS.items()}
        action = {"action.left_arm": joints["left"], "action.left_hand": tgt[9:15].copy(),
                  "action.right_arm": joints["right"], "action.right_hand": tgt[24:30].copy(),
                  "action.waist": tgt[30:33].copy()}
        return action, IKSolution(joints["left"], joints["right"], 0.0 if converged else 1.0, 0.0, converged)
'''

DATALOADER_INIT = '''raise ImportError("fixture: openwam/dataloader/__init__.py imports OpenWAM's training datasets (torch); the GR1 "
                  "client never runs it")
'''

FAKE_SERVER = '''"""Fake openwam.deploy.server: the real module's main / build_server_from_config / PolicyServer.run and WebSocket
protocol with the sync executor's chunking (a chunk of num_frames - 1 rows is generated when the buffer is empty, one
row is popped per request, RESET empties the buffer) and a deterministic stand-in for the model. It loads no weights.
As in the real module, the engine is built once and each PolicyServer(engine, cfg) keeps its own buffer, so the
shared service (oeh_eval.shared_openwam) can serve several sessions over one engine."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import yaml

OBS, RESET, PING = "obs", "reset", "ping"
ACTION, RESET_ACK, PONG, ERROR = "action", "reset_ack", "pong", "error"
ERR_UNKNOWN_TYPE, ERR_OBS_VALIDATION, ERR_INTERNAL = "unknown_message_type", "obs_validation_error", "internal_error"
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class ObsValidationError(ValueError):
    pass


def _load_deploy_yaml(config_path=None):
    project_root = Path(__file__).resolve().parent.parent.parent
    path = Path(config_path) if config_path else project_root / "configs" / "deploy.yaml"
    return yaml.safe_load(path.read_text())


class Engine:
    """The stand-in model: a chunk of `rows` rows from one observation."""

    def __init__(self, rows):
        self.rows = rows

    def generate(self, obs):
        # EEF33 [l_xyz, l_rot6d, l_hand6, r_xyz, r_rot6d, r_hand6, waist3]: row k (from 1) moves the left hand k * 2 mm
        # in x (and a little more with the image), closes both hands by k * 0.02 rad per joint and turns the waist
        # k mrad in yaw, all from the observed state.
        state = [float(value) for value in obs["state"]]
        image = hashlib.sha256(json.dumps(obs["images"], sort_keys=True).encode()).digest()[0] / 255.0
        chunk = []
        for k in range(1, self.rows + 1):
            row = list(state)
            row[0] += 0.002 * k + image * 1e-4
            for index in (*range(9, 15), *range(24, 30)):
                row[index] += 0.02 * k
            row[30] += 0.001 * k
            chunk.append(row)
        return chunk


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg, self.buffer, self.count = engine, cfg, [], 0
        events = os.environ.get("OEH_EVAL_EVENTS")
        self.wire = Path(events).parent / "fake-server-wire.jsonl" if events else None
        if events:  # what of the campaign's environment reached the server process
            (Path(events).parent / "fake-server-env.json").write_text(
                json.dumps({"OEH_CODEX_HOME": os.environ.get("OEH_CODEX_HOME"),
                            "OEH_POLICY_CONFIG": os.environ.get("OEH_POLICY_CONFIG")}))

    def _log(self, message):
        if self.wire is not None:
            body = json.dumps(message, sort_keys=True).encode()
            with self.wire.open("a") as stream:
                stream.write(json.dumps({"type": message.get("type"), "sha256": hashlib.sha256(body).hexdigest()})
                             + "\\n")

    def predict(self, obs):
        if not self.buffer:
            self.buffer = list(self.engine.generate(obs))
        self.count += 1
        return {"action": self.buffer.pop(0), "step": self.count, "latency_ms": 0.0}

    def reset(self):
        self.buffer, self.count = [], 0

    def _init_policy(self):
        self.reset()

    def _ckpt_contract(self):
        return {}  # an engine without an architecture advertises no representation contract

    def shutdown(self):
        pass

    def run(self, host="0.0.0.0", port=8848):
        import websockets

        async def ws_handler(websocket):
            async for message in websocket:
                data = json.loads(message)
                self._log(data)
                kind = data.get("type", "obs")
                if kind == "reset":
                    self.reset()
                    await websocket.send(json.dumps({"type": "reset_ack"}))
                elif kind == "obs":
                    result = self.predict(data)
                    result["type"] = "action"
                    await websocket.send(json.dumps(result))
                elif kind == "ping":
                    await websocket.send(json.dumps({"type": "pong"}))
                else:
                    await websocket.send(json.dumps({"type": "error", "code": "unknown_message_type"}))

        async def serve():
            async with websockets.serve(ws_handler, host, port, max_size=32 * 1024 * 1024, ping_interval=None):
                print(f"fake OpenWAM GR1 server on ws://{host}:{port}", flush=True)
                await asyncio.Future()

        asyncio.run(serve())


def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
    directory = Path(ckpt_dir)
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")
    name = ckpt_name or sorted(p.name for p in directory.glob("checkpoint_step_*.safetensors"))[-1]
    training = yaml.safe_load((directory / "config.yaml").read_text()) or {}
    # merge_deploy_cfg: the deploy yaml's inference.num_frames, else the checkpoint's dataloader.num_frames (33).
    frames = (cfg.get("inference") or {}).get("num_frames") or (training.get("dataloader") or {}).get("num_frames", 33)
    merged = dict(cfg)
    merged["loaded_checkpoint"] = {"dir": str(directory), "name": name, "device": device}
    return PolicyServer(engine=Engine(int(frames) - 1), cfg=merged)


def _build_argparser():
    """The real parser's flags, destinations and defaults (fa431ec)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--denoise-steps", type=int, default=None, dest="denoise_steps")
    parser.add_argument("--denoise-mode", type=str, choices=["sync", "async"], default=None, dest="denoise_mode")
    parser.add_argument("--lead-modality", type=str, choices=["action", "video"], default=None, dest="lead_modality")
    parser.add_argument("--variance-shift-alpha", type=float, default=None, dest="variance_shift_alpha")
    parser.add_argument("--linear-offset", type=float, default=None, dest="linear_offset")
    parser.add_argument("--compile-enabled", type=lambda value: value.lower() == "true", default=None)
    parser.add_argument("--inference-mode", choices=("sync", "async"), default=None, dest="inference_mode")
    parser.add_argument("--inference-horizon", type=int, default=None, dest="inference_horizon")
    parser.add_argument("--inference-delay-steps", type=int, default=None, dest="inference_delay_steps")
    parser.add_argument("overrides", nargs="*")
    return parser


def main(argv=None):
    args = _build_argparser().parse_args(argv)
    cfg = _load_deploy_yaml(args.config)
    ckpt_dir = args.ckpt_dir or cfg.get("checkpoint_path")
    device = args.device or str(cfg.get("device", "cuda"))
    server_cfg = cfg.get("server") or {}
    server = build_server_from_config(cfg=cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=args.ckpt_name)
    server.run(host=args.host or server_cfg.get("host", "0.0.0.0"), port=args.port or server_cfg.get("port", 8848))
'''


def git_commit(root: Path) -> str:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def tracked_diff(root: Path) -> str:
    """The sha256 of the checkout's tracked edits, as the adapter, the freeze and the matrix compile hash them."""
    return hashlib.sha256(subprocess.check_output(["git", "-C", str(root), *TRACKED_DIFF])).hexdigest()


def write(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.write_bytes if isinstance(text, bytes) else path.write_text)(text)
    return path


def env_prefix(path: Path, python: str, site: Path | None = None) -> Path:
    """An env's bin/python: the given interpreter, with the env's site directory first on its path."""
    path.mkdir(parents=True, exist_ok=True)
    prefix = f'PYTHONPATH="{site}${{PYTHONPATH:+:$PYTHONPATH}}" ' if site else ""
    write(path / "bin/python", f'#!/bin/sh\n{prefix}exec "{python}" "$@"\n').chmod(0o755)
    return path


def gym_utils(success_after: int | None, step_seconds: float) -> str:
    from oeh_eval.robocasa_gr1 import TASKS
    values = {"__TASKS__": repr(TASKS), "__SUCCESS_AFTER__": repr(success_after),
              "__STEP_SECONDS__": repr(step_seconds), "__LANGUAGE__": repr(LANGUAGE)}
    return re.sub("|".join(values), lambda match: values[match[0]], GYM_UTILS)


@dataclass
class Host:
    base: Path
    root: Path
    openwam: Path
    checkpoint: Path
    openwam_env: Path
    sim_env: Path
    commit: str
    panel: Path
    assets: Path

    @property
    def client_dir(self) -> Path:
        return self.openwam / "benchmarks/robocasa_gr1"

    @property
    def robosuite(self) -> Path:
        return self.sim_env / "lib/python3.10/site-packages/robosuite"

    @property
    def weights(self) -> Path:
        return self.checkpoint / WEIGHTS

    @property
    def normalizer(self) -> Path:
        return self.checkpoint / "normalization_stats.npy"


def build(base: Path, *, success_after: int | None = 6, step_seconds: float = 0.0, max_steps: int | None = None,
          chunk_rows: int = 4, client_python: str | None = None) -> Host:
    """`max_steps` edits this host's copy of the pinned policy_config.yml (720); `chunk_rows` is the fake checkpoint's
    chunk (its config.yaml's dataloader.num_frames - 1, as the released server reads it)."""
    base = Path(base).resolve()  # campaign paths are resolved; macOS tmp dirs live behind /private
    root, openwam = base / "robocasa-gr1-tabletop-tasks", base / "OpenWAM"
    shutil.copytree(FIXTURES / "robocasa-gr1-tabletop-tasks", root)
    shutil.copytree(FIXTURES / "OpenWAM", openwam)
    if max_steps is not None:
        config = openwam / "benchmarks/robocasa_gr1/policy_config.yml"
        config.write_text(re.sub(r"(?m)^max_steps: \d+$", f"max_steps: {max_steps}", config.read_text()))
    for name, text in {"robocasa/__init__.py": ROBOCASA_INIT, "robocasa/utils/__init__.py": "",
                       "robocasa/utils/gym_utils/__init__.py": gym_utils(success_after, step_seconds)}.items():
        write(root / name, text)
    commit = git_commit(root)
    for name, text in {"openwam/dataloader/__init__.py": DATALOADER_INIT,
                       "openwam/dataloader/utils/gr1_kinematics.py": KINEMATICS,
                       "openwam/deploy/__init__.py": "", "openwam/deploy/server.py": FAKE_SERVER}.items():
        write(openwam / name, text)
    checkpoint = base / "checkpoints" / CHECKPOINT
    write(checkpoint / "config.yaml", f"model: fixture, not a training config\ndataloader:\n  num_frames: "
                                      f"{chunk_rows + 1}\n")
    write(checkpoint / "normalization_stats.npy", b"fixture normalizer, not statistics")
    write(checkpoint / WEIGHTS, b"fixture weights, not a model")
    panel = write(base / "task-panel.json", json.dumps(fixture_panel()))
    assets = write(base / "robocasa-gr1-asset-fingerprint.json", json.dumps(
        [{"root": str(root / "robocasa/models/assets"), "files": 1, "tree_sha256": "fixture"}]))
    sim = base / "envs/robocasa-gr1"
    site = sim / "lib/python3.10/site-packages"
    shutil.copytree(FIXTURES / "robosuite/robosuite", site / "robosuite")
    for name, text in {"gymnasium/__init__.py": GYMNASIUM_INIT, "gymnasium/spaces.py": GYMNASIUM_SPACES,
                       "gymnasium/envs/__init__.py": "", "gymnasium/envs/registration.py": GYMNASIUM_REGISTRATION}.items():
        write(site / name, text)
    python = client_python or os.environ.get("OEH_TEST_ROBOCASA_GR1_PYTHON") or sys.executable
    return Host(base, root, openwam, checkpoint, env_prefix(base / "envs/openwam", sys.executable),
                env_prefix(sim, python, site), commit, panel, assets)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_set(host: Host) -> str:
    return hashlib.sha256(sha(host.weights).encode()).hexdigest()


def condition(host: Host, kind: str, *, policy_config: Path | None = None, teacher: str | None = TEACHER) -> dict:
    row = {
        "display_name": {"openwam_direct": "OpenWAM-alpha direct",
                         "oeh": "OpenWAM-alpha reviewed through OEH"}[kind],
        "policy": {"kind": kind, "dir": str(host.client_dir), "env": str(host.openwam_env),
                   "checkpoint_name": f"{CHECKPOINT}-fixture", "checkpoint_dir": str(host.checkpoint),
                   "eval_env": str(host.sim_env)},
        "model": {"model_id": f"{CHECKPOINT} (fixture bytes)", "checkpoint_sha256": weight_set(host),
                  "normalization_sha256": sha(host.normalizer)},
        "inputs": {"permitted_observations": ["vision", "state", "instruction"], "action_fields": list(EEF33_FIELDS),
                   "action_limits": {"native_action": "eef33", "finite": True}, "embodiment": "gr1_eef33"},
        "budgets": {"max_chunk_steps": 1, "wall_seconds": 120, "server_ready_seconds": 60},
        "compute": {"concurrency": 1, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture",
                    "env_gpu_model": "fixture", "driver_version": "fixture", "simulator_version": "fixture",
                    "policy_env_identity": "fixture", "sim_env_identity": "fixture"},
        "configuration": {},
        "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"],
    }
    if kind == "oeh":
        row["policy"]["endpoint"] = "ws://127.0.0.1:<per-attempt port> (oeh_eval.robocasa_gr1_launch)"
        row["configuration"] = {"policy_config": str(policy_config)}
        row["evidence_requirements"] += ["executed_actions", "oeh_admission", "oeh_receipt"]
        if teacher:
            row["model"].update(teacher_model_id=teacher, teacher_provider="OpenAI Responses API (reasoning high)",
                                teacher_inputs=list(TEACHER_INPUTS), usage_source="Responses API usage per call")
    return row


def campaign(host: Host, conditions: dict, path: Path, *, comparisons: list | None = None,
             settings: dict | None = None, panel_edit=None) -> Path:
    panel = json.loads(host.panel.read_text())
    cases = panel["benchmarks"]["robocasa_gr1"]["cases"]
    if panel_edit is not None:
        panel_edit(next(case for case in cases if case["case_id"] == CASE))
    panel_path = write(path.with_name(path.stem + "-panel.json"), json.dumps(panel))
    case = next(case for case in cases if case["case_id"] == CASE)
    config = {"schema": "oeh.eval.campaign.v3", "adapter": "robocasa_gr1", "split": "development",
              "benchmark_root": str(host.root), "openwam_root": str(host.openwam), "seeds": [case["seed"]],
              "benchmark_settings": {"task": case["task"], "env_id": case["env_id"], "source_commit": host.commit,
                                     "native_step_limit": case["native_step_limit"], "num_episodes": 1,
                                     "tracked_diff_sha256": tracked_diff(host.root), "client_prefix": [],
                                     **(settings or {})},
              "assets": {str(host.assets): sha(host.assets)}, "conditions": conditions,
              "comparisons": comparisons or [],
              "task_panel": {"path": str(panel_path), "sha256": sha(panel_path), "case_id": CASE}}
    path.write_text(json.dumps(config, indent=2))
    return path


def teacher_block(url: str, key_file: Path) -> dict:
    """A Responses API teacher (the policy tests' FakeTeacher answers it); its key stays in the named file."""
    return {"model": TEACHER, "reasoning_effort": "high", "api_key_file": str(key_file), "base_url": url,
            "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
            "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}}


def oeh_config(host: Host, output: Path, *, kernel: str, teacher: dict, native_step_limit: int = 720,
               chunk_rows: int = 4, **extra) -> Path:
    """Freeze the repository's RoboCasa GR1 review template against the fixture host with the real freeze.

    The config is labelled synthetic (the fixture checkout is not the upstream commit) and its teacher is `teacher`.
    The review workspace is derived by `oeh_policy.robocasa_gr1_bounds` from this host's vendored robosuite and robocasa
    files and the vendored pinned `gr1_kinematics.py` in `fixtures/robocasa_gr1` (this host's is a fake without
    MuJoCo)."""
    from unittest.mock import patch
    from oeh_policy import robocasa_gr1_bounds
    from oeh_policy.robocasa_gr1_freeze import freeze
    template = json.loads((REPOSITORY / "python/oeh-policy/examples/robocasa-gr1-review.template.json").read_text())
    template.update(data_kind="synthetic", repository=str(REPOSITORY), kernel=kernel,
                    output=str(output.parent / f"{output.stem}-runtime"), model_id="synthetic-openwam-fixture",
                    native_step_limit=native_step_limit, max_chunk_steps=chunk_rows, identity_paths=[], **extra)
    template["review"]["teacher"] = copy.deepcopy(teacher)
    template["robocasa_gr1"].update(
        root=str(host.root), robosuite_root=str(host.robosuite), openwam_root=str(host.openwam),
        official_client_path=str(host.client_dir / "openwam2robocasa_gr1_interface.py"),
        official_runner_path=str(host.client_dir / "single_eval.py"),
        official_config_path=str(host.client_dir / "policy_config.yml"), checkpoint_file=str(host.weights),
        normalization_file=str(host.normalizer), expected_checkpoint_sha256=sha(host.weights),
        expected_normalization_sha256=sha(host.normalizer), task=TASK, env_id=ENV_ID, seed=SEED)
    source = output.with_name(output.stem + ".template.json")
    source.write_text(json.dumps(template))
    derive = robocasa_gr1_bounds.derive_bounds
    with patch.object(robocasa_gr1_bounds, "derive_bounds",
                      lambda robosuite, robocasa, openwam, **kwargs: derive(robosuite, robocasa, FIXTURES / "OpenWAM",
                                                                           **kwargs)):
        freeze(source, output)
    return output
