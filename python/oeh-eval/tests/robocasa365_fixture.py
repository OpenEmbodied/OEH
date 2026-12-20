"""A RoboCasa365 campaign host in a temporary directory: pinned sources, fakes for everything else.

The pinned OpenWAM loop (`benchmarks/robocasa365/single_eval.py`), the released client and its utilities, robocasa's
dataset registry and gym wrapper and robosuite's PandaOmron files are the vendored upstream copies in
`fixtures/robocasa365` (see its README), and they run as they are. Faked here: gymnasium (its registry, `make` and the
spaces the gym wrapper builds), the parts of the `robocasa` and `robosuite` packages the loop and the wrapper import,
robocasa's `create_env` with a kinematic PandaOmron kitchen behind it (no MuJoCo, no kitchen assets, no rendering),
the OpenWAM `openwam.deploy.server` module (the real one's entry points and wire protocol, a deterministic stand-in
for the model with the sync executor's chunk buffer), a Responses API teacher and the conda env prefixes. Nothing
here is a benchmark result.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

FIXTURES = Path(__file__).resolve().parent / "fixtures/robocasa365"
REPOSITORY = Path(__file__).resolve().parents[3]
TEMPLATE = REPOSITORY / "python/oeh-policy/examples/robocasa365-review.template.json"
TASK = "OpenDrawer"
GROUP = "atomic_seen"
SEED = 0
CASE = f"{TASK}__s{SEED}"
HORIZON = 750  # robocasa a07e365 utils/dataset_registry.py ATOMIC_TASK_DATASETS OpenDrawer
WEIGHTS = "checkpoint_step_30000.safetensors"
CHECKPOINT = "OpenWAM-Alpha-Sim-RoboCasa365"
ACTION_FIELDS = ["action.end_effector_position", "action.end_effector_rotation", "action.gripper_close",
                 "action.base_motion", "action.control_mode"]
INSTRUCTION = "Open the drawer."
# What the review condition's teacher reads (oeh_eval.robocasa365_emit.TEACHER_INPUTS names the same for the spec).
TEACHER_INPUTS = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right", "ee_state",
                  "mobile_base", "task_instruction", "task_context", "openwam_candidate"]
KEY = "sk-test-FIXTUREKEY-robocasa365-0123456789"
# The fake kitchen's (layout, style) scenes, drawn from its seeded rng on reset as robocasa's Kitchen draws them.
LAYOUTS = [(layout, style) for layout in range(1, 11) for style in range(1, 13)]
PILOT = {"case_id": CASE, "role": "pilot", "domain": TASK, "group": GROUP, "task": TASK, "split": "pretrain",
         "seed": SEED, "num_trials": 1, "native_step_limit": HORIZON}


def expected_scene(seed: int) -> tuple[int, int]:
    """The (layout, style) the fake kitchen draws first from `np.random.default_rng(seed)`, as the gym wrapper's
    reset(seed) seeds it."""
    import numpy as np
    return LAYOUTS[int(np.random.default_rng(seed).integers(len(LAYOUTS)))]


def fixture_panel() -> dict:
    """A frozen RoboCasa365-only panel, independent of the repository's panel selection."""
    return {"schema": "oeh.eval.task_panel.v1",
            "benchmarks": {"robocasa365": {"status": "frozen", "cases": [dict(PILOT)]}}}


# ---------------------------------------------------------------- fake third-party packages (the client env's site)

GYMNASIUM = {
    "gymnasium/__init__.py": '''"""Fake gymnasium: what robocasa's gym wrapper and OpenWAM's RoboCasa365 loop use. Like gymnasium 1.x, `make`
wraps the environment it builds, and its wrapper forwards reset, step and close, never other attributes."""
from . import spaces
from .core import Env, Wrapper
from .envs.registration import make, register
''',
    "gymnasium/core.py": '''class Env:
    metadata = {"render_modes": []}

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def close(self):
        pass

    @property
    def unwrapped(self):
        return self


class Wrapper(Env):
    def __init__(self, env):
        self.env = env

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        return self.env.close()

    @property
    def unwrapped(self):
        return self.env.unwrapped
''',
    "gymnasium/spaces.py": '''import numpy as np


class Box:
    def __init__(self, low, high, shape=None, dtype=np.float32, seed=None):
        self.low, self.high, self.shape, self.dtype = low, high, None if shape is None else tuple(shape), dtype


class Discrete:
    def __init__(self, n, seed=None, start=0):
        self.n, self.start = n, start


class Text:
    def __init__(self, max_length, *, min_length=1, charset=None, seed=None):
        self.max_length, self.min_length, self.charset = max_length, min_length, charset


class Dict(dict):
    def __init__(self, spaces=None, seed=None, **kwargs):
        super().__init__(dict(spaces or {}), **kwargs)
''',
    "gymnasium/envs/__init__.py": "from .registration import make, register, registry\n",
    "gymnasium/envs/registration.py": '''import importlib

registry = {}


def register(id, entry_point=None, **kwargs):
    registry[id] = {"entry_point": entry_point, "kwargs": dict(kwargs.get("kwargs") or {})}


def make(id, **kwargs):
    from ..core import Wrapper
    if id not in registry:
        raise KeyError(f"No registered env with id: {id}")
    module, name = registry[id]["entry_point"].split(":")
    env = getattr(importlib.import_module(module), name)(**{**registry[id]["kwargs"], **kwargs})
    return Wrapper(env)
''',
}

ROBOSUITE = {
    "robosuite/__init__.py": '"""Fake robosuite package root (robocasa\'s gym wrapper imports it)."""\n',
    "robosuite/controllers/__init__.py": "",
    "robosuite/controllers/composite/__init__.py": "",
    "robosuite/controllers/composite/composite_controller.py": '''import numpy as np


class CompositeController:
    """The parts of robosuite's composite controller robocasa's gym wrapper reads."""

    def __init__(self, part_controllers, split_indexes, size):
        self.part_controllers = dict(part_controllers)
        self._action_split_indexes = dict(split_indexes)
        self.action_limits = (-np.ones(size), np.ones(size))


class HybridMobileBase(CompositeController):
    """A mobile base's composite controller: the gym wrapper writes the base mode as its last action entry."""
''',
    "robosuite/environments/__init__.py": "",
    "robosuite/environments/base.py": "REGISTERED_ENVS = {}\n",
}

ROBOCASA = {
    "robocasa/__init__.py": '''"""Fake robocasa package root. The real one defines every kitchen environment class, each of which registers
itself with robosuite (REGISTERED_ENVS), whose names the gym wrapper turns into robocasa/<Task> ids; here every task
of the pinned dataset registry is registered by name, and robocasa.utils.env_utils.create_env builds the fake
kitchen."""
from robosuite.environments.base import REGISTERED_ENVS

from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS

for _task in (*ATOMIC_TASK_DATASETS, *COMPOSITE_TASK_DATASETS):
    REGISTERED_ENVS[_task] = None
''',
    "robocasa/macros.py": '"""Fake robocasa.macros: the setting the dataset registry reads."""\nDATASET_BASE_PATH = None\n',
    "robocasa/utils/__init__.py": "",
    "robocasa/wrappers/__init__.py": "",
    "robocasa/utils/env_utils.py": '''"""Fake robocasa.utils.env_utils.create_env: a kinematic PandaOmron kitchen with the surface robocasa's pinned gym
wrapper uses (reset and step on raw robosuite observations, the robot's composite controller layout, get_ep_meta,
_check_success, sim.data.qpos and the rng the wrapper seeds). reset draws the layout and style, then the base pose,
from that rng, as robocasa's Kitchen does. One native step moves the arm's goal by the OSC_POSE delta in the base
frame (0.05 m and 0.5 rad per unit; arm mode from the measured pose, base mode from the previous goal), the base by
its velocities for 0.05 s (1 m/s forward and side, 1.5 rad/s yaw), the torso by up to 5 cm and the fingers 4 mm
toward the commanded end. Success after SUCCESS_AFTER steps (None: never). No MuJoCo, no assets: the views are
drawn from the state."""
import math
import time
from types import SimpleNamespace

import numpy as np

from robosuite.controllers.composite.composite_controller import HybridMobileBase
from robosuite.environments.base import REGISTERED_ENVS

SUCCESS_AFTER = __SUCCESS_AFTER__
STEP_SECONDS = __STEP_SECONDS__
LAYOUTS = __LAYOUTS__
INSTRUCTIONS = {"OpenDrawer": "Open the drawer.", "CloseFridge": "Close the fridge door."}
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")


def _turn(vector):
    vector = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _xyzw(m):
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([x, y, z, w])


class _Robot:
    def __init__(self):
        self.robot_model = SimpleNamespace(naming_prefix="robot0_")
        self.composite_controller = HybridMobileBase(
            {"right": "OSC_POSE", "right_gripper": "GRIP", "base": "JOINT_VELOCITY", "torso": "JOINT_POSITION"},
            {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11)}, 12)


class FakeKitchen:
    viewer = None
    viewer_get_obs = False

    def __init__(self, env_name, split, camera_widths, camera_heights, seed):
        if env_name not in REGISTERED_ENVS:
            raise ValueError(f"environment {env_name} not registered")
        self.env_name, self.split = env_name, split
        self.camera_widths, self.camera_heights = camera_widths, camera_heights
        self.rng = np.random.default_rng(seed)
        self.robots = [_Robot()]
        self.steps = 0

    def reset(self):
        layout, style = LAYOUTS[int(self.rng.integers(len(LAYOUTS)))]
        self.base = np.array([float(self.rng.uniform(0.5, 3.0)), float(self.rng.uniform(0.5, 3.0)), 0.7])
        self.yaw = math.radians(90.0 * int(self.rng.integers(4)))
        self.torso = 0.0
        self.p, self.r = np.array([0.5, 0.0, 0.3]), _turn([math.pi, 0, 0])
        self.goal_p, self.goal_r = self.p.copy(), self.r.copy()
        self.finger, self.steps = 0.04, 0
        self.meta = {"layout_id": int(layout), "style_id": int(style),
                     "lang": INSTRUCTIONS.get(self.env_name, f"Do the {self.env_name} task."),
                     # evaluator-only: never a policy input
                     "fixture_object_refs": {"target": "EVALUATOR_ONLY_LAYOUT"}}
        return self._get_observations(force_update=True)

    def get_ep_meta(self):
        return dict(self.meta)

    @property
    def sim(self):
        qpos = np.concatenate([self.base[:2], [self.yaw, self.torso], self.p, _xyzw(self.r), [self.finger, -self.finger]])
        return SimpleNamespace(data=SimpleNamespace(qpos=qpos))

    def _view(self, index):
        height, width = self.camera_heights, self.camera_widths
        rows, columns = np.mgrid[0:height, 0:width]
        shift = int(1000 * (self.base[0] + self.base[1] + self.p[0] + self.p[2])) + 7 * self.steps + 50 * index
        return np.stack([(columns + shift) % 256, (rows + 2 * shift) % 256, (rows + columns + 40 * index) % 256],
                        axis=-1).astype(np.uint8)

    def _get_observations(self, force_update=False):
        heading = _turn([0, 0, self.yaw])
        obs = {"robot0_base_pos": self.base.copy(), "robot0_base_quat": _xyzw(heading),
               "robot0_base_to_eef_pos": self.p.copy(), "robot0_base_to_eef_quat": _xyzw(self.r),
               "robot0_gripper_qpos": np.array([self.finger, -self.finger]),
               "obj_pos": np.array([2.0, 1.0, 0.9])}  # an object's state: the wrapper hands the policy none of it
        for index, camera in enumerate(CAMERAS):
            obs[f"{camera}_image"] = self._view(index)
        return obs

    def step(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (12,):
            raise ValueError(f"PandaOmron takes 12 action values, got {a.shape}")
        origin_p, origin_r = (self.goal_p, self.goal_r) if a[11] > 0 else (self.p, self.r)
        self.goal_p = origin_p + 0.05 * np.clip(a[0:3], -1, 1)
        self.goal_r = _turn(0.5 * np.clip(a[3:6], -1, 1)) @ origin_r
        self.p, self.r = self.goal_p.copy(), self.goal_r.copy()
        forward, side, yaw = np.clip(a[7:10], -1, 1) * np.array([1.0, 1.0, 1.5])
        heading = _turn([0, 0, self.yaw])
        self.base[:2] += 0.05 * (forward * heading[:2, 0] + side * heading[:2, 1])
        self.yaw += 0.05 * yaw
        lift = float(np.clip(self.torso + 0.05 * np.clip(a[10], -1, 1), 0.0, 0.34)) - self.torso
        self.torso, self.base[2] = self.torso + lift, self.base[2] + lift
        self.finger += float(np.clip((0.0 if a[6] > 0 else 0.04) - self.finger, -0.004, 0.004))
        self.steps += 1
        time.sleep(STEP_SECONDS)
        return self._get_observations(), 0.0, False, {}

    def _check_success(self):
        return SUCCESS_AFTER is not None and self.steps >= SUCCESS_AFTER

    def close(self):
        pass


def create_env(env_name, robots="PandaOmron", controllers=None, camera_names=None, camera_widths=128,
               camera_heights=128, seed=None, render_onscreen=False, split=None, **kwargs):
    return FakeKitchen(env_name, split, camera_widths, camera_heights, seed)
''',
}

FAKE_SERVER = '''"""Fake openwam.deploy.server: the real module's main / build_server_from_config / PolicyServer.run and WebSocket
protocol, with a deterministic stand-in for the model behind the sync executor RoboCasa365 runs (configs/deploy.yaml:
inference_mode sync, inference_horizon null): a chunk of ROWS compact action15 rows is generated only when the buffer
is empty, one row is popped per request, and RESET empties the buffer. It loads no weights. As in the real module,
the engine is built once and each PolicyServer(engine, cfg) keeps its own buffer, so a shared service
(oeh_eval.shared_openwam's official flavor) can serve several sessions from it."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import yaml

ROWS = 32  # the checkpoint's dataloader num_frames 33, less one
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
    """The stand-in model: a chunk of ROWS action15 rows from one observation."""

    def __init__(self):
        self.chunks = 0

    def generate(self, obs):
        # action15: the native normalized delta xyz (0.1: 5 mm along the base's x, depending a little on the views),
        # rot6d of no rotation, the flipped gripper (+1: open), base forward 0.25 (1.25 cm a step), no side, yaw or
        # torso motion, control mode -1 (arm).
        self.chunks += 1
        image = hashlib.sha256(json.dumps(obs["images"], sort_keys=True).encode()).digest()[0] / 255.0
        return [[0.1 + image * 1e-3, 0.0, 0.02 * (row % 3 - 1), 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0,
                 -1.0] for row in range(ROWS)]


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg, self.buffer, self.count = engine, cfg, [], 0
        events = os.environ.get("OEH_EVAL_EVENTS")
        self.wire = Path(events).parent / "fake-server-wire.jsonl" if events else None
        if events:  # what of the campaign's environment reached the server process
            (Path(events).parent / "fake-server-env.json").write_text(
                json.dumps({"OEH_CODEX_HOME": os.environ.get("OEH_CODEX_HOME")}))

    def _log(self, message):
        if self.wire is not None:
            body = json.dumps(message, sort_keys=True).encode()
            with self.wire.open("a") as stream:
                stream.write(json.dumps({"type": message.get("type"), "sha256": hashlib.sha256(body).hexdigest()}) + "\\n")

    def predict(self, obs):
        if not self.buffer:
            self.buffer = self.engine.generate(obs)
        self.count += 1
        return {"action": self.buffer.pop(0), "step": self.count, "latency_ms": 0.0}

    def reset(self):
        self.buffer.clear()
        self.count = 0

    def _init_policy(self):
        self.reset()

    def _ckpt_contract(self):  # the checkpoint's representation contract
        return {"representation": "robocasa365"}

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
                    await websocket.send(json.dumps({"type": "pong", **self._ckpt_contract()}))
                else:
                    await websocket.send(json.dumps({"type": "error", "code": "unknown_message_type"}))

        async def serve():
            async with websockets.serve(ws_handler, host, port, max_size=32 * 1024 * 1024, ping_interval=None):
                print(f"fake OpenWAM server on ws://{host}:{port}", flush=True)
                await asyncio.Future()

        asyncio.run(serve())


def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
    directory = Path(ckpt_dir)
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")
    name = ckpt_name or sorted(p.name for p in directory.glob("checkpoint_step_*.safetensors"))[-1]
    merged = dict(cfg)
    merged["loaded_checkpoint"] = {"dir": str(directory), "name": name, "device": device}
    return PolicyServer(engine=Engine(), cfg=merged)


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


def env_prefix(path: Path, python: str, pythonpath: tuple[Path, ...] = ()) -> Path:
    """A conda env prefix stand-in: bin/python runs `python`, with `pythonpath` importable ahead of the rest (what
    the RoboCasa365 env's site-packages and its editable robocasa and robosuite installs give)."""
    (path / "bin").mkdir(parents=True)
    wrapper = path / "bin/python"
    exports = ""
    if pythonpath:
        joined = ":".join(str(item) for item in pythonpath)
        exports = f'export PYTHONPATH="{joined}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
    wrapper.write_text(f'#!/bin/sh\n{exports}exec "{python}" "$@"\n')
    wrapper.chmod(0o755)
    return path


def write_tree(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def set_horizons(registry: Path, horizons: dict[str, int]) -> None:
    """Edit a registry copy: each task's `horizon=` line (the first one after its `<Task>=dict(` entry)."""
    text = registry.read_text(encoding="utf-8")
    for task, value in horizons.items():
        text, count = re.subn(rf"(?ms)(^    {task}=dict\(.*?^        horizon=)\d+", rf"\g<1>{value}", text, count=1)
        if count != 1:
            raise ValueError(f"no {task} entry in {registry}")
    registry.write_text(text, encoding="utf-8")


@dataclass
class Host:
    base: Path
    robocasa: Path
    robosuite: Path
    openwam: Path
    site: Path
    checkpoint: Path
    openwam_env: Path
    robocasa_env: Path
    commit: str
    robosuite_commit: str
    panel: Path
    assets: Path
    horizon: int

    @property
    def client_dir(self) -> Path:
        return self.openwam / "benchmarks/robocasa365"

    @property
    def weights(self) -> Path:
        return self.checkpoint / WEIGHTS


def build(base: Path, *, success_after: int | None = 6, horizons: dict[str, int] | None = None,
          step_seconds: float = 0.0, client_python: str | None = None) -> Host:
    """`horizons` edits this host's copy of robocasa's dataset registry (and the fixture panel's step limit)."""
    base = Path(base).resolve()  # campaign paths are resolved; macOS tmp dirs live behind /private
    ignore = shutil.ignore_patterns("__pycache__")
    robocasa, robosuite, openwam, site = base / "robocasa", base / "robosuite", base / "OpenWAM", base / "site"
    for tree, target in (("robocasa", robocasa), ("robosuite", robosuite), ("OpenWAM", openwam)):
        shutil.copytree(FIXTURES / tree, target, ignore=ignore)
    if horizons:
        set_horizons(robocasa / "robocasa/utils/dataset_registry.py", horizons)
    kitchen = ROBOCASA["robocasa/utils/env_utils.py"]
    for name, value in (("__SUCCESS_AFTER__", success_after), ("__STEP_SECONDS__", step_seconds),
                        ("__LAYOUTS__", LAYOUTS)):
        kitchen = kitchen.replace(name, repr(value))
    write_tree(robocasa, {**ROBOCASA, "robocasa/utils/env_utils.py": kitchen})
    write_tree(robosuite, ROBOSUITE)
    commit, robosuite_commit = git_commit(robocasa), git_commit(robosuite)
    write_tree(openwam, {"openwam/__init__.py": "", "openwam/deploy/__init__.py": "",
                         "openwam/deploy/server.py": FAKE_SERVER})
    write_tree(site, GYMNASIUM)
    checkpoint = base / "checkpoints" / CHECKPOINT
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.yaml").write_text("dataloader:\n  num_frames: 33\n")
    (checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer, not statistics")
    (checkpoint / WEIGHTS).write_bytes(b"fixture weights, not a model")
    horizon = (horizons or {}).get(TASK, HORIZON)
    panel = fixture_panel()
    panel["benchmarks"]["robocasa365"]["cases"][0]["native_step_limit"] = horizon
    panel_path = base / "task-panel.json"
    panel_path.write_text(json.dumps(panel))
    assets = base / "robocasa365-asset-fingerprint.json"
    assets.write_text(json.dumps([{"root": str(robocasa / "robocasa/models/assets"), "files": 1,
                                   "tree_sha256": "fixture"}]))
    client = client_python or os.environ.get("OEH_TEST_ROBOCASA365_PYTHON") or sys.executable
    return Host(base, robocasa, robosuite, openwam, site, checkpoint,
                env_prefix(base / "envs/openwam", sys.executable),
                env_prefix(base / "envs/robocasa365", client, (site, robocasa, robosuite)),
                commit, robosuite_commit, panel_path, assets, horizon)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weight_set(host: Host) -> str:
    return hashlib.sha256(sha(host.weights).encode()).hexdigest()


def condition(host: Host, kind: str, *, policy_config: Path | None = None) -> dict:
    row = {
        "display_name": {"openwam_direct": "OpenWAM-alpha direct", "oeh": "OpenWAM-alpha through OEH review"}[kind],
        "policy": {"kind": kind, "dir": str(host.client_dir), "env": str(host.openwam_env),
                   "checkpoint_name": f"{CHECKPOINT}-fixture", "checkpoint_dir": str(host.checkpoint),
                   "eval_env": str(host.robocasa_env)},
        "model": {"model_id": f"{CHECKPOINT} (fixture bytes)", "checkpoint_sha256": weight_set(host),
                  "normalization_sha256": sha(host.checkpoint / "normalization_stats.npy")},
        "inputs": {"permitted_observations": ["vision", "state", "instruction"], "action_type": "robocasa365_action12",
                   "action_fields": list(ACTION_FIELDS),
                   "action_limits": {"native_action": "robocasa365_action12", "finite": True}},
        "budgets": {"max_chunk_steps": 1, "wall_seconds": 240, "server_ready_seconds": 60},
        "compute": {"concurrency": 1, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture",
                    "env_gpu_model": "fixture", "driver_version": "fixture", "simulator_version": "fixture",
                    "policy_env_identity": "fixture", "sim_env_identity": "fixture"},
        "configuration": {},
        "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"],
    }
    if kind == "oeh":
        row["policy"]["endpoint"] = "ws://127.0.0.1:<per-attempt port> (oeh_eval.robocasa365_launch)"
        row["configuration"] = {"policy_config": str(policy_config)}
        row["evidence_requirements"] += ["executed_actions", "oeh_admission", "oeh_receipt"]
        teacher = {}
        if policy_config is not None and Path(policy_config).is_file():
            teacher = json.loads(Path(policy_config).read_text())["review"]["teacher"]
        row["model"].update(teacher_model_id=teacher.get("model", "synthetic-teacher"),
                            teacher_provider="fixture Responses API (reasoning high)",
                            teacher_inputs=list(TEACHER_INPUTS), usage_source="Responses API usage per call")
    return row


def campaign(host: Host, conditions: dict, path: Path, *, comparisons: list | None = None,
             settings: dict | None = None, panel_edit=None) -> Path:
    panel = json.loads(host.panel.read_text())
    cases = panel["benchmarks"]["robocasa365"]["cases"]
    if panel_edit is not None:
        panel_edit(next(case for case in cases if case["case_id"] == CASE))
    panel_path = path.with_name(path.stem + "-panel.json")
    panel_path.write_text(json.dumps(panel))
    case = next(case for case in cases if case["case_id"] == CASE)
    config = {"schema": "oeh.eval.campaign.v3", "adapter": "robocasa365", "split": "development",
              "benchmark_root": str(host.robocasa), "robosuite_root": str(host.robosuite),
              "openwam_root": str(host.openwam), "seeds": [case["seed"]],
              "benchmark_settings": {"task": case["task"], "split": case["split"], "group": case["group"],
                                     "source_commit": host.commit, "robosuite_commit": host.robosuite_commit,
                                     "native_step_limit": case["native_step_limit"], "num_trials": 1,
                                     "client_prefix": [], **(settings or {})},
              "assets": {str(host.assets): sha(host.assets)}, "conditions": conditions,
              "comparisons": comparisons or [],
              "task_panel": {"path": str(panel_path), "sha256": sha(panel_path), "case_id": CASE}}
    path.write_text(json.dumps(config, indent=2))
    return path


# ---------------------------------------------------------------- the review condition's teacher and frozen config

def assessment(status="progressing", intent="aligned", first=False):
    return {"task_progress": {"verified_completed": [], "currently_attempting": "reach", "remaining": ["open"]},
            "current_subgoal": "reach the drawer handle", "execution_status": "not_started" if first else status,
            "execution_evidence": "views", "expected_next_intent": "approach", "predicted_next_intent": "approach",
            "intent_status": intent, "intent_evidence": "trajectory"}


def decision(packet: dict, mode: str, steps: int, *, delta=(0.0, 0.0, 0.0)) -> dict:
    """A teacher decision on the packet's one arm: OpenWAM's rows (student), or a small edit of them (a takeover the
    review method accepts after a failed execution)."""
    arm, current = next(iter(packet["current_eef"].items()))
    status = "progressing" if mode == "student" else "failed"
    return {"request_id": packet["request_id"], "mode": mode, "steps": steps, "reason": f"fixture {mode}",
            "edit": {arm: {"delta_position": list(delta), "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}},
            "target": {arm: {"position": current["position"], "quaternion_wxyz": current["quaternion_wxyz"],
                             "gripper_closed": False}},
            "assessment": assessment(status, first=packet["decision"] == 0)}


class Teacher:
    """A Responses API endpoint (the review teacher's transport) answering each packet with the next scripted
    decision, a function of the packet. It records every request for the tests' checks."""

    def __init__(self, script):
        self.script, self.requests, self.gets = list(script), [], []
        teacher = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # the runtime's preflight: GET /v1/models/<model>
                teacher.gets.append(self.path)
                self.reply(200, {"id": self.path.rsplit("/", 1)[-1], "object": "model"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                teacher.requests.append(body)
                index = len(teacher.requests)
                arguments = teacher.script[min(index - 1, len(teacher.script) - 1)](teacher.packet(body))
                self.reply(200, {"id": f"resp_{index}", "status": "completed", "output": [
                    {"type": "reasoning", "id": f"rs_{index}", "encrypted_content": "opaque", "summary": []},
                    {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}",
                     "name": "robodojo_execute", "arguments": json.dumps(arguments), "status": "completed"}],
                    "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600},
                              "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20},
                              "total_tokens": 1050}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    @staticmethod
    def packet(body: dict) -> dict:
        for item in reversed(body["input"]):
            content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
            for part in content if isinstance(content, list) else ():
                if part.get("type") == "input_text" and part["text"].startswith('{"'):
                    data = json.loads(part["text"])
                    if "student_proposal" in data:
                        return data
        raise AssertionError("no review packet in the request")

    def packets(self) -> list[dict]:
        return [self.packet(body) for body in self.requests]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def oeh_config(host: Host, output: Path, *, kernel: str, teacher_url: str, **extra) -> Path:
    """Freeze the repository's RoboCasa365 review template against the fixture host with the real freeze.

    The config is labelled synthetic (the fixture checkouts are not the upstream commits). Its teacher is the
    Responses API transport pointed at `teacher_url` (the template's is Codex's app-server), with its key in a file
    beside the host; the review timings are shortened for a test that answers at once."""
    from oeh_policy.robocasa365_freeze import freeze
    key = host.base / "secrets/openai.env"
    key.parent.mkdir(exist_ok=True)
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    template.update(data_kind="synthetic", repository=str(REPOSITORY), kernel=kernel,
                    output=str(output.parent / f"{output.stem}-runtime"), model_id="synthetic-openwam-fixture",
                    native_step_limit=host.horizon, wall_seconds=300, identity_paths=[], **extra)
    template["review"].update(call_seconds=8, hold_reserve_s=1, first_call_extra_seconds=0, teacher_max_wait_s=30,
                              turn_seconds=200,
                              teacher={"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                       "base_url": teacher_url, "request_timeout_s": 10, "max_attempts": 1,
                                       "retry_delays_s": [0],
                                       "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}})
    template["robocasa365"].update(
        root=str(host.robocasa), robosuite_root=str(host.robosuite), openwam_root=str(host.openwam),
        official_client_path=str(host.client_dir / "openwam2robocasa365_interface.py"),
        official_eval_path=str(host.client_dir / "single_eval.py"), checkpoint_file=str(host.weights),
        normalization_file=str(host.checkpoint / "normalization_stats.npy"),
        expected_checkpoint_sha256=sha(host.weights),
        expected_normalization_sha256=sha(host.checkpoint / "normalization_stats.npy"),
        task=TASK, split="pretrain", seed=SEED)
    source = output.with_name(output.stem + ".template.json")
    source.write_text(json.dumps(template))
    freeze(source, output)
    return output
