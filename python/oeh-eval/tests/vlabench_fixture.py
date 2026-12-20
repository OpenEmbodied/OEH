"""A VLABench campaign host in a temporary directory: pinned sources, fakes for everything else.

The pinned `evaluation/evaluator/base.py` (the official Evaluator), `envs/__init__.py` (`load_env`), `envs/dm_env.py`
(the environment class whose reset, step, observation and metric methods run), the task and robot configs, OpenWAM's
`single_eval.py`, its released client and its utilities are the vendored upstream copies in `fixtures/vlabench` (see
its README). Faked here: dm_control (`composer.Environment`, `PhysicsError`) and MuJoCo behind a small physics with four
cameras, the task (`tasks/dm_task.py`: the scene, its seeded texture draw, success, intention and progress), the robot
(`robots/__init__.py`: a Franka whose "IK" returns the target pose itself), `utils/` (the registry, the Euler helpers
without SciPy, depth2cloud), mediapy and tqdm, the OpenWAM `openwam.deploy.server` module (same entry points and wire
protocol, a deterministic stand-in for the model that generates chunks as the released sync executor does) and the env
prefixes. The track files are synthetic (three small episodes per task). Nothing here is a benchmark result.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

FIXTURES = Path(__file__).resolve().parent / "fixtures/vlabench"
REPOSITORY = Path(__file__).resolve().parents[3]
TRACK = "track_1_in_distribution"
TASK = "select_toy"
EPISODE = 1
CASE = f"t1__{TASK}__e{EPISODE}"
EPISODES = 3  # synthetic track episodes per task
WEIGHTS = "checkpoint_step_40000.safetensors"
SETTLE = 20  # envs/dm_env.py reset: 2 x reset_wait_step (load_env's default 10) settle steps before the episode
FIELDS3 = ["target_pos", "target_euler", "gripper_state"]

COMPOSER = '''"""Fake dm_control.composer: the Environment base class VLABench's LM4ManipDMEnv extends (reset, step, close,
task, physics), driving the fixture task's hooks; step raises the task's scheduled PhysicsError like composer does."""
import numpy as np


class TimeStep:
    def __init__(self, kind):
        self.kind = kind

    def first(self):
        return self.kind == "first"

    def mid(self):
        return self.kind == "mid"

    def last(self):
        return self.kind == "last"


class Environment:
    def __init__(self, task, time_limit=float("inf"), random_state=None, **kwargs):
        self._task = task
        self._physics = task.make_physics()
        self._time_limit = time_limit
        self._random_state = np.random.RandomState(random_state)  # dm_control's: from the OS when None

    @property
    def task(self):
        return self._task

    @property
    def physics(self):
        return self._physics

    def reset(self):
        self._task.initialize_episode(self._physics, self._random_state)
        return TimeStep("first")

    def step(self, action):
        self._task.before_step(self._physics, action, self._random_state)
        self._task.after_step(self._physics, self._random_state)
        return TimeStep("last" if self._task.should_terminate_episode(self._physics) else "mid")

    def close(self):
        self._task.closed = True
'''

PHYSICS_ERROR = '''class PhysicsError(RuntimeError):
    """dm_control.rl.control.PhysicsError: what composer.Environment.step raises when MuJoCo's state diverges."""
'''

SITE = {
    "mediapy.py": '"""Fake mediapy: the Evaluator imports it for videos, which these campaigns never ask for."""\n\n\n'
                  'def write_video(path, images, fps=30, **kwargs):\n'
                  '    raise RuntimeError("fixture: no videos")\n',
    "tqdm.py": '"""Fake tqdm: the Evaluator\'s progress bar, as the plain iterable."""\n\n\n'
               'def tqdm(iterable=None, **kwargs):\n    return iterable\n',
    "dm_control/__init__.py": "",
    "dm_control/composer.py": COMPOSER,
    "dm_control/rl/__init__.py": "",
    "dm_control/rl/control.py": PHYSICS_ERROR,
}

REGISTER = '''"""Fake VLABench utils/register.py: the registry load_env resolves robots and tasks by name in."""


class Register:
    def __init__(self):
        self.robots, self.tasks = {}, {}

    def add_robot(self, name):
        def add(cls):
            self.robots[name] = cls
            return cls
        return add

    def add_task(self, name):
        def add(cls):
            self.tasks[name] = cls
            return cls
        return add

    def load_robot(self, name):
        return self.robots[name]

    def load_task(self, name):
        return self.tasks[name]


register = Register()
'''

UTILS = '''"""Fake VLABench utils/utils.py: the functions the official loop calls, without SciPy, Open3D, OpenCV or sklearn.
euler_to_quaternion and find_key_by_value are the pinned file's own bodies; quaternion_to_euler is the pinned
scipy Rotation.from_quat(xyzw).as_euler("xyz") written out."""
import numpy as np


def euler_to_quaternion(roll, pitch, yaw):
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return (qw, qx, qy, qz)


def quaternion_matrix(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion_to_euler(quat, is_degree=False):
    m = quaternion_matrix(quat)
    angles = np.array([np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1.0, 1.0)),
                       np.arctan2(m[1, 0], m[0, 0])])
    return np.degrees(angles) if is_degree else angles


def find_key_by_value(dictionary, target_value):
    """
    Given a dictionary and the corresponding value, find the key that contains the target value
    """
    for key, value in dictionary.items():
        if isinstance(value, list) and target_value in value:
            return key
        elif not isinstance(value, list) and value == target_value:
            return key
    return target_value


def expand_mask(masks, kernel_size=3, iterations=1):
    return masks
'''

DEPTH2CLOUD = '''"""Fake VLABench utils/depth2cloud.py: the camera-matrix helpers dm_env.py calls; no point clouds."""
import numpy as np

from VLABench.utils.utils import quaternion_matrix


def rotMatList2NPRotMat(values):
    return np.asarray(values, dtype=np.float64).reshape(3, 3)


def quat2Mat(quat):
    return quaternion_matrix(quat)


def posRotMat2Mat(pos, rot):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rot, pos
    return matrix


class PointCloudGenerator:
    def __init__(self, physics, min_bound=None, max_bound=None, **kwargs):
        self.physics = physics

    def generate_pcd_from_rgbd(self, *args, **kwargs):
        raise RuntimeError("fixture: the evaluator asks for no point cloud (require_pcd=False)")
'''

ROBOTS = '''"""Fake VLABench robots: the Franka load_env builds from robot_config.json, its state in the fixture physics. Its
"IK" returns the target pose itself as the seven joint values (a pose the arm reaches exactly), and fails to converge,
as dm_control's solver prints, for a target farther than REACH from the shoulder."""
import sys

import numpy as np

from VLABench.utils.register import register

REACH = 1.2


class _Element:
    def __init__(self, kind, name):
        self.kind, self.name = kind, name


class _Model:
    def find(self, kind, name):
        return _Element(kind, name)


@register.add_robot("franka")
class Franka:
    def __init__(self, **kwargs):
        self.name = kwargs.get("name", "franka")
        self.position = np.asarray(kwargs["position"], dtype=np.float64)
        self.euler = list(kwargs["euler"])
        self.default_qpos = list(kwargs["default_qpos"])
        self.mjcf_model = _Model()

    def get_qpos(self, physics):
        return physics.arm.copy()

    def get_qvel(self, physics):
        return np.zeros(7)

    def get_qacc(self, physics):
        return np.zeros(7)

    def get_base_position(self, physics):
        return np.array(self.position)

    def get_end_effector_pos(self, physics=None):
        return physics.arm[:3].copy()

    def get_end_effector_quat(self, physics=None):
        return physics.arm[3:7].copy()

    def get_ee_open_state(self, physics=None):
        return bool(physics.fingers[0] < 0.035 and physics.fingers[1] < 0.035)  # upstream: True when closed

    def get_ee_state(self, physics):
        pos = np.array(self.get_end_effector_pos(physics))
        quat = np.array(self.get_end_effector_quat(physics))
        open = np.array(self.get_ee_open_state(physics)).astype(np.float32).reshape((1,))
        return np.concatenate([pos, quat, open])

    def get_qpos_from_ee_pos(self, physics, pos, quat=None, inplace=False, **kwargs):
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        quat = np.asarray(quat if quat is not None else physics.arm[3:7], dtype=np.float64).reshape(4)
        shoulder = self.position + np.array([0.0, 0.0, 0.333])
        success = bool(np.linalg.norm(pos - shoulder) <= REACH)
        if not success:
            print("Failed to converge after 99 steps: err_norm=0.5", file=sys.stderr, flush=True)
        return success, np.concatenate([pos, quat / np.linalg.norm(quat)])
'''

TASK_MODULE = '''"""Fake VLABench tasks/dm_task.py: the scene of one frozen track episode, its seeded texture draw, a small physics
with four cameras, success after SUCCESS_AFTER agent steps, and scheduled failures (PhysicsError in a step, a renderer
error, the intention score's KeyError)."""
import random

import numpy as np

from dm_control.rl.control import PhysicsError
from VLABench.configs import name2config
from VLABench.utils.register import register

SUCCESS_AFTER = {success_after!r}
PHYSICS_ERROR_AT = {physics_error_at!r}
RENDER_FAIL_AT = {render_fail_at!r}
INTENTION_KEYERROR = {intention_keyerror!r}
SETTLE = {settle!r}
START = np.array([0.0, 0.05, 1.25, 0.0, 1.0, 0.0, 0.0])  # end-effector site pose: above the table, pointing down


class _Binding:
    def __init__(self, physics, element):
        self._physics, self._element = physics, element

    @property
    def qpos(self):
        name = self._element.name
        if name.startswith("finger_joint"):
            return np.array([self._physics.fingers[int(name[-1]) - 1]])
        return np.array([self._physics.arm[int(name[-1]) - 1]])


class _Namespace:
    pass


class Physics:
    def __init__(self, task):
        self.task = task
        self.steps = 0
        self.arm, self.fingers = START.copy(), np.array([0.04, 0.04])
        objects = max(1, len(task.components))
        self.model, self.data = _Namespace(), _Namespace()
        self.model.ncam = 4
        self.model.cam_fovy = np.full(4, 45.0)
        self.model.cam_mat0 = np.tile(np.eye(3).reshape(-1), (4, 1))
        self.model.geom_matid = np.arange(objects, dtype=np.int32)
        self.model.geom_rgba = np.ones((objects, 4), dtype=np.float32)
        self.model.mat_texid = np.arange(objects, dtype=np.int32)
        self.model.mat_rgba = np.ones((objects, 4), dtype=np.float32)
        self.model.geom_size = np.full((objects, 3), 0.05)
        self.data.cam_xpos = np.zeros((4, 3))
        self.data.qvel = np.zeros(9)
        self.data.ctrl = np.zeros(9)
        self.data.qpos = np.zeros(9 + 3 * objects)

    @property
    def agent_steps(self):
        return self.steps - SETTLE

    def bind(self, element):
        return _Binding(self, element)

    def render(self, camera_id=-1, height=480, width=480, depth=False, segmentation=False, **kwargs):
        if RENDER_FAIL_AT is not None and self.agent_steps == RENDER_FAIL_AT:
            raise RuntimeError("fixture EGL error: eglMakeCurrent failed (EGL_BAD_ACCESS)")
        if depth:
            return np.full((6, 8), 1.0 + camera_id, dtype=np.float32)
        if segmentation:
            return np.full((6, 8, 2), camera_id, dtype=np.int32)
        base = (np.arange(6 * 8 * 3).reshape(6, 8, 3) + 40 * camera_id + int(1000 * self.arm[0])
                + int(100 * self.task.texture) + int(1000 * self.fingers[0]))
        return (base % 256).astype(np.uint8)

    def apply(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        self.arm = action[:7].copy()
        self.fingers = action[7:9].copy()
        self.data.ctrl = action.copy()
        self.data.qpos[:9] = action
        self.steps += 1


class _Geom:
    pass


class _Arena:
    def __init__(self):
        self.mjcf_model = _Namespace()
        self.mjcf_model.option = _Namespace()
        self.mjcf_model.option.flag = _Namespace()
        self.mjcf_model.option.flag.gravity = "enable"
        self._geoms = [_Geom(), _Geom()]
        self.mjcf_model.find_all = lambda kind: list(self._geoms)


class FixtureTask:
    def __init__(self, name, robot, episode_config=None, random_init=False, **kwargs):
        self.name, self.robot, self.config = name, robot, episode_config or {{}}
        self.components = (self.config.get("task") or {{}}).get("components") or []
        self.random_init = random_init
        self._arena = _Arena()
        self.entities = {{}}
        self.task_observables = {{}}
        self.texture = 0.0
        self.closed = False

    def make_physics(self):
        return Physics(self)

    def initialize_episode(self, physics, random_state):
        physics.steps = 0
        physics.arm, physics.fingers = START.copy(), np.array(self.robot.default_qpos[7:9], dtype=np.float64)
        # A track episode's texture randomness draws from Python's random (VLABench's entities do): the case seed
        # decides it, so both conditions of a case start from the same scene.
        randomness = [component.get("randomness") or {{}} for component in self.components]
        self.texture = random.random() if any(item.get("texture") for item in randomness) else 0.0
        physics.model.geom_rgba[:, 0] = self.texture
        for index, component in enumerate(self.components):
            physics.data.qpos[9 + 3 * index:12 + 3 * index] = component.get("position", [0.0, 0.0, 0.0])
        physics.data.qpos[:7] = physics.arm

    def before_step(self, physics, action, random_state):
        physics.apply(action)
        if PHYSICS_ERROR_AT is not None and physics.agent_steps == PHYSICS_ERROR_AT:
            raise PhysicsError("Physics state is invalid. Warning(s) raised: mjWARN_BADQACC")

    def after_step(self, physics, random_state):
        pass

    def should_terminate_episode(self, physics):
        return SUCCESS_AFTER is not None and physics.agent_steps >= SUCCESS_AFTER

    def get_instruction(self):
        return self.config.get("instruction") or f"Fixture instruction for {{self.name}}."

    def get_intention_score(self, physics, threshold=0.5, discrete=True):
        if INTENTION_KEYERROR:
            raise KeyError("fixture_target")
        return 1.0 if physics.agent_steps > 0 else 0.0

    def get_task_progress(self, physics):
        if SUCCESS_AFTER is None:
            return 0.25
        return min(1.0, physics.agent_steps / SUCCESS_AFTER)


for _names in name2config.values():
    for _name in (_names if isinstance(_names, list) else [_names]):
        register.add_task(_name)(FixtureTask)
'''

OVERLAYS = {
    "VLABench/utils/register.py": REGISTER,
    "VLABench/utils/utils.py": UTILS,
    "VLABench/utils/depth2cloud.py": DEPTH2CLOUD,
    "VLABench/robots/__init__.py": ROBOTS,
    "VLABench/tasks/__init__.py": "from VLABench.tasks import dm_task  # noqa: F401  (registers the fixture tasks)\n",
    "VLABench/evaluation/__init__.py": "from VLABench.evaluation.evaluator import *  # noqa: F401,F403\n",
    "VLABench/evaluation/evaluator/__init__.py": "from VLABench.evaluation.evaluator.base import Evaluator  # noqa\n",
}

FAKE_SERVER = '''"""Fake openwam.deploy.server: the real module's main / build_server_from_config / PolicyServer.run and
WebSocket protocol, with a deterministic stand-in for the model. It loads no weights. Like the released sync executor
it generates a whole chunk (CHUNK_ROWS EEF10 rows) from the observation it holds when its buffer is empty and answers
each obs with the next row; reset empties the buffer. As in the real module, the engine is built once and each
PolicyServer(engine, cfg) keeps its own buffer, so a shared service (oeh_eval.shared_openwam's official flavor) can
serve several sessions from it."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import yaml

CHUNK = CHUNK_ROWS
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
    """The stand-in model: a chunk of CHUNK EEF10 rows from one observation."""

    def __init__(self):
        self.generations = 0

    def generate(self, obs):
        # EEF10 [xyz (robot base frame), rot6d, grip]: move +1 cm in x per row from the observed state; the gripper
        # command (1 = open) alternates. A function of the images too, so a changed view changes the chunk.
        state = list(obs["state"])
        image = hashlib.sha256(json.dumps([obs.get("images"), obs.get("prompt")], sort_keys=True).encode()).digest()
        rows = []
        for index in range(CHUNK):
            row = list(state)
            row[0] += 0.01 * (index + 1) + image[0] * 1e-6
            row[9] = 0.0 if index % 2 else 1.0
            rows.append(row)
        self.generations += 1
        return rows


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg = engine, cfg
        self.buffer, self.count = [], 0
        events = os.environ.get("OEH_EVAL_EVENTS")
        self.wire = Path(events).parent / "fake-server-wire.jsonl" if events else None

    def _log(self, message):
        if self.wire is not None:
            body = json.dumps(message, sort_keys=True).encode()
            with self.wire.open("a") as stream:
                stream.write(json.dumps({"type": message.get("type"), "sha256": hashlib.sha256(body).hexdigest()})
                             + "\\n")

    def predict(self, obs):
        if not self.buffer:
            self.buffer = self.engine.generate(obs)
        self.count += 1
        return {"action": self.buffer.pop(0), "step": self.count, "latency_ms": 0.0}

    def reset(self):
        self.buffer, self.count = [], 0

    def _init_policy(self):
        self.reset()

    def _ckpt_contract(self):
        return {"representation": "eef"}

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


def track_episodes(task: str, count: int = EPISODES, randomness: dict | None = None) -> list[dict]:
    """Synthetic frozen episodes in the shape of the pinned track files: the scene's components, one of them with
    texture randomness (the only kind a track episode may ask for besides scale); `randomness` adds a block to the
    target."""
    target = {"randomness": randomness} if randomness else {}
    return [{"task": {"components": [
        {"name": "table", "xml_path": "obj/meshes/table/table.xml", "class": "Table", "position": [0.0, 0.0, 0.0],
         "randomness": {"texture": True}},
        {"name": f"{task}_target", "class": "Fixture", "position": [0.1 * index - 0.1, 0.05 * index, 0.78],
         **target}]},
        "instruction": f"Fixture {task} episode {index}: pick the target."} for index in range(count)]


def git_commit(root: Path) -> str:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def env_prefix(path: Path, python: str, site: Path | None = None) -> Path:
    (path / "bin").mkdir(parents=True)
    wrapper = path / "bin/python"
    extra = f'PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{site}" ' if site else ""
    wrapper.write_text(f'#!/bin/sh\n{extra}exec "{python}" "$@"\n')
    wrapper.chmod(0o755)
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Host:
    base: Path
    vlabench: Path
    openwam: Path
    checkpoint: Path
    openwam_env: Path
    vlabench_env: Path
    commit: str
    panel: Path
    assets: Path
    site: Path

    @property
    def package(self) -> Path:
        return self.vlabench / "VLABench"

    @property
    def client_dir(self) -> Path:
        return self.openwam / "benchmarks/vlabench"

    def case(self, task: str = TASK, episode: int = EPISODE, track: str = TRACK) -> dict:
        panel = json.loads(self.panel.read_text())
        return next(case for case in panel["benchmarks"]["vlabench"]["cases"]
                    if (case["track"], case["task_name"], case["episode"]) == (track, task, episode))


def build(base: Path, *, success_after: int | None = 3, physics_error_at: int | None = None,
          render_fail_at: int | None = None, intention_keyerror: bool = False, step_limit: int | None = None,
          chunk: int = 4, tasks: tuple[str, ...] = (TASK,), reach: float = 1.2,
          randomness: dict | None = None) -> Host:
    """`step_limit` sets this host's task_config.json evaluation.max_episode_length for the task's series (the
    pinned file has none for select_toy, so the Evaluator's default 200 applies); `chunk` is the fake server's rows per
    generation; `reach` is the fake IK's reach about the shoulder (0 makes every solve fail to converge);
    `randomness` adds a randomness block to every episode's target."""
    from oeh_eval.vlabench import name2config
    from oeh_eval.vlabench_client import episode_sha256, step_limit as native_step_limit
    base = Path(base).resolve()  # campaign paths are resolved; macOS tmp dirs live behind /private
    vlabench, openwam, site = base / "VLABench", base / "OpenWAM", base / "site"
    shutil.copytree(FIXTURES / "VLABench", vlabench)
    shutil.copytree(FIXTURES / "OpenWAM", openwam)
    package = vlabench / "VLABench"
    files = dict(OVERLAYS)
    files["VLABench/robots/__init__.py"] = ROBOTS.replace("REACH = 1.2", f"REACH = {reach!r}")
    files["VLABench/tasks/dm_task.py"] = TASK_MODULE.format(
        success_after=success_after, physics_error_at=physics_error_at, render_fail_at=render_fail_at,
        intention_keyerror=intention_keyerror, settle=SETTLE)
    for name, text in files.items():
        (vlabench / name).parent.mkdir(parents=True, exist_ok=True)
        (vlabench / name).write_text(text)
    mapping = name2config(package / "configs/__init__.py")
    if step_limit is not None:
        configs = json.loads((package / "configs/task_config.json").read_text())
        for task in tasks:
            series = next((key for key, value in mapping.items() if isinstance(value, list) and task in value), task)
            configs.setdefault(series, {}).setdefault("evaluation", {})["max_episode_length"] = step_limit
        (package / "configs/task_config.json").write_text(json.dumps(configs, indent=4))
    tracks = package / "configs/evaluation/tracks"
    tracks.mkdir(parents=True)
    (tracks / f"{TRACK}.json").write_text(json.dumps({task: track_episodes(task, randomness=randomness)
                                                      for task in tasks}, indent=1))
    (vlabench / ".gitignore").write_text("__pycache__/\n*.egg-info/\n")
    commit = git_commit(vlabench)
    for name, text in {"openwam/__init__.py": "", "openwam/deploy/__init__.py": "",
                       "openwam/deploy/server.py": FAKE_SERVER.replace("CHUNK_ROWS", str(chunk))}.items():
        (openwam / name).parent.mkdir(parents=True, exist_ok=True)
        (openwam / name).write_text(text)
    for name, text in SITE.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text)
    checkpoint = base / "checkpoints/OpenWAM-Alpha-Sim-VLABench"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.yaml").write_text("fixture: not a training config\ndataloader:\n  num_frames: 33\n")
    (checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer, not statistics")
    (checkpoint / WEIGHTS).write_bytes(b"fixture weights, not a model")
    configs = json.loads((package / "configs/task_config.json").read_text())
    track_file = tracks / f"{TRACK}.json"
    episodes = json.loads(track_file.read_text())
    cases = []
    for task in tasks:
        for episode in range(len(episodes[task])):
            cases.append({"case_id": f"t1__{task}__e{episode}", "role": "pilot", "domain": TRACK, "track": TRACK,
                          "task_name": task, "primitive": task, "episode": episode, "n_episodes": 1,
                          "native_step_limit": native_step_limit(configs, mapping, task),
                          "track_episodes": len(episodes[task]), "track_sha256": sha(track_file),
                          "episode_config_sha256": episode_sha256(episodes[task][episode])})
    panel = base / "task-panel.json"
    panel.write_text(json.dumps({"schema": "oeh.eval.task_panel.v1", "panel_id": "vlabench_fixture",
                                 "benchmarks": {"vlabench": {"status": "frozen", "cases": cases}}}, indent=1))
    assets = base / "vlabench-asset-fingerprint.json"
    assets.write_text(json.dumps([{"root": str(package / "assets"), "files": 1, "tree_sha256": "fixture"}]))
    python = os.environ.get("OEH_TEST_VLABENCH_PYTHON") or sys.executable
    return Host(base, vlabench, openwam, checkpoint, env_prefix(base / "envs/openwam", sys.executable),
                env_prefix(base / "envs/vlabench", python, site), commit, panel, assets, site)


def weight_set(host: Host) -> str:
    return hashlib.sha256(sha(host.checkpoint / WEIGHTS).encode()).hexdigest()


def condition(host: Host, kind: str, *, policy_config: Path | None = None) -> dict:
    row = {
        "display_name": {"openwam_direct": "OpenWAM direct (official VLABench loop)",
                         "oeh": "OpenWAM reviewed through OEH (review mode)"}[kind],
        "policy": {"kind": kind, "dir": str(host.client_dir), "env": str(host.openwam_env),
                   "checkpoint_name": "OpenWAM-Alpha-Sim-VLABench", "checkpoint_dir": str(host.checkpoint),
                   "eval_env": str(host.vlabench_env)},
        "model": {"model_id": "OpenWAM-Alpha-Sim-VLABench (fixture bytes)", "checkpoint_sha256": weight_set(host),
                  "normalization_sha256": sha(host.checkpoint / "normalization_stats.npy")},
        "inputs": {"permitted_observations": ["vision", "state", "instruction"], "action_type": "ee",
                   "action_fields": list(FIELDS3), "embodiment": "single_arm_ee",
                   "action_limits": {"native_action": "vlabench_ee", "finite": True, "parity_atol": 1e-6}},
        "budgets": {"max_chunk_steps": 1, "wall_seconds": 180, "server_ready_seconds": 60},
        "compute": {"concurrency": 1, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture",
                    "env_gpu_model": "fixture", "driver_version": "fixture", "simulator_version": "fixture",
                    "policy_env_identity": "fixture", "sim_env_identity": "fixture"},
        "configuration": {},
        "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"],
    }
    if kind == "oeh":
        cfg = json.loads(Path(policy_config).read_text())
        row["policy"]["endpoint"] = "ws://127.0.0.1:<per-attempt port> (oeh_eval.vlabench_launch)"
        row["configuration"] = {"policy_config": str(policy_config), "configuration_ref": sha(policy_config)}
        row["evidence_requirements"] += ["executed_actions", "oeh_admission", "oeh_receipt"]
        row["model"].update(teacher_model_id=cfg["review"]["teacher"]["model"], teacher_provider="fixture teacher",
                            teacher_inputs=["forward", "wrist", "right", "ee_state"],
                            usage_source="fixture Responses API usage")
    return row


def campaign(host: Host, conditions: dict, path: Path, *, case: dict | None = None, comparisons: list | None = None,
             settings: dict | None = None, panel_edit=None) -> Path:
    panel = json.loads(host.panel.read_text())
    case = copy.deepcopy(case or host.case())
    if panel_edit is not None:
        panel_edit(next(item for item in panel["benchmarks"]["vlabench"]["cases"]
                        if item["case_id"] == case["case_id"]))
        case = next(item for item in panel["benchmarks"]["vlabench"]["cases"] if item["case_id"] == case["case_id"])
    panel_path = path.with_name(path.stem + "-panel.json")
    panel_path.write_text(json.dumps(panel))
    config = {"schema": "oeh.eval.campaign.v3", "adapter": "vlabench", "split": "development",
              "benchmark_root": str(host.vlabench), "openwam_root": str(host.openwam), "seeds": [case["episode"]],
              "benchmark_settings": {"track": case["track"], "task_name": case["task_name"],
                                     "episode": case["episode"], "source_commit": host.commit,
                                     "native_step_limit": case["native_step_limit"],
                                     "track_episodes": case["track_episodes"], "track_sha256": case["track_sha256"],
                                     "episode_config_sha256": case["episode_config_sha256"], "n_episodes": 1,
                                     "client_prefix": [], **(settings or {})},
              "assets": {str(host.assets): sha(host.assets)}, "conditions": conditions,
              "comparisons": comparisons or [],
              "task_panel": {"path": str(panel_path), "sha256": sha(panel_path), "case_id": case["case_id"]}}
    path.write_text(json.dumps(config, indent=2))
    return path


def oeh_config(host: Host, output: Path, *, kernel: str, teacher_url: str, key_file: Path, chunk: int = 4,
               case: dict | None = None, **review) -> Path:
    """Freeze the repository's VLABench review template against the fixture host with the real freeze, with a
    Responses API teacher at `teacher_url` (the tests' fake). The config is labelled synthetic (the fixture checkout is
    not the upstream commit). The review workspace is derived by `oeh_policy.vlabench_bounds` from the vendored pinned
    VLABench files in `fixtures/vlabench` (this host's robots, envs and tasks modules are fakes)."""
    from unittest.mock import patch
    from oeh_policy import vlabench_bounds
    from oeh_policy.vlabench_freeze import freeze
    case = case or host.case()
    template = json.loads((REPOSITORY / "python/oeh-policy/examples/vlabench-review.template.json").read_text())
    template.update(data_kind="synthetic", repository=str(REPOSITORY), kernel=kernel,
                    output=str(output.parent / f"{output.stem}-runtime"), model_id="synthetic-openwam-fixture",
                    native_step_limit=case["native_step_limit"], max_chunk_steps=chunk, wall_seconds=180,
                    decision_seconds=5, identity_paths=[])
    template["review"] = {"call_seconds": 20, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
                          "task": case["task_name"], "control_hz": 10.0,
                          "teacher": {"model": "synthetic-teacher", "reasoning_effort": "high",
                                      "api_key_file": str(key_file), "base_url": teacher_url,
                                      "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                                      "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
                          **review}
    template["vlabench"].update(
        root=str(host.vlabench), openwam_root=str(host.openwam),
        official_client_path=str(host.client_dir / "openwam2vlabench_interface.py"),
        single_eval_path=str(host.client_dir / "single_eval.py"),
        checkpoint_file=str(host.checkpoint / WEIGHTS),
        normalization_file=str(host.checkpoint / "normalization_stats.npy"),
        expected_checkpoint_sha256=sha(host.checkpoint / WEIGHTS),
        expected_normalization_sha256=sha(host.checkpoint / "normalization_stats.npy"),
        track=case["track"], task_name=case["task_name"], episode=case["episode"])
    source = output.with_name(output.stem + ".template.json")
    source.write_text(json.dumps(template))
    derive = vlabench_bounds.derive_bounds
    with patch.object(vlabench_bounds, "derive_bounds",
                      lambda root, task, **kwargs: derive(FIXTURES / "VLABench", task, **kwargs)):
        freeze(source, output)
    return output
