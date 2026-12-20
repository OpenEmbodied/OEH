"""A RoboTwin campaign host in a temporary directory: pinned sources, fakes for everything else.

The pinned `script/eval_policy.py`, task configs, OpenWAM wrapper, client and its utilities and the
aloha-agilex embodiment config are the vendored upstream copies in `fixtures/robotwin` (see its
README). Faked here: the `envs` package the loop imports (a task environment with RoboTwin's
step-limit, take_action and success bookkeeping, no SAPIEN), the episode instruction generator, the
OpenWAM `openwam.deploy.server` module (same entry points and wire protocol, a deterministic
stand-in for the model) and the conda env prefixes. Nothing here is a benchmark result.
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

FIXTURES = Path(__file__).resolve().parent / "fixtures/robotwin"
REPOSITORY = Path(__file__).resolve().parents[3]
PANEL = Path(__file__).resolve().parents[1] / "examples/task-panel.json"
CASE = "stack_bowls_two__demo_clean__s0"
TASK = "stack_bowls_two"
CAMERA = {"head_camera_type": "D435", "wrist_camera_type": "D435", "collect_head_camera": True,
          "collect_wrist_camera": True, "head": {"fovy": 37, "w": 320, "h": 240},
          "wrist": {"fovy": 37, "w": 320, "h": 240}}
EE16 = ["left_xyz", "left_quat_wxyz", "left_gripper", "right_xyz", "right_quat_wxyz", "right_gripper"]
PILOT = {"case_id": CASE, "role": "pilot", "domain": "demo_clean", "task_name": TASK, "task_config": "demo_clean",
         "seed": 0, "native_seed_start": 100000, "test_num": 1, "native_step_limit": 900, "instruction_type": "unseen"}


def fixture_panel() -> dict:
    """A frozen panel covering the four benchmarks, independent of the repository's panel selection."""
    benchmarks = {name: {"status": "frozen", "cases": [{"case_id": f"{name}__fixture"}]}
                  for name in ("robodojo", "libero", "libero_plus")}
    benchmarks["robotwin"] = {"status": "frozen", "cases": [dict(PILOT)]}
    return {"schema": "oeh.eval.task_panel.v1", "benchmarks": benchmarks}

GLOBAL_CONFIGS = '''import os

ROOT_PATH = os.path.abspath(__file__)
ROOT_PATH = ROOT_PATH[:ROOT_PATH.rfind("/")]
ROOT_PATH = ROOT_PATH[:ROOT_PATH.rfind("/") + 1]
ASSETS_PATH = os.path.join(ROOT_PATH, "assets/")
CONFIGS_PATH = os.path.join(ROOT_PATH, "task_config/")
'''

BASE_TASK = '''"""Fake RoboTwin Base_Task: what script/eval_policy.py calls, with RoboTwin's bookkeeping, no SAPIEN."""
import os
import time

import numpy as np
import yaml

from ._GLOBAL_CONFIGS import CONFIGS_PATH
from .utils.create_actor import UnStableError


class _Pose:
    def __init__(self, p, q):
        self.p, self.q = p, q


class _Actor:
    def __init__(self, name, p):
        self.name, self.pose = name, _Pose(p, [1.0, 0.0, 0.0, 0.0])

    def get_name(self):
        return self.name

    def get_pose(self):
        return self.pose


class _Scene:
    def __init__(self, seed):
        self.actors = [_Actor("bowl1", [0.1 + (seed % 7) / 100, -0.05, 0.76]), _Actor("bowl2", [-0.1, 0.05, 0.76])]

    def get_all_actors(self):
        return self.actors


class _Robot:
    def __init__(self, env):
        self.env = env

    def get_left_gripper_val(self):
        return float(self.env.grip[0])

    def get_right_gripper_val(self):
        return float(self.env.grip[1])


class Base_Task:
    SUCCESS_AFTER = 3
    UNSTABLE_SEEDS = ()
    STEP_LIMIT = None  # a task env that ignores _eval_step_limit.yml
    STEP_SECONDS = 0.0  # simulated physics time per native step
    get_obs_calls = 0

    def __init__(self):
        pass

    def _init_task_env_(self, **kwags):
        seed = kwags.get("seed", 0)
        np.random.seed(seed)
        self.task_name = kwags.get("task_name")
        self.eval_mode = kwags.get("eval_mode", False)
        self.render_freq = kwags.get("render_freq", 10)
        self.take_action_cnt = 0
        self.eval_success = False
        self.plan_success = True
        self.expert_played = False
        self.eval_video_path = None  # the fake writes no video
        self.step_lim = None
        self.instruction = None
        if seed in self.UNSTABLE_SEEDS:
            raise UnStableError(f"Objects is unstable in seed({seed}), unstable objects: bowl1")
        self.left = np.array([-0.3 + (seed % 100) / 1000, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0])
        self.right = np.array([0.3, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0])
        self.grip = [1.0, 1.0]
        self.scene = _Scene(seed)
        self.robot = _Robot(self)
        if self.eval_mode:
            with open(os.path.join(CONFIGS_PATH, "_eval_step_limit.yml"), "r") as f:
                try:
                    data = yaml.safe_load(f)
                    self.step_lim = data[self.task_name]
                except Exception:
                    print(f"{self.task_name} not in step limit file, set to 1000")
                    self.step_lim = 1000
        if self.STEP_LIMIT is not None:
            self.step_lim = self.STEP_LIMIT
        self.info = {"info": {"{A}": "the red bowl", "{B}": "the blue bowl"}}

    def play_once(self):
        self.expert_played = True
        return self.info

    def check_success(self):
        if self.expert_played:
            return True
        return self.SUCCESS_AFTER is not None and self.take_action_cnt >= self.SUCCESS_AFTER

    def close_env(self, clear_cache=False):
        pass

    def set_instruction(self, instruction=None):
        self.instruction = instruction

    def get_instruction(self, instruction=None):
        return self.instruction

    def get_arm_pose(self, arm_tag):
        return (self.left if arm_tag == "left" else self.right).tolist()

    def get_obs(self):
        type(self).get_obs_calls += 1
        light = int(np.random.randint(0, 5))  # like RoboTwin's random lighting, every render draws from np.random
        image = lambda offset: ((np.arange(8 * 10 * 3).reshape(8, 10, 3) + offset + light
                                 + 3 * self.take_action_cnt + int(1000 * self.left[0])) % 256).astype(np.uint8)
        observation = {name: {"rgb": image(index * 50), "depth": np.zeros((8, 10)), "intrinsic_cv": np.eye(3)}
                       for index, name in enumerate(("head_camera", "left_camera", "right_camera", "front_camera"))}
        return {"observation": observation, "pointcloud": [],
                "joint_action": {"vector": np.zeros(14)},
                # a canary: nothing but the released client's fields may reach a policy, its record or a prompt
                "evaluator_only": {"layout_id": "EVALUATOR_ONLY_LAYOUT", "success": bool(self.eval_success)},
                "endpose": {"left_endpose": self.left.tolist(), "left_gripper": float(self.grip[0]),
                            "right_endpose": self.right.tolist(), "right_gripper": float(self.grip[1])}}

    def take_action(self, action, action_type="qpos"):
        if self.take_action_cnt == self.step_lim or self.eval_success:
            return
        self.take_action_cnt += 1
        print(f"step: \\033[92m{self.take_action_cnt} / {self.step_lim}\\033[0m", end="\\r")
        time.sleep(self.STEP_SECONDS)
        values = np.asarray(action, dtype=np.float64)
        if action_type == "ee":
            self.left, self.right = values[0:7].copy(), values[8:15].copy()
            self.grip = [float(values[7]), float(values[15])]
        if self.check_success():
            self.eval_success = True
'''

TASK_MODULE = '''from ._base_task import Base_Task


class {task}(Base_Task):
    SUCCESS_AFTER = {success_after!r}
    UNSTABLE_SEEDS = {unstable!r}
    STEP_LIMIT = {step_limit!r}
    STEP_SECONDS = {step_seconds!r}

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)
'''

INSTRUCTIONS = '''"""Fake description/utils/generate_episode_instructions.py with the real function's max_descriptions cycling."""


def generate_episode_descriptions(task_name, episodes, max_descriptions=1000000):
    seen = ["Stack {A} on {B}.", "Put {A} onto {B}."]
    unseen = ["Place {A} on top of {B}."]
    result = []
    for index, episode in enumerate(episodes):
        def fill(templates):
            values = []
            while len(values) < max_descriptions:
                for template in templates:
                    if len(values) >= max_descriptions:
                        break
                    text = template
                    for key, value in episode.items():
                        text = text.replace(key, value)
                    values.append(text)
            return values
        result.append({"episode_index": index, "seen": fill(seen), "unseen": fill(unseen)})
    return result
'''

FAKE_SERVER = '''"""Fake openwam.deploy.server: the real module's main / build_server_from_config / PolicyServer.run and
WebSocket protocol, with a deterministic stand-in for the model. It loads no weights."""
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


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg = engine, cfg
        self.count = 0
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
        # EEF20 [l_xyz, l_rot6d, l_grip, r_xyz, r_rot6d, r_grip]: move both arms a little, depending on the images.
        state = list(obs["state"])
        image = hashlib.sha256(json.dumps(obs["images"], sort_keys=True).encode()).digest()[0] / 255.0
        action = list(state)
        action[0] += 0.01 + image * 1e-3
        action[10] -= 0.01
        action[9] = 0.0 if self.count % 2 else 1.0
        self.count += 1
        return {"action": action, "step": self.count, "latency_ms": 0.0}

    def reset(self):
        self.count = 0

    def _init_policy(self):
        pass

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
                    await websocket.send(json.dumps({"type": "pong", "representation": "eef"}))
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
    return PolicyServer(engine=merged["loaded_checkpoint"], cfg=merged)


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


def env_prefix(path: Path, python: str) -> Path:
    (path / "bin").mkdir(parents=True)
    wrapper = path / "bin/python"
    wrapper.write_text(f'#!/bin/sh\nexec "{python}" "$@"\n')
    wrapper.chmod(0o755)
    return path


@dataclass
class Host:
    base: Path
    robotwin: Path
    openwam: Path
    checkpoint: Path
    openwam_env: Path
    robotwin_env: Path
    commit: str
    panel: Path
    assets: Path

    @property
    def client_dir(self) -> Path:
        return self.openwam / "benchmarks/robotwin"


def build(base: Path, *, success_after: int | None = 3, unstable: tuple[int, ...] = (),
          step_limit: int | None = None, eval_step_limits: dict[str, int] | None = None,
          step_seconds: float = 0.0, client_python: str | None = None) -> Host:
    """`step_limit` makes the fake env ignore `_eval_step_limit.yml`; `eval_step_limits` edits this host's copy."""
    base = Path(base).resolve()  # campaign paths are resolved; macOS tmp dirs live behind /private
    robotwin, openwam = base / "RoboTwin", base / "OpenWAM"
    shutil.copytree(FIXTURES / "RoboTwin", robotwin)
    shutil.copytree(FIXTURES / "OpenWAM", openwam)
    limits = robotwin / "task_config/_eval_step_limit.yml"
    for task, value in (eval_step_limits or {}).items():
        limits.write_text(re.sub(rf"(?m)^{task}: \d+$", f"{task}: {value}", limits.read_text()))
    files = {"envs/__init__.py": "from ._GLOBAL_CONFIGS import *\n", "envs/_GLOBAL_CONFIGS.py": GLOBAL_CONFIGS,
             "envs/utils/__init__.py": "", "envs/utils/create_actor.py": "class UnStableError(Exception):\n    pass\n",
             "envs/_base_task.py": BASE_TASK,
             f"envs/{TASK}.py": TASK_MODULE.format(task=TASK, success_after=success_after, unstable=tuple(unstable),
                                                   step_limit=step_limit, step_seconds=step_seconds),
             "description/utils/generate_episode_instructions.py": INSTRUCTIONS,
             ".gitignore": "eval_result/\n"}
    for name, text in files.items():
        (robotwin / name).parent.mkdir(parents=True, exist_ok=True)
        (robotwin / name).write_text(text)
    commit = git_commit(robotwin)
    for name, text in {"openwam/__init__.py": "", "openwam/deploy/__init__.py": "",
                       "openwam/deploy/server.py": FAKE_SERVER}.items():
        (openwam / name).parent.mkdir(parents=True, exist_ok=True)
        (openwam / name).write_text(text)
    checkpoint = base / "checkpoints/OpenWAM-Alpha-Sim-RoboTwin-Full"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.yaml").write_text("fixture: not a training config\n")
    (checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer, not statistics")
    (checkpoint / "checkpoint_step_118655.safetensors").write_bytes(b"fixture weights, not a model")
    panel = base / "task-panel.json"
    panel.write_text(json.dumps(fixture_panel()))
    assets = base / "robotwin-asset-fingerprint.json"
    assets.write_text(json.dumps([{"root": str(robotwin / "assets"), "files": 1, "tree_sha256": "fixture"}]))
    return Host(base, robotwin, openwam, checkpoint, env_prefix(base / "envs/openwam", sys.executable),
                env_prefix(base / "envs/robotwin", client_python or os.environ.get("OEH_TEST_ROBOTWIN_PYTHON")
                           or sys.executable), commit, panel, assets)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weight_set(host: Host) -> str:
    return hashlib.sha256(sha(host.checkpoint / "checkpoint_step_118655.safetensors").encode()).hexdigest()


def condition(host: Host, kind: str, *, policy_config: Path | None = None, gpt: bool = False,
              codex_home: Path | None = None) -> dict:
    row = {
        "display_name": {"openwam_direct": "OpenWAM-alpha direct", "oeh": "OpenWAM-alpha through OEH"}[kind],
        "policy": {"kind": kind, "dir": str(host.client_dir), "env": str(host.openwam_env),
                   "checkpoint_name": "OpenWAM-Alpha-Sim-RoboTwin-Full-04b96af",
                   "checkpoint_dir": str(host.checkpoint), "eval_env": str(host.robotwin_env)},
        "model": {"model_id": "OpenWAM-Alpha-Sim-RoboTwin-Full (fixture bytes)", "checkpoint_sha256": weight_set(host),
                  "normalization_sha256": sha(host.checkpoint / "normalization_stats.npy")},
        "inputs": {"permitted_observations": ["vision", "state", "instruction"], "action_type": "ee",
                   "action_fields": EE16, "action_limits": {"native_action": "ee16", "finite": True,
                                                            "parity_atol": 1e-6}},
        "budgets": {"max_chunk_steps": 1, "wall_seconds": 120, "server_ready_seconds": 60},
        "compute": {"concurrency": 1, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture",
                    "env_gpu_model": "fixture", "driver_version": "fixture", "simulator_version": "fixture",
                    "policy_env_identity": "fixture", "sim_env_identity": "fixture"},
        "configuration": {},
        "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"],
    }
    if kind == "oeh":
        row["policy"]["endpoint"] = "ws://127.0.0.1:<per-attempt port> (oeh_eval.robotwin_launch)"
        row["configuration"] = {"policy_config": str(policy_config)}
        row["evidence_requirements"] += ["executed_actions", "oeh_admission", "oeh_receipt"]
    if codex_home is not None:
        row["configuration"]["codex_home"] = str(codex_home)
    if gpt:
        row["model"].update(gpt_model_id="gpt-6-sol", gpt_provider="codex 0.155.1 (codex exec, reasoning high)",
                            gpt_inputs=["cam_head", "cam_left_wrist", "cam_right_wrist", "ee_state"],
                            usage_source="codex exec --json turn usage events", codex_weekly_quota_max_percent=85)
    return row


def campaign(host: Host, conditions: dict, path: Path, *, comparisons: list | None = None,
             settings: dict | None = None, panel_edit=None) -> Path:
    panel = json.loads(host.panel.read_text())
    if panel_edit is not None:
        panel_edit(next(case for case in panel["benchmarks"]["robotwin"]["cases"] if case["case_id"] == CASE))
    panel_path = path.with_name(path.stem + "-panel.json")
    panel_path.write_text(json.dumps(panel))
    case = next(case for case in panel["benchmarks"]["robotwin"]["cases"] if case["case_id"] == CASE)
    config = {"schema": "oeh.eval.campaign.v3", "adapter": "robotwin", "split": "development",
              "benchmark_root": str(host.robotwin), "openwam_root": str(host.openwam), "seeds": [case["seed"]],
              "benchmark_settings": {"task_name": case["task_name"], "task_config": case["task_config"],
                                     "instruction_type": case["instruction_type"], "source_commit": host.commit,
                                     "native_step_limit": case["native_step_limit"], "test_num": 1,
                                     "camera": copy.deepcopy(CAMERA), **(settings or {})},
              "assets": {str(host.assets): sha(host.assets)}, "conditions": conditions,
              "comparisons": comparisons or [],
              "task_panel": {"path": str(panel_path), "sha256": sha(panel_path), "case_id": CASE}}
    path.write_text(json.dumps(config, indent=2))
    return path


def oeh_config(host: Host, output: Path, *, kernel: str, mode: str = "fast", native_step_limit: int = 900,
               providers: Path | None = None, escalation: dict | None = None, **extra) -> Path:
    """Freeze the repository's RoboTwin fast or hybrid template against the fixture host with the real freeze.

    The config is labelled synthetic (the fixture checkout is not the upstream commit). A hybrid's workspace
    bounds are derived by `oeh_policy.robotwin_bounds` from the vendored pinned RoboTwin files in
    `fixtures/robotwin` (this host's `envs/_base_task.py` and `create_actor.py` are fakes without SAPIEN).
    """
    from unittest.mock import patch
    from oeh_policy import robotwin_bounds
    from oeh_policy.robotwin_freeze import freeze
    template = json.loads((REPOSITORY / f"python/oeh-policy/examples/robotwin-{mode}.template.json").read_text())
    template.update(data_kind="synthetic", repository=str(REPOSITORY), kernel=kernel,
                    output=str(output.parent / f"{output.stem}-runtime"), model_id="synthetic-openwam-fixture",
                    native_step_limit=native_step_limit, identity_paths=[], **extra)
    if mode == "hybrid":
        template["brain"]["providers"] = str(providers)
        template["escalation"].update(escalation or {})
    template["robotwin"].update(
        root=str(host.robotwin), openwam_root=str(host.openwam),
        official_client_path=str(host.client_dir / "openwam2robotwin_interface.py"),
        official_wrapper_path=str(host.client_dir / "eval_policy_wrapper.py"),
        checkpoint_file=str(host.checkpoint / "checkpoint_step_118655.safetensors"),
        normalization_file=str(host.checkpoint / "normalization_stats.npy"),
        expected_checkpoint_sha256=sha(host.checkpoint / "checkpoint_step_118655.safetensors"),
        expected_normalization_sha256=sha(host.checkpoint / "normalization_stats.npy"),
        task_name=TASK, task_config="demo_clean", instruction_type="unseen", seed=0)
    source = output.with_name(output.stem + ".template.json")
    source.write_text(json.dumps(template))
    derive = robotwin_bounds.derive_bounds
    with patch.object(robotwin_bounds, "derive_bounds",
                      lambda root, task, config, **kwargs: derive(FIXTURES / "RoboTwin", task, config, **kwargs)):
        freeze(source, output)
    return output
