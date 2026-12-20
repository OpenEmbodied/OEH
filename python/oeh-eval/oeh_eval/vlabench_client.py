"""VLABench client process for every condition: OpenWAM's pinned single_eval.py, which runs VLABench's Evaluator.

Conditions differ only in the agent VLABench's ``Evaluator`` is given: OpenWAM's released client object
(``OpenWAMVLABenchPolicy``, condition 1, ``python -m oeh_eval.vlabench_client``) or the OEH endpoint around that same
object (``oeh_policy.vlabench_entry``, the OEH conditions, ``python -m oeh_policy.vlabench_runner``). Like
``bash single_eval.sh <task> <track> 1 <port>``, this loads the pinned single_eval.py (its directory and the VLABench
checkout on PYTHONPATH, VLABENCH_ROOT, MUJOCO_GL and PYOPENGL_PLATFORM egl, set by ``oeh_eval.vlabench_launch``) and
calls its ``main()`` with the argv single_eval.sh passes. The evaluator hooks wrap function objects in the loaded
modules and edit no pinned file:

- single_eval's ``_resolve_episodes``: the track's episode list for the task narrowed to the case's one episode, so
  the Evaluator's episode 0 (``n_episodes`` 1) is it (single_eval.py:185, base.py:88); the class hooks below are
  installed here, after single_eval imported VLABench in its own order;
- single_eval's ``OpenWAMVLABenchPolicy``: the released object built with single_eval's own arguments, behind a
  recording proxy (the OEH conditions put the OEH endpoint between them);
- base.py's ``load_env``: Python's ``random`` and ``numpy.random`` seeded from the case before the scene is built (the
  scene draws textures and candidate positions from them; nothing upstream seeds them for a track episode); the
  environment's ``step``, ``get_observation`` and metric calls and its robot's ``get_qpos_from_ee_pos`` wrapped;
- ``Evaluator.evaluate`` and ``evaluate_single_episode``: the effective settings (``runtime-config-env.json``, refused
  on a difference from the campaign's), then the episode's outcome as ``native-episode.json``: completed, voided by
  the benchmark, or failed. The official ``evaluate`` swallows an exception inside an episode and leaves the episode out
  of its metrics (base.py:83-93); the record keeps where it happened. A simulator failure (scene build, reset, a
  ``PhysicsError`` in ``env.step``, the native metrics) is the benchmark voiding the episode; any other failure (the
  agent's ``predict``, inverse kinematics, the evaluator's own hooks) makes this process exit non-zero after the
  official loop has written its files. A failure inside ``get_observation`` (its camera renders through EGL) is also
  printed as ``RENDER_MARKER``, which the campaign reads as the device failing (infrastructure), not the arm.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Mapping, NoReturn

from . import runtime_config
from .record import atomic_json, encoded, sha_bytes, sha_file
from .vlabench_evidence import EvidenceLog, native_row, plain, project

NATIVE_EPISODE = "native-episode.json"
NATIVE_SCHEMA = "oeh.eval.vlabench_native_episode.v1"
SINGLE_EVAL_ENV = "OEH_EVAL_VLABENCH_SINGLE_EVAL"   # the pinned benchmarks/vlabench/single_eval.py
CASE_ENV = "OEH_EVAL_VLABENCH_CASE"                 # {"track", "task", "episode"} of the attempt's case
EVALUATOR_MODULES = ("vlabench_client.py", "vlabench_evidence.py", "runtime_config.py", "record.py")
# Randomness a track episode may ask for (VLABench cf588fe tasks/components entity.py and scene.py): texture and
# scale draw from Python's random, which the case seeds. "pos" and "quat" would draw from dm_control's per-environment
# RandomState, seeded from the OS; no pinned track episode asks for them, and one that did is refused.
ALLOWED_RANDOMNESS = frozenset({"texture", "scale"})
# Where an exception the official loop swallows counts as the benchmark voiding the episode (contracts.NATIVE_VOID):
# its own scene build, reset, physics and metrics. env_step only for dm_control's PhysicsError.
VOID_STAGES = ("load_env", "env_reset", "env_step", "native_metrics", "env_close")
FINGER_JOINTS = ("finger_joint1", "finger_joint2")  # robots/single_arm/franka.py get_ee_open_state reads these
# Printed when get_observation (dm_env.py:118-150: RGB, depth and segmentation renders of every camera through
# MuJoCo's EGL context) raises: the scenario's crash marker, so the campaign counts the attempt as infrastructure and
# reruns it.
RENDER_MARKER = "[oeh_eval.vlabench_client] VLABench renderer failed"


def refuse(reason: str, expected: Mapping[str, Any] | None = None) -> NoReturn:
    """Stop before the pinned loop starts; the campaign seals the attempt as preflight_failed."""
    runtime_config.report_vlabench_refusal(reason, expected or {})
    print(f"[oeh_eval.vlabench_client] refused to start: {reason}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def case_seed(track: str, task: str, episode: int) -> int:
    """The seed of a case's scene draws: the same in every condition, different for every case."""
    return int.from_bytes(hashlib.sha256(f"oeh-eval:vlabench:{track}:{task}:{episode}".encode()).digest()[:8], "big")


def episode_sha256(config: Any) -> str:
    """A track episode config's identity: its canonical JSON."""
    return sha_bytes(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def randomness_keys(config: Any) -> set[str]:
    """Every key of every ``randomness`` block in a track episode config."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key == "randomness" and isinstance(item, Mapping):
                    found.update(str(k) for k, v in item.items() if v is not None and v is not False)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(config)
    return found


def step_limit(task_configs: Mapping[str, Any], name2config: Mapping[str, Any], task: str) -> int:
    """The Evaluator's max_episode_length for a task, by base.py:72-75's own expression."""
    series = next((key for key, value in name2config.items()
                   if (isinstance(value, list) and task in value) or value == task), task)
    limit = 200
    if task_configs.get(series, None):
        if task_configs[series].get("evaluation", {}).get("max_episode_length", None):
            limit = task_configs[series]["evaluation"]["max_episode_length"]
    return limit


def load_single_eval(path: Path):
    spec = importlib.util.spec_from_file_location("oeh_eval_vlabench_single_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load OpenWAM's VLABench single_eval.py {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def physics_error(exc: BaseException) -> bool:
    """dm_control's PhysicsError (control.PhysicsError; composer raises it from step by default)."""
    return any(kind.__name__ == "PhysicsError" and kind.__module__.startswith("dm_control")
               for kind in type(exc).__mro__)


def _module_sha(name: str) -> tuple[str | None, str | None]:
    module = sys.modules.get(name)
    path = getattr(module, "__file__", None) if module is not None else None
    return (str(Path(path).resolve()), sha_file(Path(path))) if path else (None, None)


class EpisodeView:
    """What the OEH endpoint may know of the case: its identity, and the finger joints measured with the observation
    being predicted on (the same values the evaluator recorded)."""

    def __init__(self, episode: "Episode"):
        self._episode = episode
        self.track, self.task_name, self.episode = episode.track, episode.task, episode.episode_index

    def finger_qpos(self) -> list[float]:
        if self._episode.fingers is None:
            raise RuntimeError("no measured finger positions for this observation")
        return list(self._episode.fingers)


class RecordingAgent:
    """The agent the Evaluator is given: VLABench's duck type, delegating to the condition's agent, recording what it
    is given and what it returns."""

    def __init__(self, inner: Any, episode: "Episode"):
        self.inner = inner
        self.episode = episode

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def control_mode(self) -> str:
        return self.inner.control_mode

    def reset(self) -> Any:
        return self.episode.reset(self.inner)

    def predict(self, observation: Any, **kwargs: Any) -> Any:
        return self.episode.predict(self.inner, observation, kwargs)

    def close(self) -> Any:
        return self.inner.close()


class Episode:
    """Evaluator-side view of the one episode the pinned Evaluator runs (n_episodes 1)."""

    def __init__(self, log: EvidenceLog, *, direct: bool, expected: Mapping[str, Any] | None,
                 case: Mapping[str, Any], single_eval_path: Path,
                 make_policy: Callable[[Any, EpisodeView], Any] | None = None):
        self.log = log
        self.direct = direct
        self.expected = dict(expected or {})
        self.track, self.task, self.episode_index = case["track"], case["task"], case["episode"]
        self.seed = case_seed(self.track, self.task, self.episode_index)
        self.single_eval_path = Path(single_eval_path).resolve()
        self.make_policy = make_policy
        self.native_path = log.path.parent / NATIVE_EPISODE
        self.module: Any = None
        self.cfg: dict[str, Any] | None = None
        self.chosen: Any = None
        self.chosen_sha256: str | None = None
        self.episode_count: int | None = None
        self.client_kwargs: dict[str, Any] | None = None
        self.agent: RecordingAgent | None = None
        self.endpoint: Any = None
        self.evaluator: Any = None
        self.env: Any = None
        self.installed = False
        self.evaluations = 0
        self.resets = 0
        self.started = False
        self.active = False
        self.stage: str | None = None
        self.step_limit: int | None = None
        self.steps = 0
        self.settle_steps = 0
        self.predict_calls = 0
        self.ik_calls = 0
        self.ik_failures = 0
        self.ik_success: bool | None = None
        self.fingers: list[float] | None = None
        self.pending: tuple[Any, str] | None = None
        self.layout: str | None = None
        self.load_env_calls = 0
        self.intention: Any = None
        self.progress: Any = None
        self.mismatches: list[str] = []
        self.outcome: str | None = None

    # ---------------------------------------------------------------- hooks on single_eval
    def install(self, module: Any) -> None:
        self.module = module
        resolve = module._resolve_episodes

        def _resolve_episodes(cfg, vlabench_root):
            tasks, episode_config = resolve(cfg, vlabench_root)
            self.cfg = dict(cfg)
            self._install_vlabench()
            return self._narrow(tasks, episode_config)

        module._resolve_episodes = _resolve_episodes
        official = module.OpenWAMVLABenchPolicy

        def OpenWAMVLABenchPolicy(**kwargs):
            if self.agent is not None:
                raise RuntimeError("single_eval.py built a second policy client in one attempt")
            self.client_kwargs = dict(kwargs)
            client = official(**kwargs)
            inner = client if self.direct else self.make_policy(client, EpisodeView(self))
            self.endpoint = None if self.direct else inner
            self.agent = RecordingAgent(inner, self)
            return self.agent

        module.OpenWAMVLABenchPolicy = OpenWAMVLABenchPolicy

    def _narrow(self, tasks: Any, episode_config: Any) -> tuple[list[str], dict[str, list[Any]]]:
        """single_eval.py's resolution, checked against the case and cut to its one episode."""
        if list(tasks) != [self.task]:
            raise RuntimeError(f"single_eval resolved tasks {list(tasks)}, the case runs {self.task!r} alone")
        if self.cfg.get("eval_track") != self.track or not isinstance(episode_config, Mapping):
            raise RuntimeError(f"single_eval resolved no frozen episode list of {self.track}")
        episodes = episode_config.get(self.task)
        if not isinstance(episodes, list) or not 0 <= self.episode_index < len(episodes):
            raise RuntimeError(f"{self.track} lists no episode {self.episode_index} of {self.task}")
        self.chosen = episodes[self.episode_index]
        self.chosen_sha256 = episode_sha256(self.chosen)
        self.episode_count = len(episodes)
        unknown = randomness_keys(self.chosen) - ALLOWED_RANDOMNESS
        if unknown:
            raise RuntimeError(f"the track episode asks for randomness {sorted(unknown)}, which draws from dm_control's "
                               "unseeded per-environment state; the conditions would not share the scene")
        return [self.task], {self.task: [self.chosen]}

    def _install_vlabench(self) -> None:
        """Class and module hooks, installed once VLABench is imported (single_eval.py:178-183)."""
        if self.installed:
            raise RuntimeError("single_eval resolved its episodes twice")
        self.installed = True
        base = sys.modules["VLABench.evaluation.evaluator.base"]
        evaluator_class = base.Evaluator
        evaluate, single, load_env = evaluator_class.evaluate, evaluator_class.evaluate_single_episode, base.load_env

        def evaluate_hook(evaluator, agent):
            if self.evaluations:
                raise RuntimeError("one Evaluator.evaluate per attempt")
            self.evaluations += 1
            self.evaluator = evaluator
            runtime_config.report_vlabench_env(self.effective(evaluator, agent), self.expected)  # raises on a difference
            try:
                result = evaluate(evaluator, agent)
            except BaseException as exc:
                if self.outcome is None:  # base.py:78: the agent's reset runs outside the per-episode try
                    self._failed(exc, self.stage or "evaluate")
                raise
            if self.outcome is None:
                self._failed(RuntimeError("the Evaluator returned without running the episode"), "evaluate")
            if self.outcome == "error":
                raise RuntimeError(f"the native VLABench episode failed in {self.failure_stage}; the official loop "
                                   "left it out of its metrics (see native-episode.json)")
            return result

        def evaluate_single_episode(evaluator, agent, task_name, episode_id, episode_config, seed=42,
                                    max_episode_length=200, **kwargs):
            if self.started:
                raise RuntimeError("one native VLABench episode per attempt")
            self.started = True
            if task_name != self.task or episode_id != 0 or episode_config is not self.chosen:
                raise RuntimeError("the Evaluator's episode is not the case's narrowed track episode")
            self.step_limit = max_episode_length
            self.active = True
            try:
                info = single(evaluator, agent, task_name, episode_id, episode_config, seed=seed,
                              max_episode_length=max_episode_length, **kwargs)
            except BaseException as exc:
                self.active = False
                self._failed(exc, self.stage or "official_loop")
                raise
            self.active = False
            self._completed(info)
            return info

        def load_env_hook(task, *args, **kwargs):
            if not self.active:
                return load_env(task, *args, **kwargs)
            self.load_env_calls += 1
            # The case's draws (textures, candidate positions): the same scene in every condition of the case.
            random.seed(self.seed)
            import numpy as np
            np.random.seed(self.seed % 2 ** 32)
            self.stage = "load_env"
            env = load_env(task, *args, **kwargs)
            self.stage = None
            self._wrap_env(env)
            return env

        evaluator_class.evaluate = evaluate_hook
        evaluator_class.evaluate_single_episode = evaluate_single_episode
        base.load_env = load_env_hook

    # ---------------------------------------------------------------- hooks on the episode's environment
    def _wrap_env(self, env: Any) -> None:
        if self.env is not None:
            raise RuntimeError("the Evaluator built a second environment in one episode")
        self.env = env
        robot = env.robot
        reset, step, observe = env.reset, env.step, env.get_observation
        intention, progress, close = env.get_intention_score, env.get_task_progress, env.close
        solve = robot.get_qpos_from_ee_pos

        def staged(stage: str, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
            self.stage = stage
            result = call(*args, **kwargs)
            self.stage = None
            return result

        def reset_hook(*args, **kwargs):
            return staged("env_reset", reset, *args, **kwargs)

        def step_hook(action=None, *args, **kwargs):
            if action is None or self.stage == "env_reset" or not self.active:
                self.settle_steps += 1  # dm_env.py reset's settle steps (action None) and anything outside the loop
                return step(action, *args, **kwargs) if action is not None else step(*args, **kwargs)
            return self._step(env, step, action, *args, **kwargs)

        def observe_hook(*args, **kwargs):
            return staged("observation", observe, *args, **kwargs)

        def intention_hook(*args, **kwargs):
            self.intention = staged("native_metrics", intention, *args, **kwargs)
            return self.intention

        def progress_hook(*args, **kwargs):
            self.progress = staged("native_metrics", progress, *args, **kwargs)
            return self.progress

        def close_hook(*args, **kwargs):
            return staged("env_close", close, *args, **kwargs)

        def ik_hook(*args, **kwargs):
            if not self.active:
                return solve(*args, **kwargs)
            pos = kwargs.get("pos", args[1] if len(args) > 1 else None)
            result = staged("inverse_kinematics", solve, *args, **kwargs)
            self.ik_calls += 1
            self.ik_success = bool(result[0])
            if not self.ik_success:
                self.ik_failures += 1  # dm_control's "Failed to converge after N steps": the loop steps anyway
            row = self.pending[0] if self.pending else None
            import numpy as np
            if not isinstance(row, list) or not np.array_equal(np.asarray(pos, dtype=np.float64), np.asarray(row[:3])):
                self.mismatches.append(f"IK target {plain(pos)} is not the returned row's position")
            return result

        env.reset, env.step, env.get_observation = reset_hook, step_hook, observe_hook
        env.get_intention_score, env.get_task_progress, env.close = intention_hook, progress_hook, close_hook
        robot.get_qpos_from_ee_pos = ik_hook

    def _step(self, env: Any, step: Callable[..., Any], action: Any, *args: Any, **kwargs: Any) -> Any:
        import numpy as np
        if self.pending is None:
            raise RuntimeError("a native VLABench step without a predicted row")
        row, digest = self.pending
        self.pending = None
        joint = np.asarray(action, dtype=np.float64).reshape(-1)
        if not isinstance(row, list) or joint.shape != (9,) or not np.array_equal(joint[7:9], np.asarray(row[6:8])):
            self.mismatches.append("the stepped gripper command is not the returned row's")
        index, before, started = self.steps, env.timestep, time.monotonic_ns()
        self.stage = "env_step"
        timestep = step(action, *args, **kwargs)
        self.stage = None
        self.steps += 1
        last = bool(timestep.last())
        self.log.append("native_step_completed", {
            "index": index, "sha256": digest, "joint_action_sha256": sha_bytes(encoded(plain(joint))),
            "ik_success": self.ik_success, "native_steps_before": before, "native_steps_after": env.timestep,
            "last": last, "duration_ns": time.monotonic_ns() - started})
        self.ik_success = None
        if self.endpoint is not None:
            terminal = last or self.steps >= self.step_limit
            self.stage = "oeh_acknowledgement"
            self.endpoint.stepped(self.measured_state(env), terminal=terminal, success=last,
                                  native_steps=self.steps, step_limit=self.step_limit)
            self.stage = None
        return timestep

    def finger_qpos(self, env: Any) -> list[float]:
        robot = env.robot
        return [float(env.physics.bind(robot.mjcf_model.find("joint", name)).qpos[0]) for name in FINGER_JOINTS]

    def measured_state(self, env: Any) -> dict[str, Any]:
        """The state after a step as get_observation reads it, without its renders."""
        return {"ee_state": env.robot.get_ee_state(env.physics), "finger_qpos": self.finger_qpos(env),
                "robot_frame": env.get_robot_frame_position()}

    # ---------------------------------------------------------------- the agent's calls
    def reset(self, inner: Any) -> Any:
        if not self.installed or self.evaluator is None:
            raise RuntimeError("the agent was reset outside the pinned Evaluator.evaluate")
        if self.resets:
            raise RuntimeError("one native VLABench episode per attempt (n_episodes 1)")
        self.resets += 1
        self.stage = "policy_reset"
        result = inner.reset()
        self.stage = None
        return result

    def predict(self, inner: Any, observation: Any, kwargs: Mapping[str, Any]) -> Any:
        if not self.active or self.env is None:
            raise RuntimeError("predict called outside the native episode")
        if self.pending is not None:
            raise RuntimeError("two predicts without a native step between them")
        self.stage = "evidence"
        self.fingers = self.finger_qpos(self.env)
        projected = project(observation, self.fingers)
        _, bound = self.log.observation(projected, native_step=self.steps, bind_policy_input=not self.direct)
        if self.predict_calls == 0:
            self.layout = self.log.initial_layout(
                self.env.physics, case={"track": self.track, "task": self.task, "episode": self.episode_index},
                episode_config_sha256=self.chosen_sha256, policy_input_sha256=bound)
        self.predict_calls += 1
        self.stage = "predict"
        result = inner.predict(observation, **kwargs)
        self.stage = "evidence"
        row = native_row(result)
        digest = sha_bytes(encoded(row))
        if self.direct:
            self.log.proposed(row, digest)
        self.pending = (row, digest)
        self.fingers = None
        self.stage = None
        return result

    # ---------------------------------------------------------------- the episode's record
    @property
    def failure_stage(self) -> str | None:
        return self._failure.get("stage") if getattr(self, "_failure", None) else None

    def _base(self) -> dict[str, Any]:
        intention, unavailable = self.intention, False
        if isinstance(intention, float) and intention != intention:  # OpenWAM's KeyError patch returns NaN
            intention, unavailable = None, True
        return {"schema": NATIVE_SCHEMA,
                "source": "the pinned Evaluator's episode, captured by the evaluator-side runner's hooks",
                "track": self.track, "task": self.task, "episode": self.episode_index, "episode_id": 0,
                "episode_config_sha256": self.chosen_sha256, "track_episodes": self.episode_count,
                "case_seed": self.seed, "step_limit": self.step_limit, "native_steps": self.steps,
                "settle_steps": self.settle_steps, "predict_calls": self.predict_calls, "ik_calls": self.ik_calls,
                "ik_failures": self.ik_failures, "load_env_calls": self.load_env_calls, "agent_resets": self.resets,
                "intention_score": plain(intention), "intention_score_unavailable": unavailable,
                "progress_score": plain(self.progress), "initial_scene_sha256": self.layout,
                "evidence_mismatches": list(self.mismatches), "policy_module": self.policy_module()[0],
                "cwd": str(Path.cwd().resolve())}

    def _write(self, data: Mapping[str, Any]) -> None:
        if self.native_path.exists():
            raise RuntimeError("native episode record already exists for this attempt")
        atomic_json(self.native_path, plain(data))

    def _completed(self, info: Mapping[str, Any]) -> None:
        self.outcome = "completed"
        self._write({**self._base(), "outcome": "completed", "success": info.get("success"),
                     "consumed_step": info.get("consumed_step"), "info_task": info.get("task")})

    def _failed(self, exc: BaseException, stage: str) -> None:
        if stage == "observation":
            print(f"{RENDER_MARKER}: {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr, flush=True)
        void = stage in VOID_STAGES and (stage != "env_step" or physics_error(exc))
        self.outcome = "void" if void else "error"
        self._failure = {"stage": stage, "error": type(exc).__name__, "message": str(exc)[:500]}
        if self.endpoint is not None:
            try:
                self.endpoint.abandon("native_void" if void else "runner_failed")
            except Exception as cleanup:  # noqa: BLE001 - the episode's own failure is what the record keeps
                self.log.append("cleanup_failure", {"stage": "abandon", "error": type(cleanup).__name__})
        self._write({**self._base(), "outcome": self.outcome, "failure": self._failure})

    # ---------------------------------------------------------------- effective settings
    def policy_module(self) -> tuple[str | None, str | None]:
        """The agent's own module as loaded: the released client (direct) or oeh_policy.vlabench_entry (OEH)."""
        inner = self.agent.inner if self.agent is not None else None
        if inner is None:
            return None, None
        path = Path(inspect.getfile(type(inner))).resolve()
        return type(inner).__module__, sha_file(path) if path.is_file() else None

    def effective(self, evaluator: Any, agent: Any) -> dict[str, Any]:
        """Settings the Evaluator is about to run the episode with, from the objects themselves."""
        cfg = dict(self.cfg or {})
        root = Path(os.environ.get("VLABENCH_ROOT", "")).resolve()
        configs = sys.modules.get("VLABench.configs")
        mapping = getattr(configs, "name2config", {}) if configs is not None else {}
        files: dict[str, str | None] = {}
        for key, path in (("vlabench:evaluation/evaluator/base.py", _module_sha("VLABench.evaluation.evaluator.base")[0]),
                          ("vlabench:envs/__init__.py", _module_sha("VLABench.envs")[0]),
                          ("vlabench:envs/dm_env.py", _module_sha("VLABench.envs.dm_env")[0]),
                          ("vlabench:tasks/dm_task.py", _module_sha("VLABench.tasks.dm_task")[0]),
                          ("vlabench:configs/__init__.py", _module_sha("VLABench.configs")[0]),
                          ("vlabench:configs/task_config.json", root / "configs/task_config.json"),
                          ("vlabench:configs/robot_config.json", root / "configs/robot_config.json"),
                          (f"vlabench:configs/evaluation/tracks/{self.track}.json",
                           root / "configs/evaluation/tracks" / f"{self.track}.json"),
                          ("openwam:benchmarks/vlabench/single_eval.py", self.single_eval_path),
                          ("openwam:benchmarks/vlabench/openwam2vlabench_interface.py",
                           _module_sha("openwam2vlabench_interface")[0])):
            files[key] = sha_file(Path(path)) if path is not None and Path(path).is_file() else None
        name, sha = self.policy_module()
        inner = self.agent.inner if self.agent is not None else None
        return {
            "track": self.track, "task": self.task, "episode": self.episode_index, "case_seed": self.seed,
            "episode_config_sha256": self.chosen_sha256, "track_episodes": self.episode_count,
            "client": {key: value for key, value in cfg.items() if key not in ("host", "port", "save_dir")},
            "client_arguments": {key: value for key, value in (self.client_kwargs or {}).items()
                                 if key not in ("host", "port")},
            "transport": {"host": cfg.get("host"), "port": cfg.get("port")},
            "save_dir": str(Path(evaluator.save_dir).resolve()) if evaluator.save_dir else None,
            "evaluator": {"tasks": list(evaluator.eval_tasks), "n_episodes": evaluator.n_episodes,
                          "max_substeps": evaluator.max_substeps, "tolerance": evaluator.tolerance,
                          "metrics": list(evaluator.target_metrics),
                          "intention_score_threshold": evaluator.intention_score_threshold,
                          "eval_unseen": evaluator.eval_unseen, "unnorm_key": evaluator.unnorm_key,
                          "visualization": evaluator.visulization},
            "step_limit": step_limit(evaluator.task_configs, mapping, self.task),
            "agent": {"name": getattr(agent, "name", None), "control_mode": getattr(agent, "control_mode", None)},
            "files_sha256": files,
            "policy_module": {"name": name, "sha256": sha},
            "policy_module_file": str(Path(inspect.getfile(type(inner))).resolve()) if inner is not None else None,
            "evaluator_sha256": {item: sha_file(Path(__file__).resolve().parent / item) for item in EVALUATOR_MODULES},
            "environment": {key: os.environ.get(key) for key in ("VLABENCH_ROOT", "MUJOCO_GL", "PYOPENGL_PLATFORM",
                                                                 "PYTHONHASHSEED")},
            "cwd": str(Path.cwd().resolve()), "python_version": sys.version.split()[0],
        }


def run(*, direct: bool, make_policy: Callable[[Any, EpisodeView], Any] | None = None,
        argv: list[str] | None = None) -> int:
    """`bash single_eval.sh <task> <track> 1 <port>` for one attempt, with the evaluator hooks installed."""
    expected = json.loads(os.environ.get(runtime_config.EXPECTED_ENV) or "{}")
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise SystemExit("OEH_EVAL_EVENTS must name the attempt's fresh policy event sidecar")
    path = os.environ.get(SINGLE_EVAL_ENV)
    if not path or not Path(path).is_file():
        refuse(f"{SINGLE_EVAL_ENV} must name OpenWAM's benchmarks/vlabench/single_eval.py", expected)
    try:
        case = json.loads(os.environ.get(CASE_ENV) or "")
        if set(case) != {"track", "task", "episode"} or type(case["episode"]) is not int or case["episode"] < 0:
            raise ValueError(case)
    except (ValueError, TypeError):
        refuse(f"{CASE_ENV} must name the case's track, task and episode index", expected)
    if not direct and make_policy is None:
        refuse("an OEH condition needs its policy factory", expected)
    log = EvidenceLog(Path(events))
    module = load_single_eval(Path(path))
    episode = Episode(log, direct=direct, expected=expected, case=case, single_eval_path=Path(path),
                      make_policy=make_policy)
    episode.install(module)
    arguments = list(sys.argv[1:] if argv is None else argv)
    saved = sys.argv
    sys.argv = [str(Path(path).resolve()), *arguments]
    try:
        module.main()
    finally:
        sys.argv = saved
    if not episode.native_path.is_file():
        raise RuntimeError("the pinned Evaluator returned no native episode record")
    return 0


def main() -> int:
    """Condition 1: OpenWAM's released VLABench client, unchanged, behind the transparent evidence hooks."""
    return run(direct=True)


if __name__ == "__main__":
    raise SystemExit(main())
