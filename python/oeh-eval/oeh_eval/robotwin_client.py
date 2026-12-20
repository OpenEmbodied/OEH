"""RoboTwin client process for every condition: pinned `script/eval_policy.py` through OpenWAM's wrapper.

Conditions differ only in `policy_name`: `openwam2robotwin_interface` (condition 1,
`python -m oeh_eval.robotwin_client`) or `oeh_policy.robotwin_entry` (conditions 2 and 3,
`python -m oeh_policy.robotwin_runner`). Like OpenWAM's `eval_policy_wrapper.main`, this loads
the pinned module with `bootstrap_robotwin_module`, caps it with `_install_test_num_override`
(ROBOTWIN_TEST_NUM=1) and calls `main(parse_args_and_config())`. The evaluator hooks wrap
function objects in the loaded modules and edit no pinned file:

- each task env's `setup_demo`: every reset candidate, including expert-check rejections;
- the policy module's `reset_model`: the effective runtime config, refused on a mismatch;
- the policy module's `eval`: the observation the policy is given (`robotwin_evidence`);
- each task env's `take_action`: the EE16 vector the simulator is given;
- `eval_policy()`: its return `(now_seed, TASK_ENV.suc)` and `test_num`, as `native-episode.json`.

With a kept seed (`OEH_EVAL_ROBOTWIN_KEPT_SEED`, from the case's campaign config; oeh_eval.robotwin_kept_seed, L14)
the official search starts at that seed instead of `100000*(seed+1)`: the expert check runs on it as the protocol
requires and the policy episode runs on it. A rejection would move the loop to the next seed, which no other
condition of the case runs; the `setup_demo` hook refuses that seed before it is set up, and the attempt ends as a
refusal (the campaign seals preflight_failed, infrastructure), never on another seed.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, NoReturn

from . import runtime_config
from .record import atomic_json, encoded, sha_bytes, sha_file
from .robotwin_evidence import EvidenceLog, action_value, plain, project

OFFICIAL_POLICY = "openwam2robotwin_interface"
OEH_POLICY = "oeh_policy.robotwin_entry"
NATIVE_EPISODE = "native-episode.json"
NATIVE_SCHEMA = "oeh.eval.robotwin_native_episode.v1"
WRAPPER_ENV = "OEH_EVAL_ROBOTWIN_WRAPPER"
KEPT_SEED_ENV = "OEH_EVAL_ROBOTWIN_KEPT_SEED"
# bench_common/evidence.py: the sidecar robotwin_evidence builds on (oeh_eval.bench_common, plugin protocol R1.3)
EVALUATOR_MODULES = ("robotwin_client.py", "robotwin_evidence.py", "runtime_config.py", "record.py",
                     "bench_common/evidence.py")


def refuse(reason: str, expected: Mapping[str, Any] | None = None) -> NoReturn:
    """Stop before the pinned loop starts; the campaign seals the attempt as preflight_failed."""
    runtime_config.report_robotwin_refusal(reason, expected or {})
    print(f"[oeh_eval.robotwin_client] refused to start: {reason}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def load_wrapper(path: Path):
    spec = importlib.util.spec_from_file_location("oeh_eval_robotwin_wrapper", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load OpenWAM's RoboTwin wrapper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step_limit_override(wrapper_path: Path, task: str) -> int | None:
    """OpenWAM's per-task `step_limits.yml` override, read as `openwam2robotwin_interface` reads it."""
    import yaml
    path = wrapper_path.parent / "step_limits.yml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, yaml.YAMLError):
        return None
    value = data.get(task) if isinstance(data, dict) else None
    return value if type(value) is int else None


def seeded_descriptions(describe: Any, seed: Any) -> Any:
    """RoboTwin's `generate_episode_descriptions`, seeded per task and native seed.

    The pinned generator draws the instruction wording from Python's `random` (0aeea2d
    `description/utils/generate_episode_instructions.py`: `random.shuffle`, `random.choice`), which nothing seeds,
    so each process instructed the same layout differently (2026-09-25: three conditions, three instructions).
    Seeding it from the task and the seed of the episode being set up makes the draw the same for every condition;
    `np.random`, which picks the instruction from the list, is already seeded by `setup_demo`.
    """
    def generate_episode_descriptions(task_name, *args, **kwargs):
        random.seed(f"oeh-eval:{task_name}:{seed()}")
        return describe(task_name, *args, **kwargs)
    return generate_episode_descriptions


def _module_file(name: str) -> Path | None:
    module = sys.modules.get(name)
    return Path(module.__file__).resolve() if module is not None and getattr(module, "__file__", None) else None


def _camera(module: Any, camera_type: Any) -> Any:
    """The pinned `get_camera_config` answer, or None when the type is missing (reported, then refused)."""
    try:
        return module.get_camera_config(camera_type)
    except (AssertionError, KeyError, OSError, TypeError):
        return None


class Episode:
    """Evaluator-side view of one pinned `eval_policy()` call (test_num=1)."""

    def __init__(self, log: EvidenceLog, *, policy_name: str, wrapper_path: Path, direct: bool,
                 expected: Mapping[str, Any] | None, kept_seed: int | None = None):
        self.log = log
        self.policy_name = policy_name
        self.wrapper_path = Path(wrapper_path).resolve()
        self.direct = direct
        self.expected = dict(expected or {})
        self.kept_seed = kept_seed  # where the official search starts (None: main's 100000*(seed+1))
        self.native_path = log.path.parent / NATIVE_EPISODE
        self.module: Any = None
        self.usr_args: dict[str, Any] | None = None
        self.call: dict[str, Any] | None = None
        self.task_env: Any = None
        self.setup_calls: list[dict[str, Any]] = []
        self.last_setup_seed: Any = None
        self.policy_resets: list[Any] = []
        self.eval_calls = 0
        self.native_steps = 0
        self.in_episode = False
        self.actor_pose_sha256: str | None = None

    def install(self, module: Any) -> None:
        """Wrap before `_install_test_num_override`, so the capped `test_num` is what this sees."""
        self.module = module
        decorate = module.class_decorator

        def class_decorator(task_name):
            env = decorate(task_name)
            self._wrap_env(env, task_name)
            return env

        module.class_decorator = class_decorator
        run = module.eval_policy
        signature = inspect.signature(run)

        def eval_policy(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            self.task_env = values["TASK_ENV"]
            self.call = {"task_name": values["task_name"], "st_seed": values["st_seed"],
                         "test_num": values["test_num"], "instruction_type": values["instruction_type"],
                         "args": values["args"]}
            if self.kept_seed is not None:
                # L14: every condition of the case starts the search at the seed the pre-pass kept; `st_seed` stays
                # main's value in the records, `kept_seed` says where eval_policy() started.
                values["st_seed"] = self.kept_seed
                self.log.append("native_seed_start", {"official_seed_start": self.call["st_seed"],
                                                      "kept_seed": self.kept_seed})
                args, kwargs = bound.args, bound.kwargs
            result = run(*args, **kwargs)
            self.in_episode = False
            self._record_native(result)
            return result

        module.eval_policy = eval_policy
        module.generate_episode_descriptions = seeded_descriptions(module.generate_episode_descriptions,
                                                                   lambda: self.last_setup_seed)
        policy = importlib.import_module(self.policy_name)
        reset, step = policy.reset_model, policy.eval

        def reset_model(model):
            self._before_reset()
            return reset(model)

        def policy_eval(TASK_ENV, model, observation):
            self._before_eval(TASK_ENV, observation)
            return step(TASK_ENV, model, observation)

        policy.reset_model = reset_model
        policy.eval = policy_eval

    def _wrap_env(self, env: Any, task_name: str) -> None:
        setup, take = env.setup_demo, env.take_action

        def setup_demo(*args, **kwargs):
            seed = kwargs.get("seed")
            if self.kept_seed is not None and seed != self.kept_seed:
                # The expert check rejected the kept seed; the official loop would go on to this one alone.
                self.log.append("native_reset_refused", {"task": task_name, "seed": seed, "kept_seed": self.kept_seed})
                refuse(f"the expert check rejected the kept seed {self.kept_seed} at run time and the official loop "
                       f"moved on to seed {seed}, which no other condition of this case runs (L14); rerun the attempt "
                       "(matrix run --rerun-infrastructure): the expert's verdict on a seed varies run to run",
                       self.expected)
            self.log.append("native_reset_candidate", {"task": task_name, "seed": seed})
            try:
                result = setup(*args, **kwargs)
            except BaseException as exc:
                self.setup_calls.append({"seed": seed, "outcome": "failed", "error": type(exc).__name__})
                self.log.append("native_reset_failed", {"task": task_name, "seed": seed,
                                                        "error": type(exc).__name__})
                raise
            self.setup_calls.append({"seed": seed, "outcome": "completed"})
            self.last_setup_seed = seed
            env._oeh_last_setup_seed = seed  # read by oeh_policy.robotwin_entry for its own records
            self.log.append("native_reset_completed", {"task": task_name, "seed": seed,
                                                       "native_step": getattr(env, "take_action_cnt", None)})
            return result

        def take_action(action, *args, **kwargs):
            if not self.in_episode:
                return take(action, *args, **kwargs)
            value = action_value(action)
            digest = sha_bytes(encoded(value))
            if self.direct:
                self.log.proposed(value, digest)
            index, before, started = self.native_steps, env.take_action_cnt, time.monotonic_ns()
            result = take(action, *args, **kwargs)
            self.native_steps += 1
            self.log.append("native_step_completed", {
                "index": index, "sha256": digest,
                "action_type": kwargs.get("action_type", args[0] if args else "qpos"),
                "native_steps_before": before, "native_steps_after": env.take_action_cnt,
                "duration_ns": time.monotonic_ns() - started})
            return result

        env.setup_demo = setup_demo
        env.take_action = take_action

    def _before_reset(self) -> None:
        if self.call is None or self.task_env is None or self.usr_args is None:
            raise RuntimeError("reset_model called outside the pinned eval_policy()")
        if self.policy_resets:
            raise RuntimeError("one native RoboTwin episode per attempt (test_num=1)")
        self.policy_resets.append(self.last_setup_seed)
        runtime_config.report_robotwin_env(self.effective(), self.expected)  # raises on a mismatch
        self.in_episode = True

    def _before_eval(self, env: Any, observation: Mapping[str, Any]) -> None:
        if not self.in_episode:
            raise RuntimeError("policy eval called outside the native episode")
        projected = project(observation, env.get_instruction())
        _, bound = self.log.observation(projected, native_step=env.take_action_cnt,
                                        bind_policy_input=not self.direct)
        if self.eval_calls == 0:
            self.actor_pose_sha256 = self.log.initial_layout(env, actual_seed=self.last_setup_seed,
                                                             policy_input_sha256=bound)
        self.eval_calls += 1

    def effective(self) -> dict[str, Any]:
        """Settings `eval_policy()` is about to run the policy episode with, from the objects themselves."""
        module, env, call, usr = self.module, self.task_env, self.call, self.usr_args
        args = call["args"]
        task, config = call["task_name"], usr["task_config"]
        override = step_limit_override(self.wrapper_path, task)
        camera = dict(args.get("camera") or {})
        configs = Path(module.CONFIGS_PATH)
        files: dict[str, str | None] = {}
        for key, path in (("robotwin:script/eval_policy.py", Path(module.__file__)),
                          (f"robotwin:task_config/{config}.yml", Path.cwd() / "task_config" / f"{config}.yml"),
                          ("robotwin:task_config/_eval_step_limit.yml", configs / "_eval_step_limit.yml"),
                          ("robotwin:task_config/_camera_config.yml", configs / "_camera_config.yml"),
                          ("robotwin:task_config/_embodiment_config.yml", configs / "_embodiment_config.yml"),
                          ("robotwin:envs/_base_task.py", _module_file("envs._base_task")),
                          (f"robotwin:envs/{task}.py", _module_file(f"envs.{task}")),
                          ("openwam:benchmarks/robotwin/eval_policy_wrapper.py", self.wrapper_path),
                          ("openwam:benchmarks/robotwin/step_limits.yml", self.wrapper_path.parent / "step_limits.yml")):
            files[key] = sha_file(path) if path is not None and path.is_file() else None
        policy_file = _module_file(self.policy_name)
        return {
            "task_name": task, "task_env_task_name": getattr(env, "task_name", None), "task_config": config,
            "seed": usr.get("seed"), "native_seed_start": call["st_seed"], "kept_seed": self.kept_seed,
            "instruction_type": call["instruction_type"],
            # The instruction the policy is given: the same for every condition of a case (seeded_descriptions).
            "instruction": str(env.get_instruction()) if callable(getattr(env, "get_instruction", None)) else None,
            "step_lim": override if override is not None else env.step_lim,
            "step_lim_native": env.step_lim, "step_lim_override": override,
            "camera": {**{key: camera.get(key) for key in ("head_camera_type", "wrist_camera_type",
                                                          "collect_head_camera", "collect_wrist_camera")},
                       "head": _camera(module, camera.get("head_camera_type")),
                       "wrist": _camera(module, camera.get("wrist_camera_type"))},
            "action_type": usr.get("action_type"), "test_num": call["test_num"],
            "eval_batch": bool(usr.get("eval_batch", False)), "policy_name": usr.get("policy_name"),
            "ckpt_setting": usr.get("ckpt_setting"), "cwd": str(Path.cwd().resolve()),
            "python_version": sys.version.split()[0],
            "planner_fallback": os.environ.get("ROBOTWIN_ENABLE_PLANNER_FALLBACK", "") == "1",
            "files_sha256": files,
            "policy_module": {"name": self.policy_name, "sha256": sha_file(policy_file) if policy_file else None},
            "policy_module_file": str(policy_file) if policy_file else None,
            # This module and its package siblings, as loaded (under `python -m`, this one is __main__).
            "evaluator_sha256": {name: sha_file(Path(__file__).resolve().parent / name) for name in EVALUATOR_MODULES},
            "openwam_client": {key: usr.get(key) for key in ("send_state", "state_dim", "request_timeout",
                                                               "action_indices", "debug")},
            "task_args": {key: args.get(key) for key in ("embodiment", "domain_randomization", "data_type",
                                                         "eval_video_log", "clear_cache_freq",
                                                         "head_camera_h", "head_camera_w")},
        }

    def _record_native(self, result: Any) -> None:
        env, call, usr = self.task_env, self.call, self.usr_args
        now_seed, suc = result
        data = {
            "schema": NATIVE_SCHEMA,
            "source": "pinned eval_policy() return and TASK_ENV attributes, captured by the evaluator-side runner",
            "task": call["task_name"], "task_config": usr.get("task_config"),
            "policy_name": usr.get("policy_name"), "ckpt_setting": usr.get("ckpt_setting"),
            "instruction_type": call["instruction_type"], "requested_seed": usr.get("seed"),
            "requested_seed_start": call["st_seed"], "kept_seed": self.kept_seed, "test_num": call["test_num"],
            "task_env_test_num": getattr(env, "test_num", None),
            "returned_now_seed": now_seed, "returned_suc": suc, "suc": getattr(env, "suc", None),
            "actual_seed": self.policy_resets[0] if len(self.policy_resets) == 1 else None,
            "policy_resets": self.policy_resets, "setup_calls": self.setup_calls,
            "eval_calls": self.eval_calls, "native_steps": getattr(env, "take_action_cnt", None),
            "step_lim": getattr(env, "step_lim", None), "eval_success": getattr(env, "eval_success", None),
            "initial_actor_pose_sha256": self.actor_pose_sha256, "cwd": str(Path.cwd().resolve()),
        }
        if self.native_path.exists():
            raise RuntimeError("native episode record already exists for this attempt")
        atomic_json(self.native_path, plain(data))


def run(policy_name: str, *, wrapper_path: Path, direct: bool) -> int:
    """OpenWAM's `eval_policy_wrapper.main` for one attempt, with the evaluator hooks installed."""
    expected = json.loads(os.environ.get(runtime_config.EXPECTED_ENV) or "{}")
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise SystemExit("OEH_EVAL_EVENTS must name the attempt's fresh policy event sidecar")
    if os.environ.get("ROBOTWIN_TEST_NUM") != "1":
        refuse("one native RoboTwin episode per attempt requires ROBOTWIN_TEST_NUM=1", expected)
    kept_seed = os.environ.get(KEPT_SEED_ENV, "").strip()
    if kept_seed and not kept_seed.isdigit():
        refuse(f"{KEPT_SEED_ENV} {kept_seed!r} is not a native seed", expected)
    log = EvidenceLog(Path(events))
    wrapper = load_wrapper(Path(wrapper_path))
    module = wrapper.bootstrap_robotwin_module()
    episode = Episode(log, policy_name=policy_name, wrapper_path=Path(wrapper_path), direct=direct,
                      expected=expected, kept_seed=int(kept_seed) if kept_seed else None)
    episode.install(module)
    wrapper._install_test_num_override(module)
    usr_args = module.parse_args_and_config()
    if usr_args.get("policy_name") != policy_name:
        refuse(f"policy_name {usr_args.get('policy_name')!r} is not this entry point's {policy_name!r}", expected)
    episode.usr_args = usr_args
    module.main(usr_args)
    if not episode.native_path.is_file():
        raise RuntimeError("the pinned eval_policy() returned no native episode record")
    return 0


def main() -> int:
    """Condition 1: OpenWAM's official RoboTwin client, unchanged, behind the transparent evidence hooks."""
    wrapper = os.environ.get(WRAPPER_ENV)
    if not wrapper:
        raise SystemExit(f"{WRAPPER_ENV} must name OpenWAM's benchmarks/robotwin/eval_policy_wrapper.py")
    return run(OFFICIAL_POLICY, wrapper_path=Path(wrapper).resolve(), direct=True)


if __name__ == "__main__":
    raise SystemExit(main())
