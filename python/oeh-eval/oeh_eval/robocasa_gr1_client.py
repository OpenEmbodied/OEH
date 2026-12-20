"""RoboCasa GR1 client process for every condition: OpenWAM's pinned ``benchmarks/robocasa_gr1/single_eval.py`` loop.

    python -m oeh_eval.robocasa_gr1_client --openwam-root R -- --config C --env-id E --host H --port P   (direct)
    python -m oeh_policy.robocasa_gr1_runner --openwam-root R -- --config C --env-id E --host H --port P  (review)

Conditions differ only in the policy object the loop constructs: OpenWAM's released ``OpenWAMRoboCasaGR1Policy``
(condition 1) or the OEH endpoint around it (``oeh_policy.robocasa_gr1_entry``, built from the released class and the
loop's own arguments). Like ``single_eval.sh``, this runs the pinned ``single_eval.py``'s ``main`` with the runtime
copy of ``policy_config.yml`` (host, port and env id written in as its sed writes them; ``oeh_eval.robocasa_gr1_launch``)
and that file's directory and the RoboCasa checkout first on the path. The evaluator hooks wrap function objects in the
loaded modules and edit no pinned file:

- ``run_eval``: after it returns, the episode's native facts as ``native-episode.json``;
- ``_make_env``: ``gymnasium.make`` gets the loop's own seed (Seeding, below); the env's ``reset`` and ``step`` are
  recorded, and the OEH endpoint is told each step it authorized (``native_stepped``);
- ``OpenWAMRoboCasaGR1Policy``, the name ``run_eval`` constructs: the effective configuration, reported (and refused
  on a mismatch) before any policy exists; then the observation each ``act`` is given (``robocasa_gr1_evidence``);
- ``GR1Kinematics.eef33_to_action_dict``: the EEF33 row each env action is solved from, and whether its IK converged.

Seeding. ``single_eval.py`` seeds ``env.reset(seed=<seed>)``, which robocasa reads as ``np.random.seed`` only
(robocasa 4840e67 robocasa/utils/gym_utils/gymnasium_basic.py:214). The scene (layout, style, objects, placements)
draws from the robosuite env's own ``rng``, made from the ``seed`` the env was constructed with (robosuite 1.5.1
robosuite/environments/base.py:138-139), which ``single_eval.py`` leaves ``None``: each process would draw another
scene for the same case. Every condition's client therefore makes the env with ``seed=<the loop's seed>``
(gymnasium.make passes it to robosuite.make through RoboCasaEnv, gymnasium_basic.py:41,68); a ``seed`` the pinned
loop already passed is refused, never overridden. robocasa also seeds each generated task's distractor objects from
``hash(class_name)`` (tabletop_24dc.py:742), which differs per process unless hash randomization is off: the launcher
sets PYTHONHASHSEED=0 and this client refuses to run without it.

Imports. The released interface imports ``openwam.dataloader.utils.gr1_kinematics``, and Python first runs
``openwam/dataloader/__init__.py``, which imports OpenWAM's training datasets (torch, pandas, pyarrow and XPolicyLab
among them), none of which the GR1 environment installs (ops/envs/robocasa_gr1.txt: the README's set without tianshou,
which would bring torch in; in that environment the plain import stops at ``import torch``). The client registers
``openwam.dataloader`` as a bare package on its own directory before the loop is imported, so
``openwam/dataloader/utils/__init__.py`` and ``gr1_kinematics.py`` load unchanged and nothing else of the package runs.
The same in every condition.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import time
from typing import Any, Callable, Mapping, NoReturn

from . import runtime_config
from .bench_common.argv import split_argv
from .record import atomic_json, encoded, sha_bytes, sha_file
from .robocasa_gr1_evidence import GR1EvidenceLog, action_value, plain, project, prompt_of

OFFICIAL_CLASS = "OpenWAMRoboCasaGR1Policy"
INTERFACE = "openwam2robocasa_gr1_interface"
KINEMATICS = "openwam.dataloader.utils.gr1_kinematics"
CLIENT_DIR = "benchmarks/robocasa_gr1"
NATIVE_EPISODE = "native-episode.json"
NATIVE_SCHEMA = "oeh.eval.robocasa_gr1_native_episode.v1"
# bench_common/*: the sidecar and split_argv this client imports (oeh_eval.bench_common, plugin protocol R1.3).
# robotwin_evidence.py left with B5 (the evidence log is bench_common's since B1); libero_official.py stays while the
# review condition's runner (oeh_policy.robocasa_gr1_runner) imports split_argv through it.
EVALUATOR_MODULES = ("robocasa_gr1_client.py", "robocasa_gr1_evidence.py", "runtime_config.py", "record.py",
                     "libero_official.py", "bench_common/evidence.py", "bench_common/argv.py")
# The released client's constructor arguments ``run_eval`` passes from its config, host and port aside.
CLIENT_SETTINGS = ("action_mode", "request_timeout", "head_camera_key", "left_wrist_camera_key",
                   "right_wrist_camera_key", "prompt_key", "fallback_prompt_key", "send_state", "state_dim", "debug",
                   "debug_dir")
LOOP_DEFAULTS = {"env_id": "gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env", "seed": 0,
                 "num_episodes": 1, "max_steps": 720, "settle_steps": 0, "fail_on_incomplete": False,
                 "enable_render": True}
# What the loop loads from the RoboCasa checkout and the OpenWAM root, keyed as the effective report keys them.
ROBOCASA_FILES = ("robocasa/__init__.py", "robocasa/utils/gym_utils/__init__.py",
                  "robocasa/utils/gym_utils/gymnasium_basic.py", "robocasa/utils/gym_utils/gymnasium_groot.py",
                  "robocasa/models/robots/__init__.py", "robocasa/models/robots/manipulators/gr1_robot.py")
ROBOCASA_TASK_DIR = "robocasa/environments/tabletop"
OPENWAM_FILES = (f"{CLIENT_DIR}/single_eval.py", f"{CLIENT_DIR}/{INTERFACE}.py", f"{CLIENT_DIR}/policy_config.yml",
                 "benchmarks/__init__.py", "benchmarks/utils/__init__.py", "benchmarks/utils/action_conversion.py",
                 "benchmarks/utils/client.py", "benchmarks/utils/transport.py", "openwam/__init__.py",
                 "openwam/dataloader/utils/__init__.py", "openwam/dataloader/utils/gr1_kinematics.py")


def refuse(reason: str, expected: Mapping[str, Any] | None = None) -> NoReturn:
    """Stop before the pinned loop runs an episode; the campaign seals the attempt as preflight_failed."""
    runtime_config.report_robocasa_gr1_refusal(reason, expected or {})
    print(f"[oeh_eval.robocasa_gr1_client] refused to start: {reason}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def source_files(root: Path, openwam_root: Path) -> dict[str, Path]:
    """The pinned sources the loop reads, keyed ``robocasa:<path>`` / ``openwam:<path>`` (every tabletop task module:
    the 24 tasks live in several of them)."""
    root, openwam_root = Path(root).resolve(), Path(openwam_root).resolve()
    files = {f"robocasa:{name}": root / name for name in ROBOCASA_FILES}
    files.update({f"robocasa:{path.relative_to(root).as_posix()}": path
                  for path in sorted((root / ROBOCASA_TASK_DIR).glob("*.py"))})
    files.update({f"openwam:{name}": openwam_root / name for name in OPENWAM_FILES})
    return files


def install_openwam_stub(openwam_root: Path) -> None:
    """``openwam.dataloader`` as a bare package on its own directory (the module docstring's Imports)."""
    root = Path(openwam_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    directory = root / "openwam/dataloader"
    present = sys.modules.get("openwam.dataloader")
    if present is not None:
        if [str(Path(path).resolve()) for path in getattr(present, "__path__", [])] != [str(directory)]:
            raise ImportError(f"openwam.dataloader is already imported from elsewhere: {present!r}")
        return
    openwam = importlib.import_module("openwam")
    if Path(openwam.__file__).resolve() != root / "openwam/__init__.py":
        raise ImportError(f"openwam imported from {openwam.__file__}, not the pinned OpenWAM root {root}")
    spec = importlib.machinery.ModuleSpec("openwam.dataloader", None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    stub = importlib.util.module_from_spec(spec)
    stub.__doc__ = ("OEH stand-in for openwam/dataloader/__init__.py (its training datasets): the RoboCasa GR1 client "
                    "imports only openwam.dataloader.utils.gr1_kinematics from this package")
    sys.modules["openwam.dataloader"] = stub
    openwam.dataloader = stub


def load_runner(openwam_root: Path) -> tuple[Any, Any, Any]:
    """(single_eval, the released interface, gr1_kinematics), loaded from the pinned OpenWAM root."""
    root = Path(openwam_root).resolve()
    client_dir = root / CLIENT_DIR
    if str(client_dir) not in sys.path:
        sys.path.insert(0, str(client_dir))
    install_openwam_stub(root)
    spec = importlib.util.spec_from_file_location("oeh_eval_robocasa_gr1_single_eval", client_dir / "single_eval.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load OpenWAM's RoboCasa GR1 single_eval.py under {client_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    interface, kinematics = sys.modules.get(INTERFACE), sys.modules.get(KINEMATICS)
    for loaded, path in ((interface, client_dir / f"{INTERFACE}.py"),
                         (kinematics, root / "openwam/dataloader/utils/gr1_kinematics.py")):
        if loaded is None or Path(loaded.__file__).resolve() != path:
            raise ImportError(f"single_eval.py loaded {getattr(loaded, '__file__', None)}, not the pinned {path}")
    if getattr(module, OFFICIAL_CLASS, None) is not getattr(interface, OFFICIAL_CLASS):
        raise ImportError(f"single_eval.py does not construct the released {OFFICIAL_CLASS}")
    return module, interface, kinematics


def env_action_value(action: Any) -> Any:
    """An env action dict as JSON (each part as ``action_value`` keeps it: a non-finite value stays visible)."""
    value = plain(action)
    if isinstance(value, Mapping):
        return {str(key): action_value(item) for key, item in value.items()}
    return action_value(value)


def _version(name: str) -> str | None:
    module = sys.modules.get(name)
    return str(getattr(module, "__version__", None)) if module is not None else None


class Episode:
    """Evaluator-side view of one pinned ``run_eval`` call (num_episodes 1)."""

    def __init__(self, log: GR1EvidenceLog, *, root: Path, openwam_root: Path, direct: bool,
                 expected: Mapping[str, Any] | None, factory: Callable[..., Any] | None = None):
        self.log = log
        self.root, self.openwam_root = Path(root).resolve(), Path(openwam_root).resolve()
        self.direct = direct
        self.expected = dict(expected or {})
        self.factory = factory  # None: the released class itself (condition 1)
        self.native_path = log.path.parent / NATIVE_EPISODE
        self.module = self.interface = self.kinematics_module = None
        self.cfg: dict[str, Any] | None = None
        self.env: Any = None
        self.made: dict[str, Any] | None = None  # what gymnasium.make was given
        self.policy: Any = None
        self.client_kwargs: dict[str, Any] = {}
        self.kinematics: Any = None  # the evaluator's own GR1Kinematics on the live simulation
        self.reset_seeds: list[Any] = []
        self.policy_resets = 0
        self.act_calls = 0
        self.native_steps = 0
        self.solves: list[tuple[Any, Any, bool]] = []  # (EEF33 row, env action, converged) since the last step
        self.ik_failures = 0
        self.unsolved_steps = 0
        self.in_episode = False
        self.scene_sha256: str | None = None
        self.last: dict[str, Any] | None = None

    # -- hooks -------------------------------------------------------------------------------------------------

    def install(self, module: Any, interface: Any, kinematics: Any) -> None:
        self.module, self.interface, self.kinematics_module = module, interface, kinematics
        run, make, official = module.run_eval, module._make_env, getattr(module, OFFICIAL_CLASS)

        def run_eval(cfg):
            self.cfg = cfg
            result = run(cfg)
            self.in_episode = False
            self._record_native(result)
            return result

        def _make_env(cfg):
            import gymnasium
            original = gymnasium.make

            def seeded_make(env_id, *args, **kwargs):
                if "seed" in kwargs:
                    refuse(f"the pinned _make_env passes its own seed {kwargs['seed']!r}; this client gives the env "
                           "the loop's seed and never overrides one", self.expected)
                kwargs["seed"] = int(cfg.get("seed", LOOP_DEFAULTS["seed"]))
                self.made = {"env_id": env_id, "seed": kwargs["seed"], "enable_render": kwargs.get("enable_render"),
                             "arguments": sorted(kwargs)}
                self.log.append("native_env_made", self.made)
                return original(env_id, *args, **kwargs)

            gymnasium.make = seeded_make
            try:
                env = make(cfg)
            finally:
                gymnasium.make = original
            if self.made is None:
                refuse("the pinned _make_env built no env through gymnasium.make", self.expected)
            self._wrap_env(env)
            self.env = env
            return env

        def construct(*args, **kwargs):
            if self.policy is not None:
                raise RuntimeError("one policy per RoboCasa GR1 attempt")
            if self.env is None or self.cfg is None:
                raise RuntimeError("the released client was constructed outside the pinned run_eval()")
            self.client_kwargs = dict(kwargs)
            runtime_config.report_robocasa_gr1_env(self.effective(official), self.expected)  # raises on a mismatch
            policy = official(*args, **kwargs) if self.factory is None else \
                self.factory(official, args, kwargs, dict(self.cfg))
            self._wrap_policy(policy)
            self.policy = policy
            return policy

        solve = kinematics.GR1Kinematics.eef33_to_action_dict

        def eef33_to_action_dict(this, target, *args, **kwargs):
            action, solution = solve(this, target, *args, **kwargs)
            if self.in_episode:
                import numpy as np
                row = np.asarray(target, dtype=np.float32).reshape(-1).copy()
                self.solves.append((row, action, bool(solution.converged)))
            return action, solution

        module.run_eval = run_eval
        module._make_env = _make_env
        setattr(module, OFFICIAL_CLASS, construct)
        kinematics.GR1Kinematics.eef33_to_action_dict = eef33_to_action_dict

    def _wrap_env(self, env: Any) -> None:
        reset, step = env.reset, env.step

        def env_reset(*args, **kwargs):
            seed = kwargs.get("seed", args[0] if args else None)
            self.reset_seeds.append(seed)
            self.log.append("native_reset", {"seed": seed, "env_seed": (self.made or {}).get("seed")})
            return reset(*args, **kwargs)

        def env_step(action):
            if not self.in_episode:
                self.log.append("native_step_outside_episode", {"native_steps": self.native_steps})
                return step(action)
            index = self.native_steps
            solves, self.solves = self.solves, []
            env_value = env_action_value(action)
            env_digest = sha_bytes(encoded(env_value))
            row = digest = converged = None
            solved = False
            if solves:
                row, solved_action, converged = solves[-1]
                value = action_value(row)
                digest = sha_bytes(encoded(value))
                solved = sha_bytes(encoded(env_action_value(solved_action))) == env_digest
                if self.direct:
                    self.log.proposed(value, digest)
            if not solved:
                self.unsolved_steps += 1
            if converged is False:
                self.ik_failures += 1
            started = time.monotonic_ns()
            obs, reward, terminated, truncated, info = step(action)
            self.native_steps += 1
            success = bool(info.get("success", False) or reward > 0)  # single_eval.py's expression
            self.last = {"success": success, "reward": float(reward), "terminated": bool(terminated),
                         "truncated": bool(truncated)}
            self.log.append("native_step_completed", {
                "index": index, "sha256": digest, "env_action_sha256": env_digest, "solved": solved,
                "solves": len(solves), "ik_converged": converged, "native_steps_before": index,
                "native_steps_after": self.native_steps, "duration_ns": time.monotonic_ns() - started})
            stepped = getattr(self.policy, "native_stepped", None)
            if not self.direct and callable(stepped):
                stepped(obs, reward, terminated, truncated, info)
            return obs, reward, terminated, truncated, info

        env.reset, env.step = env_reset, env_step

    def _wrap_policy(self, policy: Any) -> None:
        act, reset = policy.act, policy.reset

        def policy_reset():
            if self.policy_resets:
                raise RuntimeError("one native RoboCasa GR1 episode per attempt (num_episodes 1)")
            self.policy_resets += 1
            # robocasa rebuilds its simulation on reset; the evaluator's FK binds to the one this episode runs on.
            self.kinematics = self.kinematics_module.GR1Kinematics.from_env(self.env)
            self.in_episode = True
            return reset()

        def policy_act(obs):
            self._before_act(obs)
            return act(obs)

        policy.reset, policy.act = policy_reset, policy_act

    def _before_act(self, obs: Mapping[str, Any]) -> None:
        if not self.in_episode:
            raise RuntimeError("policy act outside the native episode")
        kwargs = self.client_kwargs
        projected = project(obs, self.kinematics.observation_to_eef33(obs), prompt_of(obs, kwargs),
                            kwargs.get("head_camera_key", "video.ego_view_pad_res256_freq20"))
        _, bound = self.log.observation(projected, native_step=self.native_steps, bind_policy_input=not self.direct)
        if self.act_calls == 0:
            self.scene_sha256 = self.log.initial_layout(
                self.env, actual_seed=self.reset_seeds[0] if self.reset_seeds else None, policy_input_sha256=bound)
        self.act_calls += 1

    # -- reports -----------------------------------------------------------------------------------------------

    def effective(self, official: Any) -> dict[str, Any]:
        """Settings ``run_eval`` is about to run the policy episode with, from the objects themselves."""
        cfg, env, made, kwargs = self.cfg, self.env, self.made, self.client_kwargs
        loop = {key: cfg.get(key, default) for key, default in LOOP_DEFAULTS.items()}
        unwrapped = getattr(env, "unwrapped", env)
        sim = getattr(unwrapped, "env", None)
        robots = getattr(sim, "robots", None) or []
        files = {key: sha_file(path) if path.is_file() else None
                 for key, path in source_files(self.root, self.openwam_root).items()}
        route = official if self.factory is None else self.factory
        route_file = getattr(sys.modules.get(route.__module__), "__file__", None)
        return {
            **loop, "env_seed": made["seed"], "env_made": made["env_id"], "enable_render": made["enable_render"],
            "policy_name": cfg.get("policy_name"),
            **{key: kwargs.get(key) for key in CLIENT_SETTINGS}, "host": kwargs.get("host"), "port": kwargs.get("port"),
            "robot": type(robots[0].robot_model).__name__ if robots else None,
            "control_freq": getattr(sim, "control_freq", None), "ignore_done": getattr(sim, "ignore_done", None),
            "camera": {"names": plain(getattr(unwrapped, "camera_names", None)),
                       "widths": plain(getattr(unwrapped, "camera_widths", None)),
                       "heights": plain(getattr(unwrapped, "camera_heights", None))},
            "versions": {name: _version(name) for name in ("robosuite", "mujoco", "gymnasium", "numpy")},
            "hash_seed": os.environ.get("PYTHONHASHSEED"), "hash_randomization": sys.flags.hash_randomization,
            "render": {key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM")},
            "robocasa_root": str(self.root), "openwam_root": str(self.openwam_root),
            "cwd": str(Path.cwd().resolve()), "python_version": sys.version.split()[0],
            "files_sha256": files,
            "policy_factory": f"{route.__module__}.{route.__name__}",
            "policy_module": {"name": route.__module__, "sha256": sha_file(Path(route_file)) if route_file else None},
            # This module and its package siblings, as loaded (under `python -m`, this one is __main__).
            "evaluator_sha256": {name: sha_file(Path(__file__).resolve().parent / name) for name in EVALUATOR_MODULES},
        }

    def _record_native(self, result: Any) -> None:
        cfg, made, last = self.cfg or {}, self.made or {}, self.last or {}
        policy = self.policy
        data = {
            "schema": NATIVE_SCHEMA,
            "source": "the pinned single_eval.py run_eval(), its env and the policy it built, captured by the "
                      "evaluator-side client",
            "env_id": cfg.get("env_id"), "env_made": made.get("env_id"), "seed": cfg.get("seed"),
            "env_seed": made.get("seed"), "reset_seeds": self.reset_seeds,
            "num_episodes": cfg.get("num_episodes"), "max_steps": cfg.get("max_steps"),
            "settle_steps": cfg.get("settle_steps"), "returned": result,
            "policy_class": type(policy).__name__ if policy is not None else None,
            "policy_resets": self.policy_resets, "act_calls": self.act_calls, "native_steps": self.native_steps,
            "unsolved_steps": self.unsolved_steps, "ik_failures": self.ik_failures,
            "success": last.get("success"), "reward": last.get("reward"), "terminated": last.get("terminated"),
            "truncated": last.get("truncated"), "initial_scene_sha256": self.scene_sha256,
            "hash_randomization": sys.flags.hash_randomization, "cwd": str(Path.cwd().resolve()),
        }
        if self.native_path.exists():
            raise RuntimeError("native episode record already exists for this attempt")
        atomic_json(self.native_path, plain(data))


def _own_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="oeh_eval.robocasa_gr1_client", add_help=False)
    parser.add_argument("--openwam-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def run(argv: list[str], *, factory: Callable[..., Any] | None = None) -> int:
    """``single_eval.sh``'s ``single_eval.py`` run for one attempt, with the evaluator hooks installed."""
    expected = json.loads(os.environ.get(runtime_config.EXPECTED_ENV) or "{}")
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise SystemExit("OEH_EVAL_EVENTS must name the attempt's fresh policy event sidecar")
    try:
        own, official = split_argv(argv)
        args = _own_arguments(own)
    except (ValueError, SystemExit) as exc:
        refuse(f"client arguments must be --openwam-root R -- <single_eval.py arguments> ({exc})", expected)
    if args.smoke:
        refuse("--smoke runs no attempt", expected)
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        refuse("RoboCasa GR1 attempts run with PYTHONHASHSEED=0: robocasa seeds each generated task's distractors "
               "from hash(class name) (tabletop_24dc.py:742)", expected)
    root = os.environ.get("ROBOCASA_GR1_PATH")
    if not root or not Path(root).is_dir():
        refuse("ROBOCASA_GR1_PATH must name the RoboCasa GR1 checkout (single_eval.sh's)", expected)
    log = GR1EvidenceLog(Path(events))
    try:
        module, interface, kinematics = load_runner(args.openwam_root)
    except ImportError as exc:
        refuse(f"cannot load the pinned RoboCasa GR1 loop: {exc}", expected)
    episode = Episode(log, root=Path(root), openwam_root=args.openwam_root, direct=factory is None,
                      expected=expected, factory=factory)
    episode.install(module, interface, kinematics)
    status = module.main(official)
    if not episode.native_path.is_file():
        raise RuntimeError("the pinned run_eval() returned no native episode record")
    return int(status or 0)


def smoke(argv: list[str]) -> int:
    """OpenWAM's ``smoke_robocasa_gr1.py`` (the pod stage's check) with the same import path as an attempt."""
    own, official = split_argv(argv)
    args = _own_arguments(own)
    root = Path(args.openwam_root).resolve()
    client_dir = root / CLIENT_DIR
    if str(client_dir) not in sys.path:
        sys.path.insert(0, str(client_dir))
    install_openwam_stub(root)
    sys.argv = [str(client_dir / "smoke_robocasa_gr1.py"), *official]
    runpy.run_path(str(client_dir / "smoke_robocasa_gr1.py"), run_name="__main__")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Condition 1: OpenWAM's official RoboCasa GR1 client, unchanged, behind the transparent evidence hooks."""
    argv = sys.argv[1:] if argv is None else list(argv)
    own = argv[:argv.index("--")] if "--" in argv else argv
    if "--smoke" in own:
        return smoke(argv)
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
