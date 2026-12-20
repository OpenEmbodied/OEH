"""RoboCasa365 client process for every condition: OpenWAM's pinned ``benchmarks/robocasa365/single_eval.py`` loop.

Conditions differ only in the policy object standing in the loop's seat: the released ``OpenWAMRoboCasa365Policy``
(the direct condition, ``python -m oeh_eval.robocasa365_client``) or that same client, built the same way, wrapped in
``oeh_policy.robocasa365_entry`` (the review condition, ``python -m oeh_policy.robocasa365_runner``). Like
``single_eval.sh`` (``python single_eval.py --config ... --task T --split S --host H --port P``), this loads the pinned
module and calls its own ``main(argv)``: it parses the CLI, merges ``policy_config.yml`` and runs ``run_eval``, which
resolves RoboCasa's task horizon, builds the policy, makes the gym environment, runs ``_rollout`` and prints the
result. The evaluator wraps four module attributes, nothing else, and edits no pinned file:

- ``run_eval``: reports the merged config it is called with and the official resolutions (horizon, native seeds, the
  robocasa and robosuite it imports, the pinned files) and refuses to start when they differ from the campaign;
- ``_build_policy``: the released client the loop builds, handed to the OEH endpoint in the review condition, and the
  observation each ``act`` is given (``robocasa365_evidence``);
- ``_make_env``: the gym environment the loop makes: the seed, layout and style of its reset and the action dict each
  ``env.step`` is given, with what the step returned;
- ``_rollout``: its return and the episode's native facts, as ``native-episode.json``.

Nothing here draws from an RNG or reads success for the policy. The case's native seed is the official loop's own
``seed`` setting with ``num_trials`` 1: ``env.reset(seed=seed)`` is trial ``seed`` of the official 50-rollout run
(``seed: 0``, ``num_trials: 50``).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, NoReturn

from . import runtime_config
from .record import atomic_json, encoded, sha_bytes, sha_file
from .robocasa365_evidence import ACTION_SLICES, EvidenceLog, action_value, flat, jsonable, kitchen_env, project

BENCHMARK = "robocasa365"
INTERFACE = "openwam2robocasa365_interface"
NATIVE_EPISODE = "native-episode.json"
NATIVE_SCHEMA = "oeh.eval.robocasa365_native_episode.v1"
# The pinned official loop the direct condition runs (the OEH runner reads it from its frozen configuration).
LOOP_ENV = "OEH_EVAL_ROBOCASA365_LOOP"
EVALUATOR_MODULES = ("robocasa365_client.py", "robocasa365_evidence.py", "runtime_config.py", "record.py")
# What the official loop reads, keyed as the effective report keys them; oeh_eval.robocasa365 freezes the same keys.
OPENWAM_SOURCES = ("benchmarks/robocasa365/single_eval.py", "benchmarks/robocasa365/openwam2robocasa365_interface.py",
                   "benchmarks/robocasa365/prompt_template.py", "benchmarks/utils/__init__.py",
                   "benchmarks/utils/action_conversion.py", "benchmarks/utils/client.py",
                   "benchmarks/utils/transport.py")
ROBOCASA_SOURCES = ("robocasa/utils/dataset_registry.py", "robocasa/utils/dataset_registry_utils.py",
                    "robocasa/environments/kitchen/kitchen.py", "robocasa/wrappers/gym_wrapper.py",
                    "robocasa/utils/env_utils.py")
ROBOSUITE_SOURCES = ("robosuite/controllers/config/robots/default_pandaomron.json",
                     "robosuite/controllers/parts/generic/joint_pos.py",
                     "robosuite/models/assets/grippers/panda_gripper.xml",
                     "robosuite/models/assets/bases/omron_mobile_base.xml")
HERE = Path(__file__).resolve().parent


def refuse(reason: str, expected: Mapping[str, Any] | None = None) -> NoReturn:
    """Stop before the pinned loop starts; the campaign seals the attempt as preflight_failed (infrastructure)."""
    runtime_config.report_robotwin_refusal(reason, expected or {})
    print(f"[oeh_eval.robocasa365_client] refused to start: {reason}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def load_loop(path: Path) -> tuple[Any, Any]:
    """The pinned ``single_eval.py`` as a module, and the released client module it imported.

    ``python single_eval.py`` puts the loop's folder first on sys.path (its own header adds it otherwise); the released
    client's header adds the OpenWAM root for ``benchmarks.utils``. A cached client module from another folder is
    dropped so the loop imports its own."""
    path = Path(path).resolve()
    folder = path.parent
    expected = folder / f"{INTERFACE}.py"
    if str(folder) in sys.path:
        sys.path.remove(str(folder))
    sys.path.insert(0, str(folder))
    cached = sys.modules.get(INTERFACE)
    if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() != expected:
        del sys.modules[INTERFACE]
    spec = importlib.util.spec_from_file_location("oeh_official_robocasa365_single_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the pinned official loop {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    interface = sys.modules[module.OpenWAMRoboCasa365Policy.__module__]
    if Path(interface.__file__).resolve() != expected:
        raise RuntimeError(f"the official loop imported its client from {interface.__file__}, not {expected}")
    if dict(interface.ACTION_SLICES) != {key: (start, end) for key, start, end in ACTION_SLICES}:
        raise RuntimeError("the released client's ACTION_SLICES differ from the evaluator's action record")
    return module, interface


def package_root(name: str) -> Path | None:
    """The checkout a package is imported from (the directory holding the package), found without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    locations = list(spec.submodule_search_locations or []) if spec is not None else []
    return Path(locations[0]).resolve().parent if locations else None


def _sha(path: Path | None) -> str | None:
    return sha_file(path) if path is not None and path.is_file() else None


class Episode:
    """The evaluator's view of the one official rollout (``num_trials`` 1) of an attempt."""

    def __init__(self, log: EvidenceLog, *, argv: list[str], direct: bool,
                 factory: Callable[[Any, Any, Mapping[str, Any]], Any] | None, interface: Any):
        self.log = log
        self.argv = list(argv)
        self.direct = direct
        self.factory = factory
        self.interface = interface
        self.native_path = log.path.parent / NATIVE_EPISODE
        self.module: Any = None
        self.cfg: dict[str, Any] | None = None
        self.max_steps: int | None = None
        self.seed: Any = None
        self.num_trials: Any = None
        self.policy: RecordingPolicy | None = None
        self.env: RecordingEnv | None = None
        self.resets: list[dict[str, Any]] = []
        self.policy_resets = 0
        self.acts = 0
        self.native_steps = 0
        self.success = False
        self.first_success_step: int | None = None
        self.done = False
        self.truncated = False
        self.in_episode = False
        self.instruction: str | None = None
        self.layout: dict[str, Any] | None = None

    def install(self, module: Any) -> None:
        self.module = module
        official_run, official_build = module.run_eval, module._build_policy
        official_env, official_rollout = module._make_env, module._rollout

        def run_eval(cfg: dict) -> int:
            self.cfg = dict(cfg)
            runtime_config.report_single_eval(BENCHMARK, self.argv, cfg, self.resolved(cfg))  # raises on a mismatch
            return official_run(cfg)

        def build_policy(cfg: dict) -> Any:
            official = official_build(cfg)
            if self.direct:
                inner = official
            else:
                try:
                    inner = self.factory(official, self.interface, cfg)
                except BaseException:
                    official.close()  # run_eval never got a policy to close
                    raise
            self.policy = RecordingPolicy(self, inner)
            return self.policy

        def make_env(cfg: dict) -> Any:
            self.env = RecordingEnv(self, official_env(cfg))
            return self.env

        def rollout(env: Any, policy: Any, *, num_trials: int, max_steps: int, seed: int) -> int:
            self.num_trials, self.max_steps, self.seed = num_trials, max_steps, seed
            returned = official_rollout(env, policy, num_trials=num_trials, max_steps=max_steps, seed=seed)
            self.in_episode = False
            self._record_native(returned)
            return returned

        module.run_eval = run_eval
        module._build_policy = build_policy
        module._make_env = make_env
        module._rollout = rollout

    def resolved(self, cfg: Mapping[str, Any]) -> dict[str, Any]:
        """What the official helpers make of ``cfg``, computed with those helpers, and what the loop imports."""
        module = self.module
        try:
            max_steps = module._resolve_max_steps(cfg)
            override = module._normalize_optional(cfg.get("max_steps_override"))
            num_trials, seed = int(cfg.get("num_trials", 5)), int(cfg.get("seed", 0))
        except (ImportError, RuntimeError, TypeError, ValueError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        openwam = Path(module.__file__).resolve().parent.parent.parent
        files = {f"openwam:{name}": _sha(openwam / name) for name in OPENWAM_SOURCES}
        roots = {"robocasa": package_root("robocasa"), "robosuite": package_root("robosuite")}
        for label, names in (("robocasa", ROBOCASA_SOURCES), ("robosuite", ROBOSUITE_SOURCES)):
            files.update({f"{label}:{name}": _sha(roots[label] / name if roots[label] else None) for name in names})
        return {"max_steps": max_steps,
                "max_steps_source": "max_steps_override" if override is not None else "RoboCasa registry",
                "native_seeds": [seed + trial for trial in range(num_trials)],
                "robocasa_root": str(roots["robocasa"]) if roots["robocasa"] else None,
                "robosuite_root": str(roots["robosuite"]) if roots["robosuite"] else None,
                "files_sha256": files, "cwd": str(Path.cwd().resolve()),
                # This module and its package siblings, as loaded (under `python -m`, this one is __main__).
                "evaluator_sha256": {name: sha_file(HERE / name) for name in EVALUATOR_MODULES}}

    # ------------------------------------------------------------------ the environment's side

    def env_reset(self, inner: Any, *args: Any, **kwargs: Any) -> Any:
        seed = kwargs.get("seed", args[0] if args else None)
        if self.resets:
            raise RuntimeError("one native RoboCasa365 episode per attempt (num_trials 1)")
        result = inner.reset(*args, **kwargs)
        layout: dict[str, Any] = {"layout_id": None, "style_id": None}
        try:
            meta = kitchen_env(inner).get_ep_meta()
            layout = {"layout_id": jsonable(meta.get("layout_id")), "style_id": jsonable(meta.get("style_id"))}
        except Exception as exc:  # evidence only: the kitchen's identity is then missing from the record, not the run
            layout["error"] = type(exc).__name__
        self.resets.append({"seed": seed, **layout})
        self.log.append("native_reset_completed", {"task": (self.cfg or {}).get("task"), "seed": seed,
                                                   "native_step": 0, **layout})
        return result

    def env_step(self, inner: Any, action: Any) -> Any:
        if not self.in_episode:
            return inner.step(action)
        try:
            value = action_value(flat(action))
        except (TypeError, ValueError) as exc:  # recorded as unreadable; the evidence check then fails the attempt
            value = {"unreadable_action": f"{type(exc).__name__}: {exc}"}
        digest = sha_bytes(encoded(value))
        if self.direct:
            self.log.proposed(value, digest)
        index, started = self.native_steps, time.monotonic_ns()
        try:
            result = inner.step(action)
        except BaseException as exc:
            self.log.append("native_step_failed", {"index": index, "sha256": digest, "error": type(exc).__name__})
            raise
        obs, _, done, truncated, info = result
        self.native_steps += 1
        succeeded = bool(info.get("success", False))
        if succeeded and not self.success:
            self.first_success_step = self.native_steps
        # As _rollout: success is OR-accumulated, and success, done or truncated ends the episode, as does the horizon.
        self.success = self.success or succeeded
        self.done, self.truncated = bool(done), bool(truncated)
        self.log.append("native_step_completed", {"index": index, "sha256": digest,
                                                  "native_steps_after": self.native_steps,
                                                  "duration_ns": time.monotonic_ns() - started})
        terminal = self.success or self.done or self.truncated or self.native_steps >= self.max_steps
        if terminal:
            self.in_episode = False
        if not self.direct:
            reason = ("native_success" if self.success else "native_done" if self.done else
                      "native_truncated" if self.truncated else "native_step_limit" if terminal else None)
            self.policy.inner.after_native_step(obs, terminal=terminal, reason=reason,
                                                native_steps=self.native_steps, native_step_limit=self.max_steps)
        return result

    # ------------------------------------------------------------------ the policy's side

    def before_policy_reset(self) -> None:
        if not self.resets or self.max_steps is None:
            raise RuntimeError("policy reset outside the official rollout")
        if self.policy_resets:
            raise RuntimeError("one native RoboCasa365 episode per attempt (num_trials 1)")
        self.policy_resets += 1
        self.in_episode = True

    def before_act(self, obs: Mapping[str, Any], prompt: Any) -> None:
        if not self.in_episode:
            raise RuntimeError("policy act outside the native episode")
        projected = project(obs, prompt)
        _, bound = self.log.observation(projected, native_step=self.native_steps, bind_policy_input=not self.direct)
        if self.acts == 0:
            self.instruction = prompt
            self.layout = self.log.initial_layout(self.env.inner, actual_seed=self.resets[0]["seed"],
                                                  policy_input_sha256=bound)
        self.acts += 1

    def _record_native(self, returned: Any) -> None:
        cfg = self.cfg or {}
        data = {
            "schema": NATIVE_SCHEMA,
            "source": "the pinned single_eval.py _rollout() return and the environment's step results, captured by "
                      "the evaluator-side runner",
            "task": cfg.get("task"), "split": cfg.get("split"), "requested_seed": self.seed,
            "num_trials": self.num_trials, "max_steps": self.max_steps,
            "policy_route": "direct" if self.direct else "oeh",
            "resets": self.resets, "policy_resets": self.policy_resets, "acts": self.acts,
            "native_steps": self.native_steps, "success": self.success,
            "first_success_step": self.first_success_step, "done": self.done, "truncated": self.truncated,
            "returned_successes": returned, "instruction": self.instruction, "initial_layout": self.layout,
            "cwd": str(Path.cwd().resolve()),
        }
        if self.native_path.exists():
            raise RuntimeError("native episode record already exists for this attempt")
        atomic_json(self.native_path, jsonable(data))


class RecordingEnv:
    """The gym environment the official loop made, as the loop sees it; reset and step are recorded."""

    def __init__(self, episode: Episode, inner: Any):
        self.episode, self.inner = episode, inner

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        return self.episode.env_reset(self.inner, *args, **kwargs)

    def step(self, action: Any) -> Any:
        return self.episode.env_step(self.inner, action)

    def close(self) -> Any:
        return self.inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class RecordingPolicy:
    """The policy in the official loop's seat, as the loop sees it; each observation it is given is recorded."""

    def __init__(self, episode: Episode, inner: Any):
        self.episode, self.inner = episode, inner

    def reset(self) -> Any:
        self.episode.before_policy_reset()
        return self.inner.reset()

    def act(self, obs: Mapping[str, Any], prompt: Any) -> Any:
        self.episode.before_act(obs, prompt)
        return self.inner.act(obs, prompt)

    def close(self) -> Any:
        return self.inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def run(argv: list[str], *, loop_path: Path,
        policy_factory: Callable[[Any, Any, Mapping[str, Any]], Any] | None = None) -> int:
    """``single_eval.py``'s ``main(argv)`` for one attempt, with the evaluator hooks installed; the policy factory
    wraps the released client the loop builds (None: the released client itself, the direct condition)."""
    expected = json.loads(os.environ.get(runtime_config.EXPECTED_ENV) or "{}")
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise SystemExit("OEH_EVAL_EVENTS must name the attempt's fresh policy event sidecar")
    argv = [str(item) for item in argv]
    log = EvidenceLog(Path(events))
    try:
        module, interface = load_loop(Path(loop_path))
    except (ImportError, OSError, RuntimeError, AttributeError, KeyError) as exc:
        log.close()
        refuse(f"cannot load the pinned official RoboCasa365 loop {loop_path}: {type(exc).__name__}: {exc}", expected)
    episode = Episode(log, argv=argv, direct=policy_factory is None, factory=policy_factory, interface=interface)
    episode.install(module)
    try:
        status = module.main(argv)
    finally:
        log.close()
    if not episode.native_path.is_file():
        raise RuntimeError("the pinned official RoboCasa365 loop returned no native episode record")
    return status


def main(argv: list[str] | None = None) -> int:
    """The direct condition: OpenWAM's released RoboCasa365 client, unchanged, behind the evidence hooks."""
    loop = os.environ.get(LOOP_ENV)
    if not loop:
        raise SystemExit(f"{LOOP_ENV} must name OpenWAM's benchmarks/robocasa365/single_eval.py")
    return run(sys.argv[1:] if argv is None else argv, loop_path=Path(loop).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
