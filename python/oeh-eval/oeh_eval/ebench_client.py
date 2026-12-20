"""EBench client process for every condition: OpenWAM's released bridge loop against GenManip's local server.

Conditions differ only in the bridge's driver: OpenWAM's own ``EBenchOpenWAMDriver`` (condition 1,
``python -m oeh_eval.ebench_client``) or OEH's (``oeh_policy.ebench_entry``, ``python -m oeh_policy.ebench_runner``).
Like the released ``single_eval.sh`` (``gmp submit``, then the bridge), this submits the case's GenManip job to the
local evaluation server the launcher started (``genmanip_client.submit.main``, never the online service: no token)
and then runs the released bridge's ``main`` with the case's arguments. The evaluator hooks wrap objects in the loaded
modules and edit no pinned file:

- ``genmanip_client.eval_client.deserialize_data``: keeps the server's last response as sent (the JPEG views);
- ``genmanip_client.EvalClient``: ``reset`` (the one episode GenManip assigns) and ``step`` (each action dict the
  server is given, its native step and the response that ends the episode), and, for OEH, the driver's authorization
  before each submission and its receipt after it;
- the bridge's driver ``act``: the observation the driver is given (``ebench_evidence``);
- after the loop: the episode's result as the server returned it, as ``native-episode.json``.

The released bridge's reconnect loop is disabled (``--client-reinit-retries 0``): a reconnect resets the workers and
would start another episode, and an attempt is exactly one.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, NoReturn

from . import runtime_config
from .ebench_evidence import CAMERAS, EvidenceLog, action_value, project
from .record import atomic_json, encoded, sha_bytes, sha_file

HOST = "127.0.0.1"
WORKER = "0"
OFFICIAL_DRIVER = "openwam2ebench_interface.EBenchOpenWAMDriver"
OEH_DRIVER = "oeh_policy.ebench_entry"
NATIVE_EPISODE = "native-episode.json"
NATIVE_SCHEMA = "oeh.eval.ebench_native_episode.v1"
SETTINGS_ENV = "OEH_EVAL_EBENCH"  # the case and the bridge's arguments, written by the scenario (JSON)
SIM_PORT_ENV = "OEH_EVAL_EBENCH_SIM_PORT"  # filled in by the launcher
POLICY_PORT_ENV = "OEH_EVAL_EBENCH_POLICY_PORT"
POLICY_HOST_ENV = "OEH_EVAL_EBENCH_POLICY_HOST"  # a shared OpenWAM session's host (default: the attempt's own server)
EVALUATOR_MODULES = ("ebench_client.py", "ebench_evidence.py", "runtime_config.py", "record.py")
BRIDGE_FILES = ("benchmarks/ebench/openwam2ebench_interface.py", "benchmarks/ebench/prompt_template.py",
                "benchmarks/utils/__init__.py", "benchmarks/utils/action_conversion.py", "benchmarks/utils/client.py",
                "benchmarks/utils/transport.py")
CLIENT_FILES = ("__init__.py", "eval_client.py", "submit.py")


def refuse(reason: str, expected: Mapping[str, Any] | None = None) -> NoReturn:
    """Stop before the episode starts; the campaign seals the attempt as preflight_failed."""
    runtime_config.report_ebench_refusal(reason, expected or {})
    print(f"[oeh_eval.ebench_client] refused to start: {reason}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def load_bridge(path: Path):
    """The released bridge file, loaded as a module (its top level puts the OpenWAM root on sys.path)."""
    spec = importlib.util.spec_from_file_location("openwam2ebench_interface", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load OpenWAM's EBench bridge {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bridge_argv(settings: Mapping[str, Any], sim_port: int, policy_port: int, policy_host: str = HOST) -> list[str]:
    """The released bridge's arguments for one attempt (``single_eval.sh``'s, with the local server)."""
    return ["--url", f"http://{HOST}:{sim_port}", "--run-id", settings["run_id"], "--worker-id", WORKER,
            "--south-host", policy_host, "--south-port", str(policy_port),
            "--request-timeout", str(settings["request_timeout"]), "--ckpt-config", settings["ckpt_config"],
            "--client-reinit-retries", "0"]


def submitted_path(config_path: str) -> str:
    """The job ``gmp submit`` sends for a case: its task file under GenManip's configs/tasks (``ebench_sim`` accepts
    exactly this one)."""
    return f"{config_path}.yml"


def _module_file(module: Any) -> Path | None:
    return Path(module.__file__).resolve() if getattr(module, "__file__", None) else None


class Episode:
    """Evaluator-side view of the one EBench episode an attempt runs."""

    def __init__(self, log: EvidenceLog, *, direct: bool, expected: Mapping[str, Any] | None,
                 settings: Mapping[str, Any]):
        self.log = log
        self.direct = direct
        self.expected = dict(expected or {})
        self.settings = dict(settings)
        self.native_path = log.path.parent / NATIVE_EPISODE
        self.listener: Any = None  # the OEH driver: authorization before, receipt after each native submission
        self.raw: Any = None
        self._capturing = False
        self.resets: list[dict[str, Any]] = []
        self.episode_id: str | None = None
        self.instruction: str | None = None
        self.observed: list[Any] = []  # the timestep of each observation handed to the driver
        self.native_steps = 0
        self.terminal: dict[str, Any] | None = None
        self.driver_name: str | None = None
        self.driver_file: Path | None = None

    @property
    def expected_episode_id(self) -> str:
        """GenManip's episode id (env.py get_obs; progress_manager.py record_result): benchmark/run/task/seed."""
        return os.path.join("ebench", self.settings["run_id"], self.settings["task_name"], self.settings["seed"])

    def install(self, bridge: Any, package: Any, client_module: Any,
                driver: Callable[[type, "Episode"], type] | None) -> None:
        episode = self
        decode = client_module.deserialize_data

        def deserialize_data(data):
            if episode._capturing:  # the decoder's own recursion
                return decode(data)
            episode._capturing = True
            try:
                episode.raw = data
                return decode(data)
            finally:
                episode._capturing = False

        client_module.deserialize_data = deserialize_data
        base = client_module.EvalClient

        class EvidenceClient(base):
            def reset(self):
                if episode.resets:
                    raise RuntimeError("one GenManip episode per attempt: the client asked for another reset")
                obs = super().reset()
                episode.reset_observed(obs)
                return obs

            def step(self, action_input):
                if not isinstance(action_input, dict) or set(action_input) != {WORKER}:
                    raise RuntimeError("the EBench attempt drives exactly one worker with one action per step")
                return episode.step(lambda: super(EvidenceClient, self).step(action_input), action_input[WORKER])

        package.EvalClient = EvidenceClient  # `from genmanip_client import EvalClient` in run_worker
        client_module.EvalClient = EvidenceClient
        official = bridge.EBenchOpenWAMDriver
        chosen = official if driver is None else driver(official, self)
        self.driver_name = OFFICIAL_DRIVER if driver is None else OEH_DRIVER
        self.driver_file = _module_file(sys.modules.get(chosen.__module__))

        class Recorded(chosen):
            def act(self, inner_obs):
                episode.observe(inner_obs)
                return super().act(inner_obs)

        bridge.EBenchOpenWAMDriver = Recorded

    def reset_observed(self, obs: Mapping[str, Any]) -> None:
        entry = obs.get(WORKER) if isinstance(obs, Mapping) else None
        inner = entry.get("obs") if isinstance(entry, Mapping) else None
        record = {"timestep": None, "episode_id": None}
        if isinstance(inner, Mapping):
            record = {"timestep": inner.get("timestep"), "episode_id": inner.get("episode_id"),
                      "reset": inner.get("reset"), "robot_id": inner.get("robot_id")}
        self.resets.append(record)
        self.log.append("native_episode_assigned", record)
        if not isinstance(inner, Mapping):
            raise RuntimeError("GenManip assigned no episode to the worker (the job had nothing left to run)")
        if inner.get("episode_id") != self.expected_episode_id:
            raise RuntimeError(f"GenManip started episode {inner.get('episode_id')!r}, not the case's "
                               f"{self.expected_episode_id!r}")
        self.episode_id = inner["episode_id"]
        self.instruction = inner.get("instruction")

    def observe(self, inner: Mapping[str, Any]) -> None:
        if self.episode_id is None or self.terminal is not None:
            raise RuntimeError("driver called outside the native episode")
        projected = project(inner)
        raw = self.raw.get(WORKER, {}).get("obs") if isinstance(self.raw, Mapping) else None
        views = {}
        for key, name in CAMERAS:
            item = raw.get(key) if isinstance(raw, Mapping) else None
            if isinstance(item, Mapping) and item.get("type") == "jpeg_bytes":
                views[name] = item.get("data")
        self.log.observation(projected, views, native_step=inner.get("timestep"), bind_policy_input=not self.direct)
        self.observed.append(inner.get("timestep"))

    def step(self, submit: Callable[[], Any], action: Any) -> Any:
        if self.terminal is not None:
            raise RuntimeError("the native episode already ended")
        value = action_value(action)
        digest = sha_bytes(encoded(value))
        if self.direct:
            self.log.proposed(value, digest)
        if self.listener is not None:
            self.listener.submitting(action)
        index, before, started = self.native_steps, self.observed[-1] if self.observed else None, time.monotonic_ns()
        try:
            obs, done = submit()
        except BaseException as exc:
            self.log.append("native_step_failed", {"index": index, "sha256": digest, "error": type(exc).__name__})
            if self.listener is not None:
                self.listener.failed("native_step_failed")
            raise
        self.native_steps += 1
        entry = obs.get(WORKER) if isinstance(obs, Mapping) else None
        inner = entry.get("obs") if isinstance(entry, Mapping) else None
        terminal = bool(done) or inner is None
        self.log.append("native_step_completed", {
            "index": index, "sha256": digest, "timestep_before": before,
            "timestep_after": inner.get("timestep") if isinstance(inner, Mapping) else None,
            "terminal": terminal, "duration_ns": time.monotonic_ns() - started})
        lock_lost = isinstance(entry, Mapping) and bool(entry.get("lock_lost"))
        restarted = lock_lost or (isinstance(inner, Mapping) and (
            bool(inner.get("reset")) or inner.get("episode_id") != self.episode_id))
        if not terminal and restarted:
            # GenManip re-queued the seed (a lost lock, or no score from its post-processing) and started it again:
            # this attempt's episode has no result, and the attempt is exactly one episode.
            self.log.append("native_episode_restarted", {
                "index": index, "lock_lost": lock_lost,
                "episode_id": inner.get("episode_id") if isinstance(inner, Mapping) else None})
            if self.listener is not None:
                self.listener.failed("native_episode_restarted")
            raise RuntimeError("GenManip started the case's episode again; one episode per attempt")
        if terminal:
            entry = entry if isinstance(entry, Mapping) else {}
            self.terminal = {"metric": entry.get("metric"), "episode_result": entry.get("episode_result"),
                             "lock_lost": bool(entry.get("lock_lost")), "done": bool(done),
                             "obs_after": None if inner is None else {"timestep": inner.get("timestep"),
                                                                     "episode_id": inner.get("episode_id")}}
            # The result itself goes to native-episode.json only: the policy sidecar never carries a judgment.
            self.log.append("native_episode_ended", {"native_steps": self.native_steps, "done": bool(done),
                                                     "lock_lost": self.terminal["lock_lost"]})
        if self.listener is not None:
            self.listener.submitted(inner if isinstance(inner, Mapping) else None, terminal)
        return obs, done

    def effective(self, bridge: Any, package: Any, client_module: Any, submit_module: Any,
                  parsed: Any) -> dict[str, Any]:
        """What the bridge loop is about to run with, from the loaded modules and the parsed arguments."""
        root = Path(self.settings["openwam_root"]).resolve()
        files: dict[str, str | None] = {}
        for name in BRIDGE_FILES:
            path = root / name
            files[f"openwam:{name}"] = sha_file(path) if path.is_file() else None
        loaded = _module_file(bridge)
        files["openwam:loaded_bridge"] = sha_file(loaded) if loaded else None
        client_root = _module_file(package).parent if _module_file(package) else None
        for name in CLIENT_FILES:
            path = client_root / name if client_root else None
            files[f"genmanip_client:{name}"] = sha_file(path) if path is not None and path.is_file() else None
        for module in (client_module, submit_module):
            path = _module_file(module)
            if path is None or client_root is None or path.parent != client_root:
                files["genmanip_client:location"] = "modules loaded from more than one place"
        ckpt = Path(str(parsed.ckpt_config)).resolve() if parsed.ckpt_config else None
        return {
            "config_path": self.settings["config_path"], "task_name": self.settings["task_name"],
            "seed": self.settings["seed"], "run_id": parsed.run_id, "worker_id": str(parsed.worker_id),
            "online_token": bool(parsed.token), "url_host": str(parsed.url).split("//", 1)[-1].rsplit(":", 1)[0],
            "south_host": parsed.south_host, "request_timeout": float(parsed.request_timeout),
            "send_state": not parsed.no_send_state, "save_process": bool(parsed.save_process),
            "client_reinit_retries": int(parsed.client_reinit_retries),
            "ckpt_config": str(ckpt) if ckpt else None,
            "ckpt_config_sha256": sha_file(ckpt) if ckpt is not None and ckpt.is_file() else None,
            "files_sha256": files, "cwd": str(Path.cwd().resolve()), "python_version": sys.version.split()[0],
            "policy_module": {"name": self.driver_name,
                              "sha256": sha_file(self.driver_file) if self.driver_file else None},
            "policy_module_file": str(self.driver_file) if self.driver_file else None,
            "evaluator_sha256": {name: sha_file(Path(__file__).resolve().parent / name) for name in EVALUATOR_MODULES},
        }

    def record_native(self) -> None:
        data = {
            "schema": NATIVE_SCHEMA,
            "source": "GenManip's own evaluation server responses, captured by the evaluator-side client hooks",
            "config_path": self.settings["config_path"], "task_name": self.settings["task_name"],
            "seed": self.settings["seed"], "run_id": self.settings["run_id"],
            "expected_episode_id": self.expected_episode_id, "episode_id": self.episode_id,
            "instruction": self.instruction, "resets": self.resets, "observations": len(self.observed),
            "observed_timesteps": {"first": self.observed[0] if self.observed else None,
                                   "last": self.observed[-1] if self.observed else None,
                                   "consecutive": all(type(b) is int and type(a) is int and b == a + 1
                                                      for a, b in zip(self.observed, self.observed[1:]))},
            "native_steps": self.native_steps, "terminal": self.terminal, "cwd": str(Path.cwd().resolve()),
        }
        if self.native_path.exists():
            raise RuntimeError("native episode record already exists for this attempt")
        atomic_json(self.native_path, data)


def run(*, direct: bool, driver: Callable[[type, Episode], type] | None = None,
        bridge_path: Path | None = None) -> int:
    """The released bridge's ``main`` for one attempt, after submitting the case's job to the local server."""
    expected = json.loads(os.environ.get(runtime_config.EXPECTED_ENV) or "{}")
    events = os.environ.get("OEH_EVAL_EVENTS")
    if not events:
        raise SystemExit("OEH_EVAL_EVENTS must name the attempt's fresh policy event sidecar")
    try:
        settings = json.loads(os.environ.get(SETTINGS_ENV) or "")
        sim_port, policy_port = int(os.environ[SIM_PORT_ENV]), int(os.environ[POLICY_PORT_ENV])
        policy_host = os.environ.get(POLICY_HOST_ENV) or HOST
        for key in ("config_path", "task_name", "seed", "run_id", "bridge_path", "openwam_root", "ckpt_config",
                    "request_timeout"):
            if key not in settings:
                raise KeyError(key)
    except (ValueError, KeyError, TypeError) as exc:
        refuse(f"the launcher gave no complete EBench settings ({exc})", expected)
    path = Path(bridge_path or settings["bridge_path"]).resolve()
    if path != Path(settings["bridge_path"]).resolve():
        refuse("the OEH configuration names another EBench bridge than the campaign", expected)
    log = EvidenceLog(Path(events))
    bridge = load_bridge(path)
    package = importlib.import_module("genmanip_client")
    client_module = importlib.import_module("genmanip_client.eval_client")
    submit_module = importlib.import_module("genmanip_client.submit")
    episode = Episode(log, direct=direct, expected=expected, settings=settings)
    episode.install(bridge, package, client_module, driver)
    argv = bridge_argv(settings, sim_port, policy_port, policy_host)
    parsed = bridge.parse_args_with_config(argv)
    runtime_config.report_ebench_env(episode.effective(bridge, package, client_module, submit_module, parsed),
                                     expected)  # raises on a mismatch
    job = submitted_path(settings["config_path"])
    code = submit_module.main([job, "--run_id", settings["run_id"], "--host", HOST, "--port", str(sim_port)])
    log.append("native_job_submitted", {"config_path": job, "run_id": settings["run_id"], "returncode": code})
    if code != 0:
        raise RuntimeError(f"GenManip's server did not accept the case's job (gmp submit exited {code})")
    sys.argv = [str(path), *argv]
    bridge.main()
    if episode.terminal is None:
        raise RuntimeError("the bridge loop ended before GenManip reported the episode's end")
    episode.record_native()
    return 0


def main() -> int:
    """Condition 1: OpenWAM's released EBench bridge, unchanged, behind the transparent evidence hooks."""
    return run(direct=True)


if __name__ == "__main__":
    raise SystemExit(main())
