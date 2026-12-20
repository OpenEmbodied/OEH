"""EBench (GenManip) adapter: every condition runs OpenWAM's released EBench bridge loop on GenManip's local server.

An attempt is three processes started by `oeh_eval.ebench_launch`: OpenWAM's WebSocket policy server (OpenWAM env,
released OpenWAM-Alpha-Sim-EBench checkpoint, `oeh_eval.ebench_server`, `deploy.sh`'s server, the same in every
condition), GenManip's local evaluation server (GenManip env, Isaac Sim 4.1: the pinned `ray_eval_server.py` through
`oeh_eval.ebench_sim`, which holds the job to the case's one seed) and the bridge client (bridge env). The client
submits the case's job to the local server (`gmp submit`; never the online service, no token) and runs the released
bridge loop (`benchmarks/ebench/openwam2ebench_interface.py` `main`, XPolicyLab fa431ec). Condition 1 runs OpenWAM's
own `EBenchOpenWAMDriver` (`oeh_eval.ebench_client`); the OEH review condition runs the same loop with
`oeh_policy.ebench_entry`'s driver (`oeh_policy.ebench_runner`) and its frozen OEH policy config.

One case is one EBench instance: one task file (`configs/tasks/ebench/<track>/<split>/<family>.yml`) and one of its
GenManip seeds (`000` .. `num_test - 1`, whose scene is that seed's `meta_info.pkl`). The native judgment is the episode
result GenManip's server returned to the client (`native-episode.json`: score and success, `sr` 1 exactly when the score
is 1); the episode's `result_info.json`, the job's `result.json` and the runner log are cross-checked against it. Each
execution's GenManip run id is its campaign run id, so an interrupted execution's results are never read as a later
one's.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

from .benchmarks import reviewable
from .config_common import parse_comparisons, parse_conditions, parse_seeds
from .contracts import ActionContract, AttemptPlan, ComparisonSpec, ConditionSpec, LaunchSpec, NativeOutcome, ScenarioSpec
from .panel import PanelCase, load_case
from .record import atomic_json, sha_file
from . import codex_quota, ebench_launch, runtime_config, serving
from .ebench_client import (BRIDGE_FILES, CLIENT_FILES, EVALUATOR_MODULES, NATIVE_EPISODE, NATIVE_SCHEMA, OEH_DRIVER,
                            OFFICIAL_DRIVER, SETTINGS_ENV, WORKER, submitted_path)
from .ebench_evidence import FIELDS
from .bench_common.openwam_server import SERVER_DEFAULTS, deploy_device

PINNED_GENMANIP_COMMIT = "1958e3781e4fb1921d1834b658b295e3660899ab"
# genmanip-client: EBench 355fe56's third_party/genmanip-client submodule (`gmp`, `EvalClient`).
PINNED_CLIENT_COMMIT = "7a4b7aa07961a146d47763b08eff2e62fb9c4e8f"
EMPTY_DIFF_SHA256 = hashlib.sha256(b"").hexdigest()
EMBODIMENT = "dual_arm_mobile_ee"
TRACKS = ("mobile_manip", "table_top_manip")
SPLITS = ("val_train", "val_unseen", "test_mini")
# GenManip's default physics step when a task file sets none (genmanip/core/scene/scene_config.py:235).
DEFAULT_PHYSICS_DT = 1 / 30
CLIENT_MODULES = {"openwam_direct": "oeh_eval.ebench_client", "oeh": "oeh_policy.ebench_runner"}
DRIVERS = {"openwam_direct": OFFICIAL_DRIVER, "oeh": OEH_DRIVER}
ACTION_FIELDS = ("left_xyz", "left_quat_wxyz", "left_fingers", "right_xyz", "right_quat_wxyz", "right_fingers",
                 "base_motion")
ACTION_LIMITS = {"native_action": "genmanip_ee_pose", "finite": True}
COMPUTE_IDENTITY = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                    "policy_env_identity", "sim_env_identity", "bridge_env_identity")
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
# `ray_eval_server.py` flags of the released flow (OpenWAM benchmarks/ebench/README.md section 3, EBench-doc
# evaluation/run-benchmark.md): `--host --port --no_save_process`; the host is loopback here.
SIM_FLAGS = ("--no_save_process",)
SIM_REPORT = "ebench-sim.json"
LAUNCH_SPEC = "ebench-launch.json"
CLIENT_RESULTS = "genmanip-client"  # GENMANIP_RESULT_DIR: the EvalClient's own result files
HOST = ebench_launch.HOST
# Kit's GPU-loss lines (Isaac Sim 4.1 as 5.1): the simulator's output goes to runner.log.
CRASH_MARKERS = ("GPU crash is detected", "ERROR_DEVICE_LOST", "A GPU crash occurred")
GENMANIP_FILES = ("ray_eval_server.py", "genmanip/core/evaluator/eval_server.py",
                  "genmanip/core/evaluator/isaac_worker_pool.py", "genmanip/core/evaluator/isaac_worker.py",
                  "genmanip/core/evaluator/progress_manager.py", "genmanip/core/evaluator/env.py",
                  "genmanip/core/evaluator/utils.py", "genmanip/core/robot/dualarm_manip.py",
                  "genmanip/extensions/robots/default/r5a/lift2.py", "genmanip/core/scene/scene_config.py")
# The oeh_eval modules an EBench attempt executes (runner, sealing, Codex quota gate, this adapter, its launcher, the
# server entry, the simulator wrapper, the client hooks and evidence). Reporting stays out, and so does the compile-time
# bench row (ebench_provider, ebench_emit). The launcher's process handling and the server entry are the bench.adapter
# common layer's (B1); B7 dropped robotwin_launch, libero_openwam and libero_official, which no EBench module imports
# (R7.6, declared migration).
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "ebench", "ebench_launch",
                     "ebench_server", "ebench_sim", "ebench_client", "ebench_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/launch", "bench_common/openwam_server")
TASK_NAME = re.compile(r"ebench/(mobile_manip|table_top_manip)/[A-Za-z0-9_]+")
CONFIG_PATH = re.compile(r"ebench/(mobile_manip|table_top_manip)/(val_train|val_unseen|test_mini)/[A-Za-z0-9_]+")
SEED = re.compile(r"[0-9]{3}")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def campaign_task(task_name: str) -> str:
    """The campaign's task id (attempt ids, record paths): GenManip's task name without `ebench/`, `.` for `/`."""
    if not TASK_NAME.fullmatch(task_name):
        raise ValueError(f"{task_name!r} is not an EBench task name (ebench/<track>/<name>)")
    return task_name.split("/", 1)[1].replace("/", ".")


def task_file_settings(root: Path, config_path: str) -> dict[str, Any]:
    """The one evaluation config a case's task file holds: task name, test count, step limit and physics step
    (GenManip's default when the file sets none). Same reading as oeh_policy.ebench.task_settings."""
    import yaml
    path = Path(root) / "configs/tasks" / (config_path + ".yml")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    configs = data.get("evaluation_configs") if isinstance(data, dict) else None
    if not isinstance(configs, list) or len(configs) != 1 or not isinstance(configs[0], dict):
        raise ValueError(f"{config_path}.yml must hold exactly one evaluation config")
    config = configs[0]
    num_test, num_steps = config.get("num_test"), config.get("num_steps")
    if type(num_test) is not int or num_test < 1 or type(num_steps) is not int or num_steps < 1:
        raise ValueError(f"{config_path}.yml needs positive integer num_test and num_steps")
    dt = config.get("physics_dt", DEFAULT_PHYSICS_DT)
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not 0 < dt < math.inf:
        raise ValueError(f"{config_path}.yml physics_dt must be a positive number")
    return {"task_name": config.get("task_name"), "num_test": num_test, "num_steps": num_steps,
            "physics_dt": float(dt)}


_HASHES: dict[tuple[str, int, int], str] = {}


def _sha_once(path: Path) -> str:
    """Hash a file once per campaign process: every condition freezes the same checkpoint."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = sha_file(path)
    return _HASHES[key]


def _unfilled(value: Any) -> bool:
    return not value or (isinstance(value, str) and value.startswith("FILL_"))


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _positive(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value < math.inf


@dataclass(frozen=True)
class EBenchConfig:
    source_file: Path
    root: Path                      # GenManip checkout (the simulator and its task files)
    openwam_root: Path
    task: str                       # campaign task id (campaign_task of the GenManip task name)
    seeds: tuple[int, ...]
    split: str
    benchmark_settings: Mapping[str, Any]
    assets: Mapping[str, str]
    conditions: Mapping[str, ConditionSpec]
    comparisons: tuple[ComparisonSpec, ...]
    panel: PanelCase
    identity_files: tuple[Path, ...] = ()
    frozen: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)  # set by freeze_shared
    runs: dict[str, str] = field(default_factory=dict, compare=False, repr=False)    # attempt id -> run id

    @property
    def benchmark(self) -> str:
        return "ebench"

    @classmethod
    def load(cls, path: Path) -> "EBenchConfig":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v3" or data.get("adapter") != "ebench":
            raise ValueError("expected v3 EBench campaign")
        settings = data.get("benchmark_settings")
        if not isinstance(settings, dict):
            raise ValueError("benchmark_settings must be an object")
        for name in ("config_path", "task_name", "genmanip_seed", "source_commit", "client_root", "sim_env"):
            if not isinstance(settings.get(name), str) or not settings[name]:
                raise ValueError(f"EBench setting missing: {name}")
        if not CONFIG_PATH.fullmatch(settings["config_path"]):
            raise ValueError("EBench config_path must be ebench/<track>/<split>/<family> under configs/tasks (no .yml)")
        if not TASK_NAME.fullmatch(settings["task_name"]) or \
                settings["task_name"].split("/")[1] != settings["config_path"].split("/")[1]:
            raise ValueError("EBench task_name must be ebench/<track>/<name> on the config's track")
        if not SEED.fullmatch(settings["genmanip_seed"]):
            raise ValueError("EBench genmanip_seed must be GenManip's three-digit seed (000 .. num_test - 1)")
        if settings["source_commit"] != PINNED_GENMANIP_COMMIT:
            raise ValueError(f"GenManip source must be the unmodified pin {PINNED_GENMANIP_COMMIT}")
        if type(settings.get("native_step_limit")) is not int or settings["native_step_limit"] < 1:
            raise ValueError("EBench native_step_limit must be a positive integer (the task file's num_steps)")
        for name in ("physics_dt", "request_timeout"):
            if not _positive(settings.get(name)):
                raise ValueError(f"EBench {name} must be a positive number")
        if type(settings.get("sim_ready_seconds")) is not int or settings["sim_ready_seconds"] < 1:
            raise ValueError("EBench sim_ready_seconds must be a positive integer")
        if "meta_info_sha256" in settings and not _hex64(settings["meta_info_sha256"]):
            raise ValueError("EBench meta_info_sha256 must be the sha256 of the case's recorded layout")
        # Variables both GenManip-side processes get (the server and the genmanip-client one): PyTurboJPEG 2.2.0
        # needs libjpeg-turbo >= 3, which the pod keeps on the volume (ops/pod/45_ebench.sh), never in /usr.
        extra = settings.get("genmanip_environment", {})
        if not isinstance(extra, dict) or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
                                              or not isinstance(v, str) for k, v in extra.items()):
            raise ValueError("genmanip_environment must map variable names to strings")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        seeds = parse_seeds(data.get("seeds"))
        if "task_panel" not in data:
            raise ValueError("EBench campaigns bind one frozen task panel case (task_panel)")
        panel = load_case(data["task_panel"], "ebench")
        case = panel.case
        for key in ("config_path", "task_name", "genmanip_seed", "native_step_limit"):
            if case.get(key) != settings.get(key):
                raise ValueError(f"{key} differs from the frozen panel case {panel.case_id}")
        if seeds != (case.get("seed"),) or case.get("seed") != int(settings["genmanip_seed"]):
            raise ValueError("seeds must be exactly the frozen panel case seed, the GenManip seed as an integer")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        return cls(path, Path(data["benchmark_root"]).expanduser().resolve(),
                   Path(data["openwam_root"]).expanduser().resolve(), campaign_task(settings["task_name"]), seeds,
                   data["split"], settings, data.get("assets", {}), conditions, comparisons, panel,
                   tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])))

    @property
    def client_dir(self) -> Path:
        return self.openwam_root / "benchmarks/ebench"

    @property
    def bridge(self) -> Path:
        return (self.client_dir / "openwam2ebench_interface.py").resolve()

    @property
    def client_package(self) -> Path:
        """genmanip_client's package directory in the pinned genmanip-client checkout."""
        return Path(self.benchmark_settings["client_root"]).expanduser().resolve() / "src/genmanip_client"

    @property
    def server_source(self) -> Path:
        return (self.openwam_root / "openwam/deploy/server.py").resolve()

    @property
    def deploy_config(self) -> Path:
        return (self.openwam_root / "configs/deploy.yaml").resolve()

    @property
    def task_file(self) -> Path:
        return self.root / "configs/tasks" / (self.benchmark_settings["config_path"] + ".yml")

    def source_files(self) -> dict[str, Path]:
        """What the bridge loop loads, keyed as the client's effective report keys them."""
        files = {f"openwam:{name}": self.openwam_root / name for name in BRIDGE_FILES}
        files["openwam:loaded_bridge"] = self.bridge
        files.update({f"genmanip_client:{name}": self.client_package / name for name in CLIENT_FILES})
        return files

    def pinned_files(self) -> tuple[Path, ...]:
        extra = [self.root / name for name in GENMANIP_FILES] + [self.task_file]
        extra += [self.client_package / "vis_utils.py", self.client_dir / "policy_config.yml",
                  self.openwam_root / "scripts/deploy.py", self.openwam_root / "scripts/deploy.sh"]
        return (*self.source_files().values(), *extra, self.server_source, self.deploy_config)

    def freeze_shared(self) -> dict[str, Any]:
        files = {str(self.source_file): sha_file(self.source_file)}
        modules = [Path(__file__).parent / f"{name}.py" for name in EXECUTION_MODULES]
        for path in (*self.pinned_files(), *self.identity_files, *modules):
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        for name, expected in self.assets.items():
            path = Path(name).expanduser().resolve()
            if not path.is_file() or sha_file(path) != expected:
                raise ValueError(f"EBench asset record changed: {name}")
            files[str(path)] = expected
        files[str(self.panel.panel_path)] = self.panel.panel_sha256
        head = _git(self.root, "rev-parse", "HEAD").decode().strip()
        if head != self.benchmark_settings["source_commit"]:
            raise ValueError("GenManip checkout is not at the frozen source commit")
        diff = hashlib.sha256(_git(self.root, "diff", "--binary", "HEAD")).hexdigest()
        if diff != EMPTY_DIFF_SHA256:
            raise ValueError("GenManip checkout has tracked modifications; the campaign runs it unmodified")
        client_root = Path(self.benchmark_settings["client_root"]).expanduser().resolve()
        client_head = _git(client_root, "rev-parse", "HEAD").decode().strip()
        if client_head != PINNED_CLIENT_COMMIT:
            raise ValueError(f"genmanip-client checkout is at {client_head}, not EBench's pin {PINNED_CLIENT_COMMIT}")
        if hashlib.sha256(_git(client_root, "diff", "--binary", "HEAD")).hexdigest() != EMPTY_DIFF_SHA256:
            raise ValueError("genmanip-client checkout has tracked modifications")
        settings = task_file_settings(self.root, self.benchmark_settings["config_path"])
        if settings["task_name"] != self.benchmark_settings["task_name"]:
            raise ValueError(f"the task file evaluates {settings['task_name']!r}, not "
                             f"{self.benchmark_settings['task_name']!r}")
        if int(self.benchmark_settings["genmanip_seed"]) >= settings["num_test"]:
            raise ValueError(f"seed {self.benchmark_settings['genmanip_seed']} is not one of the task's "
                             f"{settings['num_test']} GenManip seeds")
        if settings["num_steps"] != self.benchmark_settings["native_step_limit"]:
            raise ValueError(f"native step limit {self.benchmark_settings['native_step_limit']} differs from the task "
                             f"file's num_steps {settings['num_steps']}")
        if abs(settings["physics_dt"] - float(self.benchmark_settings["physics_dt"])) > 1e-9:
            raise ValueError("physics_dt differs from the task file's")
        # What every attempt's client must have loaded: these hashes, not the files as they are at launch.
        self.frozen.clear()
        self.frozen.update(
            sources={key: files[str(path)] for key, path in self.source_files().items()},
            evaluator={name: files[str(Path(__file__).parent / name)] for name in EVALUATOR_MODULES},
            official_driver=files[str(self.bridge)], server=files[str(self.server_source)],
            deploy_config=files[str(self.deploy_config)],
            device=deploy_device(self.deploy_config.read_text(encoding="utf-8")))
        return {"files_sha256": files, "source_git_head": head, "source_tracked_diff_sha256": diff,
                "client_git_head": client_head, "task_settings": settings,
                "config_sha256": files[str(self.source_file)]}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("EBench conditions name the OpenWAM checkpoint directory the server loads")
        for name in ("config.yaml", "normalization_stats.npy"):
            files[str(directory / name)] = sha_file(directory / name)
        weights = sorted(directory.glob("*.safetensors"))
        if not weights:
            raise FileNotFoundError("checkpoint has no safetensors weights")
        for path in weights:
            files[str(path)] = _sha_once(path)
        observed = hashlib.sha256("".join(files[str(p)] for p in weights).encode()).hexdigest()
        if condition.model.get("checkpoint_sha256") != observed:
            raise ValueError("checkpoint weight identity differs from frozen condition")
        if condition.model.get("normalization_sha256") != files[str(directory / "normalization_stats.npy")]:
            raise ValueError("normalizer identity differs from frozen condition")
        policy_config = condition.configuration.get("policy_config")
        if policy_config:
            path = Path(policy_config).expanduser().resolve()
            files[str(path)] = sha_file(path)
        return {"files_sha256": files, "checkpoint_weight_set_sha256": observed, "compute": condition.compute}

    def scenario(self, seed: int, condition_id: str) -> ScenarioSpec:
        condition = self.conditions[condition_id]
        settings = self.benchmark_settings
        return ScenarioSpec(
            benchmark="ebench", task=self.task, seed=seed,
            reset={"config_path": settings["config_path"], "task_name": settings["task_name"],
                   "genmanip_seed": settings["genmanip_seed"], "native_step_limit": settings["native_step_limit"],
                   "physics_dt": settings["physics_dt"], "panel_case": self.panel.case_id,
                   "simulator": "GenManip local evaluation server (ray_eval_server.py), one seed"},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract(representation="GenManip ee_pose action: per arm xyz, quaternion, two finger "
                                                 "targets; base_motion",
                                  fields=tuple(condition.inputs["action_fields"]),
                                  frame="each arm's own base frame (Lift2 fl/fr base_link), solved by cuRobo IK on "
                                        "the server; base_motion relative to the robot base",
                                  units="metres; unit quaternion wxyz; finger targets in metres (0.044 open); "
                                        "base_motion [dx m, dy m, dyaw deg], clipped by GenManip to 0.015 m and 1 deg",
                                  limits=condition.inputs["action_limits"],
                                  max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("GenManip metric success (score 1)", "task file num_steps",
                                 "GenManip invalid robot state (score 0)", "wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "EBenchScenario":
        return EBenchScenario(self)

    def make_judge(self) -> "EBenchJudge":
        return EBenchJudge(self)


def run_id(config: EBenchConfig, plan: AttemptPlan) -> str:
    """The run id of the attempt's execution in this campaign process (set when it was launched)."""
    run = config.runs.get(plan.attempt_id)
    if not run:
        raise ValueError(f"no execution of {plan.attempt_id} was launched in this campaign process")
    return run


def run_dir(config: EBenchConfig, run: str) -> Path:
    """`IsaacWorkerPool._save_final_result`: saved/eval_results/<benchmark>/<run id> under the GenManip checkout."""
    return config.root / "saved/eval_results/ebench" / run


def _python(prefix: str) -> Path:
    return Path(prefix).expanduser() / "bin/python"


def _weights(directory: Path | None) -> list[Path]:
    return sorted(directory.glob("checkpoint_step_*.safetensors")) if directory and directory.is_dir() else []


def _pinned_entry(cfg: Mapping[str, Any]) -> str | None:
    """The frozen OEH config's hash of the `oeh_policy/ebench_entry.py` the client must import."""
    files = cfg.get("identity_files") if isinstance(cfg.get("identity_files"), dict) else {}
    found = [digest for path, digest in files.items() if Path(path).as_posix().endswith("/oeh_policy/ebench_entry.py")]
    return found[0] if len(found) == 1 else None


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class EBenchScenario:
    crash_markers = CRASH_MARKERS

    def __init__(self, config: EBenchConfig):
        self.config = config

    def runtime_key(self, plan: AttemptPlan, run: str) -> str:
        """The OEH runtime's directory name (`EBENCH_RUN_ID`): the run id, unique per campaign output too."""
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run: str) -> list[Path]:
        """GenManip result and OEH runtime directories already named after this execution."""
        paths = [run_dir(self.config, run)]
        if plan.condition.policy.kind == "oeh":
            output = (self._oeh_config(plan.condition)[1] or {}).get("output")
            if isinstance(output, str) and output:
                paths.append(Path(output).resolve() / self.runtime_key(plan, run))
        return [path for path in paths if path.exists()]

    @staticmethod
    def review_issues(review: Mapping[str, Any]) -> list[str]:
        """The review teacher runs in the client process, whose transport reads the credential file the config names
        (a path; never opened here)."""
        teacher = review.get("teacher") if isinstance(review.get("teacher"), dict) else {}
        files = [teacher[key] for key in TEACHER_CREDENTIAL_FILES if key in teacher]
        if not files:
            return [f"the review teacher names none of {list(TEACHER_CREDENTIAL_FILES)}"]
        return [f"the review teacher's credential file {path!r} does not exist on this host" for path in files
                if not isinstance(path, str) or not Path(path).is_file()]

    def _oeh_config(self, condition: ConditionSpec) -> tuple[Path | None, dict[str, Any] | None, str | None]:
        value = condition.configuration.get("policy_config")
        if not isinstance(value, str) or not value or value.startswith("FILL_"):
            return None, None, "OEH condition must freeze configuration.policy_config"
        path = Path(value).expanduser().resolve()
        try:
            return path, json.loads(path.read_text(encoding="utf-8")), None
        except (OSError, json.JSONDecodeError) as exc:
            return path, None, f"frozen OEH policy config unreadable: {exc}"

    def preflight(self, plan: AttemptPlan) -> list[str]:
        c, condition = self.config, plan.condition
        policy, settings = condition.policy, c.benchmark_settings
        issues = []
        if not c.panel.complete:
            issues.append("task panel is not frozen for every benchmark it covers; no episode may run before it is")
        if not c.assets:
            issues.append("the EBench asset record (task layouts, scenes) must be frozen under assets")
        layout = c.root / "saved/tasks" / settings["task_name"] / settings["genmanip_seed"] / "meta_info.pkl"
        if "meta_info_sha256" not in settings:
            issues.append("benchmark_settings.meta_info_sha256 must freeze the case's recorded layout")
        elif not layout.is_file() or sha_file(layout) != settings["meta_info_sha256"]:
            issues.append(f"the case's recorded layout {layout} is missing or differs from meta_info_sha256")
        for path in c.pinned_files():
            if not path.is_file():
                issues.append(f"missing pinned GenManip/genmanip-client/OpenWAM source: {path}")
        if not os.access(c.root, os.W_OK):
            issues.append("the GenManip checkout must be writable: its server writes saved/eval_results/")
        if policy.kind not in CLIENT_MODULES:
            issues.append("EBench policy.kind must be openwam_direct or oeh")
        if policy.policy_dir != c.client_dir:
            issues.append("policy.dir must be the pinned OpenWAM benchmarks/ebench directory")
        for label, prefix in (("OpenWAM server env (policy.env)", policy.policy_env),
                              ("bridge client env (policy.eval_env)", policy.eval_env),
                              ("GenManip simulator env (benchmark_settings.sim_env)", settings["sim_env"])):
            if not os.access(_python(prefix), os.X_OK):
                issues.append(f"{label} has no bin/python")
        directory = policy.checkpoint_dir
        if len(_weights(directory)) != 1 or not all(
                (directory / name).is_file() for name in ("config.yaml", "normalization_stats.npy")):
            issues.append("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                          "checkpoint_step_*.safetensors")
        if set(plan.scenario.permitted_observations) != set(FIELDS):
            issues.append("permitted observations must be exactly the released bridge's vision, state and instruction")
        if tuple(condition.inputs.get("action_fields") or ()) != ACTION_FIELDS:
            issues.append(f"action fields must be GenManip's ee_pose layout {list(ACTION_FIELDS)}")
        if condition.inputs.get("action_limits") != ACTION_LIMITS:
            issues.append(f"action limits must be the native contract {ACTION_LIMITS}")
        budgets = condition.budgets
        if budgets.get("max_chunk_steps") != 1:
            issues.append("the released bridge submits one action per observation: max_chunk_steps must be 1")
        wall, ready = budgets.get("wall_seconds"), budgets.get("server_ready_seconds")
        if type(wall) is not int or wall < 1 or type(ready) is not int or not 0 < ready < wall:
            issues.append("wall_seconds and server_ready_seconds (< wall_seconds) must be positive integers")
        if not settings["sim_ready_seconds"] < (wall if type(wall) is int else 0):
            issues.append("sim_ready_seconds must be below wall_seconds")
        compute = condition.compute
        if any(type(compute.get(key)) is not int or compute[key] < 0 for key in ("policy_gpu", "env_gpu")):
            issues.append("frozen policy_gpu/env_gpu indices")
        serving_issues = serving.static_issues(compute, "official")
        issues.extend(serving_issues)
        if serving.is_shared(compute) and not serving_issues:
            issues.extend(serving.live_issues(compute, self.expected_policy_runtime(plan), "official",
                                              server_sha256=self.config.frozen.get("server")))
        if any(_unfilled(compute.get(key)) for key in COMPUTE_IDENTITY):
            issues.append("compute device, driver, simulator and environment identities must be frozen")
        if any(isinstance(value, str) and value.startswith("FILL_") for value in condition.model.values()):
            issues.append("model identity has unresolved placeholder")
        if any(isinstance(value, str) and value.startswith("FILL_") for value in condition.configuration.values()):
            issues.append("configuration has an unresolved placeholder")
        if not _hex64(condition.model.get("checkpoint_sha256")) or not _hex64(condition.model.get("normalization_sha256")):
            issues.append("checkpoint weight-set and normalizer sha256 must be frozen")
        if condition.model.get("gpt_model_id"):
            issues.append("EBench has no hybrid condition: model.gpt_model_id must be absent")
        if condition.model.get("teacher_model_id"):
            for name in ("teacher_model_id", "teacher_provider", "teacher_inputs", "usage_source"):
                if not condition.model.get(name):
                    issues.append(f"model identity missing {name}")
            if policy.kind != "oeh":
                issues.append("only the review OEH condition has a teacher: model.teacher_model_id must be absent")
        required = {"native_result", "initial_observation", "proposed_actions", "runner_log"}
        if policy.kind == "oeh":
            required.update({"executed_actions", "oeh_admission", "oeh_receipt"})
        if required - set(condition.evidence_requirements):
            issues.append(f"EBench evidence requirements missing: {sorted(required - set(condition.evidence_requirements))}")
        if policy.kind == "oeh":
            issues.extend(self._oeh_issues(plan))
        return issues

    def _oeh_issues(self, plan: AttemptPlan) -> list[str]:
        """The frozen OEH policy config must name exactly this campaign's case, sources and weights."""
        c, condition = self.config, plan.condition
        settings = c.benchmark_settings
        path, cfg, error = self._oeh_config(condition)
        if error:
            return [error]
        issues = []
        reference = condition.configuration.get("configuration_ref")
        if reference and not _unfilled(reference) and reference != sha_file(path):
            issues.append("configuration_ref differs from the frozen OEH policy config's sha256")
        if cfg.get("schema") != "oeh.policy.v1" or cfg.get("benchmark") != "ebench":
            issues.append("OEH policy config must be an oeh.policy.v1 EBench configuration")
        embodiment = cfg.get("embodiment")
        name = embodiment.get("profile", embodiment.get("name")) if isinstance(embodiment, dict) else embodiment
        if name != EMBODIMENT:
            issues.append(f"OEH embodiment profile must be {EMBODIMENT} for EBench")
        if cfg.get("mode") != "review" or "ebench" not in reviewable():
            issues.append("EBench runs OEH's review condition only (mode review)")
        review = cfg.get("review") if isinstance(cfg.get("review"), dict) else {}
        teacher_model = (review.get("teacher") or {}).get("model")
        if condition.model.get("teacher_model_id") != teacher_model:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher_model!r}")
        issues.extend(self.review_issues(review))
        native = cfg.get("ebench") if isinstance(cfg.get("ebench"), dict) else {}
        expected = {"config_path": settings["config_path"], "task_name": settings["task_name"],
                    "seed": settings["genmanip_seed"], "send_state": True}
        for key, value in expected.items():
            if native.get(key) != value:
                issues.append(f"OEH policy config ebench.{key} differs from the campaign")
        if abs(float(native.get("physics_dt") or 0) - float(settings["physics_dt"])) > 1e-9:
            issues.append("OEH policy config ebench.physics_dt differs from the campaign")
        if "host" in native or "port" in native or "url" in native or "token" in native:
            issues.append("OEH policy config must not pin a server address or token")
        output = cfg.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            issues.append("OEH policy config output must be an absolute path")
        paths = {"root": c.root, "openwam_root": c.openwam_root, "official_bridge_path": c.bridge}
        directory = condition.policy.checkpoint_dir
        weights = _weights(directory)
        if len(weights) == 1:
            paths["checkpoint_file"] = weights[0]
            paths["normalization_file"] = directory / "normalization_stats.npy"
            paths["checkpoint_config"] = directory / "config.yaml"
        for key, value in paths.items():
            if not native.get(key) or Path(native[key]).expanduser().resolve() != value.resolve():
                issues.append(f"OEH policy config ebench.{key} differs from the campaign")
        if native.get("source_commit", PINNED_GENMANIP_COMMIT) != settings["source_commit"]:
            issues.append("OEH policy config names another GenManip source commit")
        if cfg.get("native_step_limit") != settings["native_step_limit"]:
            issues.append("OEH policy config step limit differs from the campaign")
        if cfg.get("checkpoint_sha256") is None or \
                hashlib.sha256(str(cfg.get("checkpoint_sha256")).encode()).hexdigest() != \
                condition.model.get("checkpoint_sha256"):
            issues.append("OEH policy config checkpoint differs from the condition's weight set")
        if cfg.get("normalization_sha256") != condition.model.get("normalization_sha256"):
            issues.append("OEH policy config normalizer differs from the condition")
        if not Path(str(cfg.get("kernel", ""))).is_file():
            issues.append("OEH kernel named by the policy config is missing")
        if _pinned_entry(cfg) is None:
            issues.append("OEH policy config does not pin oeh_policy/ebench_entry.py in identity_files")
        return issues

    def ckpt_config(self, plan: AttemptPlan) -> Path:
        """The served checkpoint's config.yaml, which the released bridge verifies at startup (`--ckpt-config`)."""
        return (plan.condition.policy.checkpoint_dir / "config.yaml").resolve()

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the client must report the bridge loop runs with; it refuses to run otherwise."""
        c, settings, frozen = self.config, self.config.benchmark_settings, self.config.frozen
        if not frozen:
            raise ValueError("EBench sources were not frozen in this campaign run")
        kind = plan.condition.policy.kind
        if kind == "oeh":
            module_sha256 = _pinned_entry(self._oeh_config(plan.condition)[1] or {})
        else:
            module_sha256 = frozen["official_driver"]
        ckpt = self.ckpt_config(plan)
        # The policy server's host: the attempt's own loopback server, or a shared session's host, which the lease
        # decides (per-attempt transport, recorded but not frozen, as the port always is).
        south = {} if serving.is_shared(plan.condition.compute) else {"south_host": HOST}
        return {"config_path": settings["config_path"], "task_name": settings["task_name"],
                "seed": settings["genmanip_seed"], "run_id": run_id(c, plan), "worker_id": WORKER,
                "online_token": False, "url_host": HOST, **south,
                "request_timeout": float(settings["request_timeout"]), "send_state": True, "save_process": False,
                "client_reinit_retries": 0, "ckpt_config": str(ckpt),
                "ckpt_config_sha256": sha_file(ckpt) if ckpt.is_file() else None,
                "files_sha256": dict(frozen["sources"]), "cwd": str(c.openwam_root),
                "evaluator_sha256": dict(frozen["evaluator"]),
                "policy_module": {"name": DRIVERS.get(kind), "sha256": module_sha256}}

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition (deploy.sh defaults)."""
        c, policy, frozen = self.config, plan.condition.policy, self.config.frozen
        if not frozen:
            raise ValueError("EBench sources were not frozen in this campaign run")
        weights = _weights(policy.checkpoint_dir)
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": weights[0].name if len(weights) == 1 else None,
                "device": frozen["device"], "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": frozen["deploy_config"], "server_args": copy.deepcopy(SERVER_DEFAULTS)}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark: the arguments every EBench condition's own server gets
        (`deploy.sh`'s), so the engine is built exactly as an exclusive attempt's would be. GenManip stays with the
        attempt (its own server on the attempt's env_gpu)."""
        c, policy = self.config, condition.policy
        weights = _weights(policy.checkpoint_dir)
        if len(weights) != 1:
            raise ValueError(f"expected one checkpoint_step_*.safetensors in {policy.checkpoint_dir}")
        official = ["--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                    "--ckpt-name", weights[0].name, "--host", HOST, "--port", "{port}"]
        return {"python": str(_python(policy.policy_env)), "openwam_root": str(c.openwam_root),
                "server_sha256": sha_file(c.server_source), "official": official, "cwd": str(c.openwam_root),
                "env": {"PYTHONUNBUFFERED": "1"}}

    def launch(self, plan: AttemptPlan, run: str, sidecar: Path) -> LaunchSpec:
        c, condition = self.config, plan.condition
        policy, settings, compute = condition.policy, c.benchmark_settings, condition.compute
        c.runs[plan.attempt_id] = run
        native = {"config_path": settings["config_path"], "task_name": settings["task_name"],
                  "seed": settings["genmanip_seed"], "run_id": run, "bridge_path": str(c.bridge),
                  "openwam_root": str(c.openwam_root), "ckpt_config": str(self.ckpt_config(plan)),
                  "request_timeout": float(settings["request_timeout"])}
        client_env = {**dict(settings.get("genmanip_environment") or {}),
                      "PYTHONUNBUFFERED": "1", "OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id,
                      SETTINGS_ENV: json.dumps(native, sort_keys=True),
                      "GENMANIP_RESULT_DIR": str(plan.output / CLIENT_RESULTS),
                      runtime_config.EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True)}
        codex_variables = {codex_quota.CODEX_HOME_ENV}
        if policy.kind == "oeh":
            path, _, _ = self._oeh_config(condition)
            internal = {**condition.configuration, "policy_config": str(path)}
            client_env.update({"OEH_POLICY_CONFIG": str(path), "EBENCH_RUN_ID": self.runtime_key(plan, run),
                               "OEH_EVAL_INTERNAL_CONFIG": json.dumps(internal, sort_keys=True)})
        private = {"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG", "EBENCH_RUN_ID", SETTINGS_ENV,
                   runtime_config.EXPECTED_ENV, "GENMANIP_RESULT_DIR"}
        weights = _weights(policy.checkpoint_dir)
        server = [str(_python(policy.policy_env)), "-m", "oeh_eval.ebench_server",
                  "--openwam-root", str(c.openwam_root), "--server-sha256", c.frozen["server"], "--",
                  "--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                  "--ckpt-name", weights[0].name, "--host", HOST, "--port", "{port}"]
        sim = [str(_python(settings["sim_env"])), "-m", "oeh_eval.ebench_sim", "--root", str(c.root),
               "--report", str(plan.output / SIM_REPORT), "--config-path", submitted_path(settings["config_path"]),
               "--task-name", settings["task_name"], "--seed", settings["genmanip_seed"], "--run-id", run, "--",
               "--host", HOST, "--port", "{port}", *SIM_FLAGS]
        spec = {
            "schema": ebench_launch.SCHEMA, "attempt_id": run, "condition": condition.id, "kind": policy.kind,
            "output": str(plan.output), "teardown_seconds": 10,
            "server": {"argv": server, "cwd": str(c.openwam_root), "log": "policy-server.log",
                       "ready_seconds": condition.budgets["server_ready_seconds"],
                       "environment": {"CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1",
                                       "OEH_EVAL_EVENTS": str(sidecar),
                                       runtime_config.EXPECTED_POLICY_ENV:
                                           json.dumps(self.expected_policy_runtime(plan), sort_keys=True)},
                       "unset": sorted(codex_variables | private)},
            # The simulator's output goes to runner.log (the campaign's crash watch reads it, as RoboDojo's).
            "sim": {"argv": sim, "cwd": str(c.root), "ready_seconds": settings["sim_ready_seconds"],
                    "environment": {"CUDA_VISIBLE_DEVICES": str(compute["env_gpu"]), "PYTHONUNBUFFERED": "1",
                                    **dict(settings.get("genmanip_environment") or {})},
                    "unset": sorted(codex_variables | private | {"OEH_EVAL_EVENTS",
                                                                 runtime_config.EXPECTED_POLICY_ENV})},
            "client": {"python": str(_python(policy.eval_env)), "module": CLIENT_MODULES[policy.kind],
                       "prefix": [], "cwd": str(c.openwam_root), "environment": client_env,
                       "unset": sorted((codex_variables | private | {runtime_config.EXPECTED_POLICY_ENV})
                                       - set(client_env) - ({codex_quota.CODEX_HOME_ENV}
                                                            if policy.kind == "oeh" else set()))},
        }
        if serving.is_shared(compute):  # the launcher leases a session of the service instead of starting the server
            spec["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute), compute["policy_gpu"])),
                               "attempt": run}  # unique per execution: two cases may share task, seed, arm
        spec_path = plan.output / LAUNCH_SPEC
        atomic_json(spec_path, spec)
        return LaunchSpec((sys.executable, "-m", "oeh_eval.ebench_launch", str(spec_path)), c.openwam_root,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id},
                          int(condition.budgets["wall_seconds"]))

    def result_path(self, plan: AttemptPlan, run: str) -> Path | None:
        """The episode's `result_info.json` GenManip wrote under this execution's run id (the simulator report names
        the directory; GenManip's default otherwise)."""
        settings = self.config.benchmark_settings
        report = _json(plan.output / SIM_REPORT)
        directory = Path(report["result_info_dir"]) if isinstance(report, dict) and report.get("result_info_dir") \
            else run_dir(self.config, run) / settings["task_name"] / settings["genmanip_seed"]
        path = directory / "result_info.json"
        return path if path.is_file() else None

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The evaluator's record of every native step must match the native count, and OEH's receipts."""
        sidecar, native = plan.output / "policy-events.jsonl", plan.output / NATIVE_EPISODE
        try:
            steps = json.loads(native.read_text(encoding="utf-8")).get("native_steps")
            rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError, AttributeError):
            return []
        payloads = {kind: [row["payload"] for row in rows if isinstance(row, dict) and row.get("kind") == kind
                           and isinstance(row.get("payload"), dict)]
                    for kind in ("native_step_completed", "action_proposed", "action_executed", "observation")}
        completed = payloads["native_step_completed"]
        issues = []
        if type(steps) is not int or [row.get("index") for row in completed] != list(range(steps)) or any(
                not row.get("terminal") and (type(row.get("timestep_before")) is not int or
                                             row.get("timestep_after") != row["timestep_before"] + 1)
                for row in completed) or sum(bool(row.get("terminal")) for row in completed) != 1 or \
                not completed[-1].get("terminal"):
            issues.append("the evaluator's native step records differ from the native step count")
        if len(payloads["observation"]) != len(completed):
            issues.append("the evaluator recorded another number of observations than native steps")
        submitted = [row.get("sha256") for row in completed]
        expected = "action_executed" if plan.condition.policy.kind == "oeh" else "action_proposed"
        if [row.get("sha256") for row in payloads[expected]] != submitted:
            issues.append(f"native steps differ from the recorded {expected} actions")
        return issues

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        evidence = {"ebench_launch": plan.output / LAUNCH_SPEC, "launcher_report": plan.output / "launcher.json",
                    "policy_server_log": plan.output / "policy-server.log",
                    "genmanip_case_report": plan.output / SIM_REPORT}
        run = self.config.runs.get(plan.attempt_id)
        if run:
            evidence["native_job_result"] = run_dir(self.config, run) / "result.json"
        if plan.condition.policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(plan.condition)
            evidence["oeh_policy_config"] = path
            if cfg and run and isinstance(cfg.get("output"), str) and cfg["output"]:
                runtime = Path(cfg["output"]).resolve() / self.runtime_key(plan, run) / str(cfg.get("mode"))
                evidence.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return {name: path for name, path in evidence.items() if path is not None}


class EBenchJudge:
    """Success is GenManip's episode result as its server returned it (`sr`, 1 exactly when the score is 1); the score
    is kept beside it. `result_info.json`, the job's `result.json` and the runner log must agree."""

    def __init__(self, config: EBenchConfig):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        native_path = plan.output / NATIVE_EPISODE
        if not native_path.is_file():
            return NativeOutcome(False, False, None, None, None, None,
                                 "EBench native episode record (native-episode.json) missing")
        try:
            success, score, layout = self._check(plan, json.loads(native_path.read_text(encoding="utf-8")),
                                                 result_path)
            return NativeOutcome(True, True, success, score, layout, native_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return NativeOutcome(False, False, None, None, None, native_path, f"native EBench result invalid: {exc}")

    def _check(self, plan: AttemptPlan, data: dict[str, Any], result_path: Path | None) -> tuple[bool, float, str]:
        c, settings = self.config, self.config.benchmark_settings
        run = run_id(c, plan)
        task, seed = settings["task_name"], settings["genmanip_seed"]
        episode_id = os.path.join("ebench", run, task, seed)
        expected = {"schema": NATIVE_SCHEMA, "config_path": settings["config_path"], "task_name": task, "seed": seed,
                    "run_id": run, "expected_episode_id": episode_id, "episode_id": episode_id,
                    "cwd": str(c.openwam_root)}
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"native episode {key} is {data.get(key)!r}, expected {value!r}")
        resets = data.get("resets")
        if not isinstance(resets, list) or len(resets) != 1 or resets[0].get("episode_id") != episode_id or \
                resets[0].get("timestep") != 0:
            raise ValueError("one GenManip episode, the case's, starting at timestep 0, is required")
        terminal = data.get("terminal")
        if not isinstance(terminal, dict) or terminal.get("done") is not True or terminal.get("lock_lost") or \
                terminal.get("obs_after") is not None:
            raise ValueError("GenManip did not end the job after the case's episode (done, no further observation)")
        result = terminal.get("episode_result")
        if not isinstance(result, dict):
            raise ValueError("GenManip returned no episode result (its post-processing gave no score)")
        score, sr = result.get("score"), result.get("sr")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"episode score {score!r} is not a finite number")
        if sr not in (0.0, 1.0) or sr != (1.0 if abs(score - 1) < 1e-6 else 0.0):
            raise ValueError(f"episode success {sr!r} is not GenManip's rule for score {score!r}")
        for key, value in (("episode_id", episode_id), ("task_name", task), ("seed", seed)):
            if result.get(key) != value:
                raise ValueError(f"episode result {key} is {result.get(key)!r}, expected {value!r}")
        metric = terminal.get("metric")
        key = f"(1/1){task}"
        if not isinstance(metric, dict) or set(metric) != {key} or metric[key].get("score") != score or \
                metric[key].get("sr") != sr:
            raise ValueError(f"the job's metric {metric!r} is not this one episode's {key}")
        steps = data.get("native_steps")
        if type(steps) is not int or not 0 < steps <= settings["native_step_limit"]:
            raise ValueError("native step count is outside 1 .. the task's num_steps")
        timesteps = data.get("observed_timesteps") or {}
        if data.get("observations") != steps or timesteps.get("first") != 0 or \
                timesteps.get("last") != steps - 1 or timesteps.get("consecutive") is not True:
            raise ValueError("the driver was not given one consecutive observation per native step from timestep 0")
        report = self._check_sim_report(plan, run)
        self._check_result_info(result_path, report, score, sr)
        self._check_job_result(run, key, score, sr)
        self._check_log(plan, steps)
        sha = report.get("meta_info_sha256")
        if settings.get("meta_info_sha256") and sha != settings["meta_info_sha256"]:
            raise ValueError(f"GenManip loaded the layout {sha!r}, not the frozen meta_info_sha256")
        return sr == 1.0, float(score), f"{task}/{seed}" + (f"@meta_info:{sha}" if sha else "")

    def _check_sim_report(self, plan: AttemptPlan, run: str) -> dict[str, Any]:
        settings = self.config.benchmark_settings
        report = _json(plan.output / SIM_REPORT)
        if not isinstance(report, dict):
            raise ValueError(f"GenManip case report {SIM_REPORT} missing or unreadable")
        task, seed = settings["task_name"], settings["genmanip_seed"]
        expected = {"config_path": submitted_path(settings["config_path"]), "task_name": task, "seed": seed,
                    "run_id": run, "benchmark_id": "ebench", "num_steps": settings["native_step_limit"],
                    "args_num_steps": None, "save_process": False, "queued": {task: [seed]},
                    "num_test_counted": {task: 1}, "cwd": str(self.config.root)}
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"GenManip case report {key} is {report.get(key)!r}, expected {value!r}")
        return report

    @staticmethod
    def _check_result_info(result_path: Path | None, report: Mapping[str, Any], score: float, sr: float) -> None:
        if result_path is None:
            raise ValueError("GenManip result_info.json missing")
        if Path(result_path).resolve().parent != Path(str(report.get("result_info_dir"))).resolve():
            raise ValueError("result_info.json is not under this execution's episode directory")
        info = json.loads(Path(result_path).read_text(encoding="utf-8"))
        if info.get("score") != score or info.get("success_rate") != int(sr):
            raise ValueError(f"result_info.json (score {info.get('score')!r}, success_rate "
                             f"{info.get('success_rate')!r}) disagrees with the episode result")

    def _check_job_result(self, run: str, key: str, score: float, sr: float) -> None:
        path = run_dir(self.config, run) / "result.json"
        data = _json(path)
        if not isinstance(data, dict) or set(data) != {key} or data[key].get("score") != score or \
                data[key].get("sr") != sr:
            raise ValueError(f"the job's result.json {data!r} is not this one finished episode's {key}")

    @staticmethod
    def _check_log(plan: AttemptPlan, steps: int) -> None:
        text = (plan.output / "runner.log").read_text(errors="replace", encoding="utf-8")
        found = re.findall(r"run complete: (\d+) episodes, (\d+) steps bridged", text)
        if found != [("1", str(steps))]:
            raise ValueError(f"runner log must show the released loop's `run complete: 1 episodes, {steps} steps "
                             f"bridged`, found {found}")
