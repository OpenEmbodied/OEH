"""RoboTwin 2.0 adapter: every condition runs the pinned `script/eval_policy.py` @0aeea2d loop.

An attempt is two processes started by `oeh_eval.robotwin_launch`: OpenWAM's WebSocket policy
server (OpenWAM env, released RoboTwin-Full checkpoint, `oeh_eval.robotwin_server`, the same in
every condition) and the RoboTwin client (RoboTwin env), which enters the pinned loop through
OpenWAM's released `eval_policy_wrapper.py` with `ROBOTWIN_TEST_NUM=1`. Condition 1 uses OpenWAM's
official client (`policy_name` `openwam2robotwin_interface`, `oeh_eval.robotwin_client`); OEH
conditions use `oeh_policy.robotwin_entry` (`oeh_policy.robotwin_runner`) with their frozen OEH
policy config, so the hybrid and review conditions are the fast one with another config (plus, for the
hybrid, its Codex login directory, handed to the client process only). The native judgment is the per-episode success
count the evaluator-side runner captured from `eval_policy()` (`native-episode.json`);
`_result.txt`, which divides it by `main`'s local `test_num = 100`, and the runner log are
cross-checked against it. Each execution's native result directory
(`eval_result/.../{ckpt_setting}`) and OEH runtime directory are named after its run id, so an
interrupted execution's leftovers are never read as a later one's.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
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
from . import codex_quota, robotwin_launch, runtime_config, serving
# The OpenWAM server's defaults and device rule, shared with EBench: moved to the bench.adapter common layer (plugin
# protocol R1.3), re-exported here for the old import path.
from .bench_common.openwam_server import SERVER_DEFAULTS, deploy_device  # noqa: F401
from .robotwin_client import (EVALUATOR_MODULES, KEPT_SEED_ENV, NATIVE_EPISODE, NATIVE_SCHEMA, OEH_POLICY,
                              OFFICIAL_POLICY, WRAPPER_ENV)
from .robotwin_evidence import FIELDS

PINNED_ROBOTWIN_COMMIT = "0aeea2d669c0f8516f4d5785f0aa33ba812c14b4"
EMPTY_DIFF_SHA256 = hashlib.sha256(b"").hexdigest()
EE16_FIELDS = ("left_xyz", "left_quat_wxyz", "left_gripper", "right_xyz", "right_quat_wxyz", "right_gripper")
EMBODIMENT = "dual_arm_ee16"
CLIENT_MODULES = {"openwam_direct": "oeh_eval.robotwin_client", "oeh": "oeh_policy.robotwin_runner"}
POLICY_NAMES = {"openwam_direct": OFFICIAL_POLICY, "oeh": OEH_POLICY}
COMPUTE_IDENTITY = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                    "policy_env_identity", "sim_env_identity")
# Where a review teacher's transport reads its credentials (oeh_policy.contracts.TEACHER_CREDENTIALS): a path only.
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
RESULT_TXT = "_result.txt"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HOST = robotwin_launch.HOST
# The oeh_eval modules a RoboTwin attempt executes (runner, sealing, Codex quota gate, this adapter, its
# launcher, server entry, client hooks and evidence). Reporting (report, tables, figures, matrix) stays out
# of the campaign identity, and so does the bench row (robotwin_provider, robotwin_emit: compile time only).
# libero_openwam and libero_official left the list with B2: since B1 the server entry runs bench_common's copy.
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "robotwin", "robotwin_launch", "robotwin_server",
                     "robotwin_client", "robotwin_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/evidence", "bench_common/launch",
                     "bench_common/openwam_server")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def flat_int_yaml(path: Path) -> dict[str, int]:
    """A `task: int` mapping (`_eval_step_limit.yml`, OpenWAM `step_limits.yml`); anything else is refused."""
    values: dict[str, int] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_]+)\s*:\s*(-?\d+)", line)
        if not match:
            raise ValueError(f"{path.name}:{number} is not a `task: int` line")
        values[match[1]] = int(match[2])
    return values


_HASHES: dict[tuple[str, int, int], str] = {}


def _sha_once(path: Path) -> str:
    """Hash a file once per campaign process: every condition freezes the same 24 GB checkpoint."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = sha_file(path)
    return _HASHES[key]


def _unfilled(value: Any) -> bool:
    return not value or (isinstance(value, str) and value.startswith("FILL_"))


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


@dataclass(frozen=True)
class RoboTwinConfig:
    source_file: Path
    root: Path
    openwam_root: Path
    task: str
    seeds: tuple[int, ...]
    split: str
    benchmark_settings: Mapping[str, Any]
    assets: Mapping[str, str]
    conditions: Mapping[str, ConditionSpec]
    comparisons: tuple[ComparisonSpec, ...]
    panel: PanelCase
    identity_files: tuple[Path, ...] = ()
    frozen: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)  # set by freeze_shared
    # attempt id -> run id of its current execution; shared by the scenario and the judge
    runs: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

    @property
    def benchmark(self) -> str:
        return "robotwin"

    @classmethod
    def load(cls, path: Path) -> "RoboTwinConfig":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v3" or data.get("adapter") != "robotwin":
            raise ValueError("expected v3 RoboTwin campaign")
        settings = data.get("benchmark_settings")
        if not isinstance(settings, dict):
            raise ValueError("benchmark_settings must be an object")
        for name in ("task_name", "task_config", "instruction_type", "source_commit"):
            if not isinstance(settings.get(name), str) or not settings[name]:
                raise ValueError(f"RoboTwin setting missing: {name}")
        task = settings["task_name"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError("RoboTwin task_name must match single_eval.sh's [A-Za-z0-9_]+")
        if settings["task_config"] not in {"demo_clean", "demo_randomized"}:
            raise ValueError("RoboTwin task_config must be demo_clean or demo_randomized (single_eval.sh)")
        if settings["instruction_type"] not in {"seen", "unseen"}:
            raise ValueError("RoboTwin instruction_type must be seen or unseen")
        if settings["source_commit"] != PINNED_ROBOTWIN_COMMIT:
            raise ValueError(f"RoboTwin source must be the unmodified pin {PINNED_ROBOTWIN_COMMIT}")
        if type(settings.get("native_step_limit")) is not int or settings["native_step_limit"] < 1:
            raise ValueError("RoboTwin native_step_limit must be a positive integer")
        if settings.get("test_num") != 1:
            raise ValueError("RoboTwin campaigns run one native episode per attempt (test_num 1)")
        camera = settings.get("camera")
        if not isinstance(camera, dict) or not {"head_camera_type", "wrist_camera_type", "head", "wrist"} <= set(camera):
            raise ValueError("RoboTwin camera settings must freeze camera types and their pinned sizes")
        prefix = settings.get("client_prefix", [])
        if not isinstance(prefix, list) or not all(isinstance(item, str) and item for item in prefix):
            raise ValueError("client_prefix must be a list of argv words")
        if type(settings.get("planner_fallback", False)) is not bool:
            raise ValueError("planner_fallback must be a boolean")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        seeds = parse_seeds(data.get("seeds"))
        if "task_panel" not in data:
            raise ValueError("RoboTwin campaigns bind one frozen task panel case (task_panel)")
        panel = load_case(data["task_panel"], "robotwin")
        case = panel.case
        for key in ("task_name", "task_config", "instruction_type", "native_step_limit"):
            if case.get(key) != settings.get(key):
                raise ValueError(f"{key} differs from the frozen panel case {panel.case_id}")
        if seeds != (case.get("seed"),):
            raise ValueError("seeds must be exactly the frozen panel case seed")
        if case.get("native_seed_start") != 100000 * (case["seed"] + 1) or case.get("test_num") != 1:
            raise ValueError("panel case must start at native seed 100000*(seed+1) with test_num 1")
        if "kept_seed" in settings:
            # L14: the seed the pre-pass's official expert-check search kept for this case
            # (oeh_eval.robotwin_kept_seed); every condition starts there. It lies in this panel seed's block, as the
            # official search's would.
            kept, start = settings["kept_seed"], case["native_seed_start"]
            if type(kept) is not int or not start <= kept < start + 100000:
                raise ValueError(f"kept_seed {kept!r} is not a native seed in this panel seed's block "
                                 f"[{start}, {start + 100000})")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        return cls(path, Path(data["benchmark_root"]).expanduser().resolve(),
                   Path(data["openwam_root"]).expanduser().resolve(), task, seeds, data["split"], settings,
                   data.get("assets", {}), conditions, comparisons, panel,
                   tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])))

    @property
    def client_dir(self) -> Path:
        return self.openwam_root / "benchmarks/robotwin"

    @property
    def server_source(self) -> Path:
        return (self.openwam_root / "openwam/deploy/server.py").resolve()

    @property
    def deploy_config(self) -> Path:
        """Resolved, as the server reports the `--config` it read."""
        return (self.openwam_root / "configs/deploy.yaml").resolve()

    def source_files(self) -> dict[str, Path]:
        """What the pinned loop reads, keyed as the client's effective report keys them."""
        task, config = self.task, self.benchmark_settings["task_config"]
        files = {f"robotwin:{name}": self.root / name for name in (
            "script/eval_policy.py", f"task_config/{config}.yml", "task_config/_eval_step_limit.yml",
            "task_config/_camera_config.yml", "task_config/_embodiment_config.yml",
            "envs/_base_task.py", f"envs/{task}.py")}
        files.update({f"openwam:{name}": self.openwam_root / name for name in (
            "benchmarks/robotwin/eval_policy_wrapper.py", "benchmarks/robotwin/step_limits.yml")})
        return files

    def pinned_files(self) -> tuple[Path, ...]:
        extra = [self.root / "description/utils/generate_episode_instructions.py"]
        extra += [self.openwam_root / name for name in (
            "benchmarks/robotwin/openwam2robotwin_interface.py", "benchmarks/robotwin/prompt_template.py",
            "benchmarks/robotwin/policy_config.yml", "benchmarks/utils/__init__.py",
            "benchmarks/utils/action_conversion.py", "benchmarks/utils/client.py",
            "benchmarks/utils/transport.py", "scripts/deploy.py")]
        return (*self.source_files().values(), *extra, self.server_source, self.deploy_config)

    def effective_step_limit(self) -> int:
        """RoboTwin's `_eval_step_limit.yml` (1000 when absent) unless OpenWAM's `step_limits.yml` overrides it."""
        official = flat_int_yaml(self.root / "task_config/_eval_step_limit.yml")
        overrides = flat_int_yaml(self.client_dir / "step_limits.yml")
        return overrides.get(self.task, official.get(self.task, 1000))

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
                raise ValueError(f"RoboTwin asset changed: {name}")
            files[str(path)] = expected
        files[str(self.panel.panel_path)] = self.panel.panel_sha256
        head = _git(self.root, "rev-parse", "HEAD").decode().strip()
        if head != self.benchmark_settings["source_commit"]:
            raise ValueError("RoboTwin checkout is not at the frozen source commit")
        diff = hashlib.sha256(_git(self.root, "diff", "--binary", "HEAD")).hexdigest()
        if diff != EMPTY_DIFF_SHA256:
            raise ValueError("RoboTwin checkout has tracked modifications; the campaign runs it unmodified")
        limit = self.effective_step_limit()
        if limit != self.benchmark_settings["native_step_limit"]:
            raise ValueError(f"native step limit {self.benchmark_settings['native_step_limit']} differs from "
                             f"the pinned step limit {limit} for {self.task}")
        # What every attempt's client must have loaded: these hashes, not the files as they are at launch.
        self.frozen.clear()
        self.frozen.update(
            sources={key: files[str(path)] for key, path in self.source_files().items()},
            evaluator={name: files[str(Path(__file__).parent / name)] for name in EVALUATOR_MODULES},
            official_client=files[str(self.client_dir / "openwam2robotwin_interface.py")],
            server=files[str(self.server_source)], deploy_config=files[str(self.deploy_config)],
            device=deploy_device(self.deploy_config.read_text(encoding="utf-8")))
        return {"files_sha256": files, "source_git_head": head, "source_tracked_diff_sha256": diff,
                "native_step_limit": limit, "config_sha256": files[str(self.source_file)]}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("RoboTwin conditions name the OpenWAM checkpoint directory the server loads")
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
            benchmark="robotwin", task=self.task, seed=seed,
            reset={"task_config": settings["task_config"], "requested_seed": seed,
                   "native_seed_start": 100000 * (seed + 1), "test_num": 1, "expert_check": True,
                   "instruction_type": settings["instruction_type"],
                   "native_step_limit": settings["native_step_limit"], "panel_case": self.panel.case_id,
                   **({"kept_seed": settings["kept_seed"]} if "kept_seed" in settings else {})},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract(representation="RoboTwin EE16: per arm xyz, quaternion, gripper",
                                  fields=tuple(condition.inputs["action_fields"]),
                                  frame="RoboTwin world frame, TASK_ENV.take_action(action_type='ee')",
                                  units="metres; unit quaternion in native RoboTwin wxyz order (OpenWAM labels it "
                                        "xyzw and passes it through unchanged); gripper opening, 1 open, 0 closed",
                                  limits=condition.inputs["action_limits"],
                                  max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("RoboTwin TASK_ENV.eval_success", "TASK_ENV.step_lim", "wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "RoboTwinScenario":
        return RoboTwinScenario(self)

    def make_judge(self) -> "RoboTwinJudge":
        return RoboTwinJudge(self)


def policy_name(condition: ConditionSpec) -> str | None:
    return POLICY_NAMES.get(condition.policy.kind)


def run_id(config: RoboTwinConfig, plan: AttemptPlan) -> str:
    """The run id of the attempt's execution in this campaign process (set when it was launched)."""
    run = config.runs.get(plan.attempt_id)
    if not run:
        raise ValueError(f"no execution of {plan.attempt_id} was launched in this campaign process")
    return run


def result_root(config: RoboTwinConfig, plan: AttemptPlan, run: str) -> Path:
    """`main`: eval_result/{task}/{policy_name}/{task_config}/{ckpt_setting}/{time}; ckpt_setting is the run id."""
    return (config.root / "eval_result" / config.task / str(policy_name(plan.condition)) /
            config.benchmark_settings["task_config"] / run)


def _python(prefix: str) -> Path:
    return Path(prefix).expanduser() / "bin/python"


def _weights(directory: Path | None) -> list[Path]:
    return sorted(directory.glob("checkpoint_step_*.safetensors")) if directory and directory.is_dir() else []


def _pinned_entry(cfg: Mapping[str, Any]) -> str | None:
    """The frozen OEH config's hash of the `oeh_policy/robotwin_entry.py` the client must import."""
    files = cfg.get("identity_files") if isinstance(cfg.get("identity_files"), dict) else {}
    found = [digest for path, digest in files.items() if Path(path).as_posix().endswith("/oeh_policy/robotwin_entry.py")]
    return found[0] if len(found) == 1 else None


class RoboTwinScenario:
    def __init__(self, config: RoboTwinConfig):
        self.config = config
        self._results: dict[str, Path] = {}  # attempt id -> its execution's _result.txt

    def runtime_key(self, plan: AttemptPlan, run: str) -> str:
        """The OEH runtime's directory name (`ROBOTWIN_RUN_ID`): the run id, unique per campaign output too."""
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run: str) -> list[Path]:
        """Native result and OEH runtime directories already named after this execution."""
        paths = [result_root(self.config, plan, run)]
        if plan.condition.policy.kind == "oeh":
            output = (self._oeh_config(plan.condition)[1] or {}).get("output")
            if isinstance(output, str) and output:
                paths.append(Path(output).resolve() / self.runtime_key(plan, run))
        return [path for path in paths if path.exists()]

    def codex_home(self, condition: ConditionSpec, cfg: Mapping[str, Any]) -> tuple[str | None, str | None]:
        """(variable, directory): the Codex login a hybrid runtime's `codex_exec` provider reads, and where it is."""
        brain = cfg.get("brain") if isinstance(cfg.get("brain"), dict) else {}
        declaration = brain.get("provider_declaration") if isinstance(brain.get("provider_declaration"), dict) else {}
        if cfg.get("mode") != "hybrid" or declaration.get("api_mode") != "codex_exec":
            return None, None
        return declaration.get("env") or codex_quota.CODEX_HOME_ENV, condition.configuration.get("codex_home")

    def hybrid_issues(self, condition: ConditionSpec, cfg: Mapping[str, Any]) -> list[str]:
        brain = cfg.get("brain") if isinstance(cfg.get("brain"), dict) else {}
        if not isinstance(brain.get("provider_declaration"), dict):
            return ["frozen hybrid config lacks brain.provider_declaration (freeze it with oeh_policy.robotwin_freeze)"]
        name, home = self.codex_home(condition, cfg)
        if name is None:
            return []
        if not isinstance(home, str) or not Path(home).is_absolute() or not Path(home).is_dir():
            return [f"hybrid condition needs configuration.codex_home naming the existing Codex login directory "
                    f"its runtime reads as {name}"]
        if not codex_quota.gated(condition):
            return ["a codex_exec hybrid needs model.gpt_provider naming codex, so the campaign's quota gate probes "
                    "its login"]
        probed = os.environ.get(codex_quota.CODEX_HOME_ENV, "")
        if probed.strip() and Path(probed).expanduser().resolve() != Path(home).resolve():
            return [f"configuration.codex_home {home!r} is not the {codex_quota.CODEX_HOME_ENV} the campaign's "
                    f"quota gate probes ({probed!r})"]
        return []

    @staticmethod
    def review_issues(review: Mapping[str, Any]) -> list[str]:
        """A review condition's frozen teacher (oeh_policy.robotwin_review) runs in the client process, whose
        transport reads the credential file the config names (a path; never opened here): a host without it would
        start the episode with no teacher to reach."""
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
        policy = condition.policy
        issues = []
        if not c.panel.complete:
            issues.append("task panel is not frozen for every benchmark it covers; no episode may run before it is")
        if not c.assets:
            issues.append("the RoboTwin asset tree fingerprint must be frozen under assets")
        for path in c.pinned_files():
            if not path.is_file():
                issues.append(f"missing pinned RoboTwin/OpenWAM source: {path}")
        if not os.access(c.root, os.W_OK):
            issues.append("RoboTwin checkout must be writable: the wrapper would otherwise move eval_result/ "
                          "to a temporary runtime root")
        if policy.kind not in POLICY_NAMES:
            issues.append("RoboTwin policy.kind must be openwam_direct or oeh")
        if policy.policy_dir != c.client_dir:
            issues.append("policy.dir must be the pinned OpenWAM benchmarks/robotwin directory")
        for label, prefix in (("OpenWAM server env (policy.env)", policy.policy_env),
                              ("RoboTwin client env (policy.eval_env)", policy.eval_env)):
            if not os.access(_python(prefix), os.X_OK):
                issues.append(f"{label} has no bin/python")
        directory = policy.checkpoint_dir
        if len(_weights(directory)) != 1 or not all(
                (directory / name).is_file() for name in ("config.yaml", "normalization_stats.npy")):
            issues.append("checkpoint_dir must hold config.yaml, normalization_stats.npy and one checkpoint_step_*.safetensors")
        if set(plan.scenario.permitted_observations) != set(FIELDS):
            issues.append("permitted observations must be exactly the released client's vision, state and instruction")
        if condition.inputs.get("action_type") != "ee":
            issues.append("RoboTwin-Full is an EEF checkpoint: action_type must be ee")
        if tuple(condition.inputs.get("action_fields") or ()) != EE16_FIELDS:
            issues.append(f"action fields must be the EE16 layout {list(EE16_FIELDS)}")
        if not condition.inputs.get("action_limits"):
            issues.append("action limits must be frozen")
        budgets = condition.budgets
        if budgets.get("max_chunk_steps") != 1:
            issues.append("the official client submits one action per observation: max_chunk_steps must be 1")
        wall, ready = budgets.get("wall_seconds"), budgets.get("server_ready_seconds")
        if type(wall) is not int or wall < 1 or type(ready) is not int or not 0 < ready < wall:
            issues.append("wall_seconds and server_ready_seconds (< wall_seconds) must be positive integers")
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
            for name in ("gpt_model_id", "gpt_provider", "gpt_inputs", "usage_source"):
                if not condition.model.get(name):
                    issues.append(f"model identity missing {name}")
            if policy.kind != "oeh":
                issues.append("only the hybrid OEH condition has a slow brain: model.gpt_model_id must be absent")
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
            issues.append(f"RoboTwin evidence requirements missing: {sorted(required - set(condition.evidence_requirements))}")
        if policy.kind == "oeh":
            issues.extend(self._oeh_issues(plan))
        return issues

    def _oeh_issues(self, plan: AttemptPlan) -> list[str]:
        """The frozen OEH policy config must name exactly this campaign's task, sources and weights."""
        c, condition = self.config, plan.condition
        path, cfg, error = self._oeh_config(condition)
        if error:
            return [error]
        issues = []
        reference = condition.configuration.get("configuration_ref")
        if reference and not _unfilled(reference) and reference != sha_file(path):
            issues.append("configuration_ref differs from the frozen OEH policy config's sha256")
        if cfg.get("schema") != "oeh.policy.v1" or cfg.get("benchmark") != "robotwin":
            issues.append("OEH policy config must be an oeh.policy.v1 RoboTwin configuration")
        embodiment = cfg.get("embodiment")
        name = embodiment.get("profile", embodiment.get("name")) if isinstance(embodiment, dict) else embodiment
        if name != EMBODIMENT:
            issues.append(f"OEH embodiment profile must be {EMBODIMENT} for RoboTwin")
        mode = cfg.get("mode")
        # Review mode where the registry says the policy runtime implements it (oeh_eval.benchmarks review).
        modes = ("fast", "hybrid", "review") if "robotwin" in reviewable() else ("fast", "hybrid")
        if mode not in modes:
            issues.append(f"OEH policy config mode {mode!r}; RoboTwin runs {', '.join(modes[:-1])} or {modes[-1]}")
        brain_model = (cfg.get("brain") or {}).get("model") if mode == "hybrid" else None
        if condition.model.get("gpt_model_id") != brain_model:
            issues.append(f"model.gpt_model_id {condition.model.get('gpt_model_id')!r} must name the frozen slow "
                          f"brain's model {brain_model!r} (and only a hybrid condition has one)")
        review = cfg.get("review") if isinstance(cfg.get("review"), dict) else {}
        teacher_model = (review.get("teacher") or {}).get("model") if mode == "review" else None
        if condition.model.get("teacher_model_id") != teacher_model:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher_model!r} (and only a review condition has one)")
        if mode == "hybrid":
            issues.extend(self.hybrid_issues(condition, cfg))
        if mode == "review":
            issues.extend(self.review_issues(review))
        native = cfg.get("robotwin") if isinstance(cfg.get("robotwin"), dict) else {}
        expected = {"task_name": c.task, "task_config": c.benchmark_settings["task_config"],
                    "seed": plan.scenario.seed, "instruction_type": c.benchmark_settings["instruction_type"],
                    "action_type": "ee"}
        for key, value in expected.items():
            if native.get(key) != value:
                issues.append(f"OEH policy config robotwin.{key} differs from the campaign")
        if "host" in native or "port" in native:
            issues.append("OEH policy config must not pin the per-attempt server host/port")
        output = cfg.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            # The runtime resolves it in the client's working directory (the RoboTwin checkout), the campaign in its own.
            issues.append("OEH policy config output must be an absolute path")
        paths = {"root": c.root, "openwam_root": c.openwam_root,
                 "official_wrapper_path": c.client_dir / "eval_policy_wrapper.py",
                 "official_client_path": c.client_dir / "openwam2robotwin_interface.py"}
        directory = condition.policy.checkpoint_dir
        weights = _weights(directory)
        if len(weights) == 1:
            paths["checkpoint_file"] = weights[0]
            paths["normalization_file"] = directory / "normalization_stats.npy"
        for key, value in paths.items():
            if not native.get(key) or Path(native[key]).expanduser().resolve() != value.resolve():
                issues.append(f"OEH policy config robotwin.{key} differs from the campaign")
        if native.get("source_commit", PINNED_ROBOTWIN_COMMIT) != c.benchmark_settings["source_commit"]:
            issues.append("OEH policy config names another RoboTwin source commit")
        if cfg.get("native_step_limit") != c.benchmark_settings["native_step_limit"]:
            issues.append("OEH policy config step limit differs from the campaign")
        digest = cfg.get("checkpoint_sha256")
        if not _hex64(digest) or hashlib.sha256(digest.encode()).hexdigest() != condition.model.get("checkpoint_sha256"):
            issues.append("OEH policy config checkpoint differs from the condition's weight set")
        if cfg.get("normalization_sha256") != condition.model.get("normalization_sha256"):
            issues.append("OEH policy config normalizer differs from the condition")
        if not Path(str(cfg.get("kernel", ""))).is_file():
            issues.append("OEH kernel named by the policy config is missing")
        if _pinned_entry(cfg) is None:
            issues.append("OEH policy config does not pin oeh_policy/robotwin_entry.py in identity_files")
        return issues

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the client must report `eval_policy()` received; it refuses to run otherwise."""
        c, settings, frozen = self.config, self.config.benchmark_settings, self.config.frozen
        if not frozen:
            raise ValueError("RoboTwin sources were not frozen in this campaign run")
        if plan.condition.policy.kind == "oeh":
            module_sha256 = _pinned_entry(self._oeh_config(plan.condition)[1] or {})
        else:
            module_sha256 = frozen["official_client"]
        return {"task_name": c.task, "task_env_task_name": c.task, "task_config": settings["task_config"],
                "seed": plan.scenario.seed, "native_seed_start": 100000 * (plan.scenario.seed + 1),
                "kept_seed": settings.get("kept_seed"),
                "instruction_type": settings["instruction_type"], "step_lim": settings["native_step_limit"],
                "camera": settings["camera"], "action_type": plan.condition.inputs.get("action_type"),
                "test_num": 1, "eval_batch": False, "policy_name": policy_name(plan.condition),
                "ckpt_setting": run_id(c, plan), "cwd": str(c.root),
                "planner_fallback": bool(settings.get("planner_fallback", False)),
                "files_sha256": dict(frozen["sources"]), "evaluator_sha256": dict(frozen["evaluator"]),
                "policy_module": {"name": policy_name(plan.condition), "sha256": module_sha256}}

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition (deploy.sh defaults)."""
        c, policy, frozen = self.config, plan.condition.policy, self.config.frozen
        if not frozen:
            raise ValueError("RoboTwin sources were not frozen in this campaign run")
        weights = _weights(policy.checkpoint_dir)
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": weights[0].name if len(weights) == 1 else None,
                "device": frozen["device"], "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": frozen["deploy_config"], "server_args": copy.deepcopy(SERVER_DEFAULTS)}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark's GPU: the arguments every RoboTwin condition's own server
        gets (`scripts/deploy.sh`'s), so the engine is built exactly as an exclusive attempt's would be."""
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
        self._results.pop(plan.attempt_id, None)
        name = policy_name(condition)
        client_env = {"ROBOTWIN_PATH": str(c.root), "ROBOTWIN_TEST_NUM": "1",
                      "CUDA_VISIBLE_DEVICES": str(compute["env_gpu"]), "PYTHONUNBUFFERED": "1",
                      "PYTHONWARNINGS": "ignore::UserWarning", "OEH_EVAL_EVENTS": str(sidecar),
                      "OEH_EVAL_CONDITION": condition.id, WRAPPER_ENV: str(c.client_dir / "eval_policy_wrapper.py"),
                      runtime_config.EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True)}
        if settings.get("planner_fallback"):
            client_env["ROBOTWIN_ENABLE_PLANNER_FALLBACK"] = "1"
        if "kept_seed" in settings:
            client_env[KEPT_SEED_ENV] = str(settings["kept_seed"])  # L14: where every condition's search starts
        codex_variables = {codex_quota.CODEX_HOME_ENV}
        if policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(condition)
            internal = {**condition.configuration, "policy_config": str(path)}  # resolved here, not in the client's cwd
            client_env.update({"OEH_POLICY_CONFIG": str(path), "ROBOTWIN_RUN_ID": self.runtime_key(plan, run),
                               "OEH_EVAL_INTERNAL_CONFIG": json.dumps(internal, sort_keys=True)})
            variable, home = self.codex_home(condition, cfg or {})
            if variable:
                codex_variables.add(variable)
                # The process running the OEH runtime (and its kernel) gets the login directory's path; nothing else does.
                client_env[variable] = str(Path(home).resolve())
        weights = _weights(policy.checkpoint_dir)
        server = [str(_python(policy.policy_env)), "-m", "oeh_eval.robotwin_server",
                  "--openwam-root", str(c.openwam_root), "--server-sha256", c.frozen["server"], "--",
                  "--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                  "--ckpt-name", weights[0].name, "--host", HOST, "--port", "{port}"]
        spec = {
            "schema": robotwin_launch.SCHEMA, "attempt_id": run, "condition": condition.id,
            "kind": policy.kind, "output": str(plan.output), "teardown_seconds": 5,
            "server": {"argv": server, "cwd": str(c.openwam_root), "log": "policy-server.log",
                       "ready_seconds": condition.budgets["server_ready_seconds"],
                       "environment": {"CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1",
                                       "OEH_EVAL_EVENTS": str(sidecar),
                                       runtime_config.EXPECTED_POLICY_ENV:
                                           json.dumps(self.expected_policy_runtime(plan), sort_keys=True)},
                       "unset": sorted(codex_variables | {"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG",
                                                          "ROBOTWIN_RUN_ID", runtime_config.EXPECTED_ENV})},
            "client": {"python": str(_python(policy.eval_env)), "module": CLIENT_MODULES[policy.kind],
                       "prefix": list(settings.get("client_prefix", [])), "cwd": str(c.root),
                       "policy_config_template": str(c.client_dir / "policy_config.yml"),
                       "runtime_policy_config": "robotwin-policy-config.yml",
                       "overrides": [["task_name", c.task], ["task_config", settings["task_config"]],
                                     ["ckpt_setting", run], ["seed", plan.scenario.seed],
                                     ["policy_name", name], ["instruction_type", settings["instruction_type"]]],
                       "pythonpath": [str(c.root), str(c.client_dir)],
                       "unset": sorted({"ROBOTWIN_RUNTIME_ROOT", "ROBOTWIN_ENABLE_PLANNER_FALLBACK", "OEH_POLICY_CONFIG",
                                        "OEH_EVAL_INTERNAL_CONFIG", "ROBOTWIN_RUN_ID", KEPT_SEED_ENV,
                                        runtime_config.EXPECTED_POLICY_ENV, *codex_variables} - set(client_env)),
                       "environment": client_env},
        }
        if serving.is_shared(compute):  # this GPU's shared OpenWAM service, leased for the attempt
            spec["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute), compute["policy_gpu"])),
                               "attempt": run}  # unique per execution: two cases may share task, seed, arm
        spec_path = plan.output / "robotwin-launch.json"
        atomic_json(spec_path, spec)
        return LaunchSpec((sys.executable, "-m", "oeh_eval.robotwin_launch", str(spec_path)), c.root,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id},
                          int(condition.budgets["wall_seconds"]))

    def result_path(self, plan: AttemptPlan, run: str) -> Path | None:
        """The one `_result.txt` the pinned `main` wrote under this execution's `ckpt_setting` directory."""
        root = result_root(self.config, plan, run)
        found = sorted(root.rglob(RESULT_TXT)) if root.is_dir() else []
        if len(found) > 1:
            raise ValueError(f"more than one RoboTwin _result.txt for execution {run}")
        if found:
            self._results[plan.attempt_id] = found[0]
        return found[0] if found else None

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The evaluator's record of every simulator step must match the native count, and OEH's receipts.

        A step the hooks did not see (or one no OEH receipt covers) would mean something other than
        the recorded policy moved the robot. Missing files are reported by the importer and judge.
        """
        sidecar, native = plan.output / "policy-events.jsonl", plan.output / NATIVE_EPISODE
        try:
            steps = json.loads(native.read_text(encoding="utf-8")).get("native_steps")
            rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError, AttributeError):
            return []
        payloads = {kind: [row["payload"] for row in rows if isinstance(row, dict) and row.get("kind") == kind
                           and isinstance(row.get("payload"), dict)]
                    for kind in ("native_step_completed", "action_proposed", "action_executed")}
        completed = payloads["native_step_completed"]
        issues = []
        if type(steps) is not int or [row.get("index") for row in completed] != list(range(steps)) or any(
                type(row.get("native_steps_before")) is not int or
                row.get("native_steps_after") != row["native_steps_before"] + 1 for row in completed):
            issues.append("the evaluator's simulator step records differ from the native step count")
        submitted = [row.get("sha256") for row in completed]
        expected = "action_executed" if plan.condition.policy.kind == "oeh" else "action_proposed"
        if [row.get("sha256") for row in payloads[expected]] != submitted:
            issues.append(f"simulator steps differ from the recorded {expected} actions")
        return issues

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        evidence = {"native_result_txt": self._results.get(plan.attempt_id),
                    "robotwin_launch": plan.output / "robotwin-launch.json",
                    "launcher_report": plan.output / "launcher.json",
                    "policy_server_log": plan.output / "policy-server.log",
                    "runtime_policy_config": plan.output / "robotwin-policy-config.yml"}
        if plan.condition.policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(plan.condition)
            evidence["oeh_policy_config"] = path
            run = self.config.runs.get(plan.attempt_id)
            if cfg and run and isinstance(cfg.get("output"), str) and cfg["output"]:
                runtime = Path(cfg["output"]).resolve() / self.runtime_key(plan, run) / str(cfg.get("mode"))
                evidence.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return {name: path for name, path in evidence.items() if path is not None}


class RoboTwinJudge:
    """Success is the native per-episode count `TASK_ENV.suc` (0 or 1 at test_num 1), never `_result.txt`'s ÷100."""

    def __init__(self, config: RoboTwinConfig):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        native_path = plan.output / NATIVE_EPISODE
        if not native_path.is_file():
            return NativeOutcome(False, False, None, None, None, None,
                                 "RoboTwin native episode record (native-episode.json) missing")
        try:
            suc, actual_seed = self._check(plan, json.loads(native_path.read_text(encoding="utf-8")), result_path)
            return NativeOutcome(True, True, suc == 1, float(suc), str(actual_seed), native_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return NativeOutcome(False, False, None, None, None, native_path, f"native RoboTwin result invalid: {exc}")

    def _check(self, plan: AttemptPlan, data: dict[str, Any], result_path: Path | None) -> tuple[int, int]:
        c, settings, seed = self.config, self.config.benchmark_settings, plan.scenario.seed
        run = run_id(c, plan)
        kept = settings.get("kept_seed")
        expected = {"schema": NATIVE_SCHEMA, "task": c.task, "task_config": settings["task_config"],
                    "policy_name": policy_name(plan.condition), "ckpt_setting": run,
                    "instruction_type": settings["instruction_type"], "requested_seed": seed,
                    "requested_seed_start": 100000 * (seed + 1), "kept_seed": kept, "test_num": 1,
                    "task_env_test_num": 1, "step_lim": settings["native_step_limit"], "cwd": str(c.root)}
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"native episode {key} is {data.get(key)!r}, expected {value!r}")
        suc = data.get("suc")
        if type(suc) is not int or suc not in (0, 1) or data.get("returned_suc") != suc:
            raise ValueError("native success count must be the integer 0 or 1 that eval_policy() returned")
        actual = data.get("actual_seed")
        if type(actual) is not int or data.get("policy_resets") != [actual] or data.get("returned_now_seed") != actual + 1:
            raise ValueError("one policy episode whose seed matches eval_policy()'s returned seed is required")
        if type(data.get("eval_calls")) is not int or data["eval_calls"] < 1:
            raise ValueError("the policy was never called in the native episode")
        if data.get("eval_success") is not bool(suc):
            raise ValueError("TASK_ENV.eval_success disagrees with the success count")
        steps = data.get("native_steps")
        if type(steps) is not int or not 0 < steps <= settings["native_step_limit"] or (
                not suc and steps != settings["native_step_limit"]):
            raise ValueError("native step count is inconsistent with the step limit and outcome")
        if kept is not None and actual != kept:
            raise ValueError(f"the native episode ran on seed {actual}, not the case's kept seed {kept}")
        # With a kept seed the search started there (L14): its trail is the kept seed twice, nothing before it.
        self._check_expert_check(data, 100000 * (seed + 1) if kept is None else kept, actual)
        self._check_result_txt(plan, result_path, suc, run)
        self._check_log(plan, suc, actual, result_path)
        return suc, actual

    @staticmethod
    def _check_expert_check(data: dict[str, Any], start: int, actual: int) -> None:
        """The pinned eval_policy() plays the expert on each seed from ``start`` and runs the policy on the first one
        the expert solves (script/eval_policy.py:222-256 at 0aeea2d); the panel freezes where that search starts.
        The kept seed is chosen before any policy acts, the same way in every condition, and is the native
        ``actual_layout`` pairs match on. The evaluator-side setup trail must show exactly that search: each rejected
        seed set up once (its expert failed, or its setup raised), the kept seed twice (the expert check, then the
        policy episode), all within this panel seed's block of 100000 seeds."""
        if not start <= actual < start + 100000:
            raise ValueError(f"native episode seed {actual} is outside this panel seed's block "
                             f"[{start}, {start + 100000})")
        calls = data.get("setup_calls")
        if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
            raise ValueError("native episode records no setup_demo trail")
        seeds = [call.get("seed") for call in calls]
        if seeds != [*range(start, actual), actual, actual]:
            raise ValueError(f"setup_demo trail {seeds} is not the expert check's from {start} to the kept seed "
                             f"{actual} (each rejected seed once, the kept seed twice)")
        outcomes = [call.get("outcome") for call in calls]
        if outcomes[-2:] != ["completed", "completed"] or not set(outcomes[:-2]) <= {"completed", "failed"}:
            raise ValueError(f"setup_demo outcomes {outcomes} are not the expert check's (the kept seed sets up "
                             "twice)")

    def _check_result_txt(self, plan: AttemptPlan, result_path: Path | None, suc: int, run: str) -> None:
        if result_path is None:
            raise ValueError("RoboTwin _result.txt missing")
        root = result_root(self.config, plan, run).resolve()
        if result_path.name != RESULT_TXT or not result_path.resolve().is_relative_to(root):
            raise ValueError("_result.txt is not under this execution's eval_result/{task}/{policy}/{config}/{run id}")
        lines = result_path.read_text(encoding="utf-8").split("\n")
        if (len(lines) != 5 or not lines[0].startswith("Timestamp: ") or lines[1] or lines[3]
                or lines[2] != f"Instruction Type: {self.config.benchmark_settings['instruction_type']}"):
            raise ValueError("_result.txt is not the pinned main()'s one-episode layout")
        # Known upstream quirk: main() divides the count by its local test_num = 100, so success reads 0.01.
        if lines[4] not in ("0.0", "0.01") or float(lines[4]) != suc / 100:
            raise ValueError(f"_result.txt value {lines[4]!r} is not the success count {suc} / 100")

    def _check_log(self, plan: AttemptPlan, suc: int, actual: int, result_path: Path) -> None:
        text = ANSI.sub("", (plan.output / "runner.log").read_text(errors="replace", encoding="utf-8"))
        segments = [segment.strip() for segment in re.split(r"[\r\n]+", text)]
        seeds = re.findall(r"current seed:\s*(\d+)", text)
        if seeds != [str(actual)]:
            raise ValueError(f"runner log must show one `current seed: {actual}`, found {seeds}")
        verdicts = [segment for segment in segments if segment in ("Success!", "Fail!")]
        if verdicts != ["Success!" if suc else "Fail!"]:
            raise ValueError(f"runner log verdict {verdicts} disagrees with success count {suc}")
        rates = re.findall(r"Success rate:\s*(\d+)/(\d+)", text)
        if rates != [(str(suc), "1")]:
            raise ValueError(f"runner log success rate {rates} is not {suc}/1")
        if text.count("overriding RoboTwin eval test_num=1") != 1:
            raise ValueError("runner log lacks OpenWAM's test_num=1 override")
        saved = re.findall(r"Data has been saved to (.+_result\.txt)", text)
        if len(saved) != 1 or (self.config.root / saved[0].strip()).resolve() != result_path.resolve():
            raise ValueError("runner log names another _result.txt")
