"""RoboCasa365 adapter: every condition runs OpenWAM's pinned ``benchmarks/robocasa365/single_eval.py`` loop.

An attempt is two processes started by ``oeh_eval.robocasa365_launch``, as OpenWAM's ``benchmarks/robocasa365/
run_eval.sh`` runs one task: OpenWAM's WebSocket policy server (OpenWAM env, the released OpenWAM-Alpha-Sim-RoboCasa365
checkpoint, ``oeh_eval.robocasa365_server``, the same in every condition) and the RoboCasa365 client (RoboCasa365 env),
which runs the pinned loop's own ``main(argv)`` as ``single_eval.sh`` does, on the attempt's copy of the pinned
``policy_config.yml`` with the case's ``seed`` and ``num_trials: 1``. The direct condition's policy is OpenWAM's
released client (``oeh_eval.robocasa365_client``); the review condition's is that same client, built by the loop's own
``_build_policy``, wrapped in ``oeh_policy.robocasa365_entry`` (``oeh_policy.robocasa365_runner``) with its frozen OEH
policy config. Nothing else differs between the conditions.

A case is one episode of the pinned ``pretrain`` split: a task and a native seed. ``env.reset(seed=seed)`` seeds the
kitchen's RNG, which draws the layout and style (robocasa a07e365 environments/kitchen/kitchen.py ``_setup_model``, run
by every reset's ``_load_model``: ``self.rng.choice(self.layout_and_style_ids)``) and the scene; the evaluator records
the layout and style the reset drew (the attempt's ``actual_layout``), never as a policy input. The native judgment is
the episode the evaluator-side runner captured from ``_rollout`` and the environment's step results
(``native-episode.json``: success OR-accumulated over the steps, as ``_rollout`` does); the runner log's ``[eval]``,
``[RESULT]`` and ``Success rate`` lines are cross-checked against it. Each execution's OEH runtime directory is named
after its run id, so an interrupted execution's leftovers are never read as a later one's.
"""

from __future__ import annotations

import ast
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
from . import robocasa365_launch, runtime_config, serving
from .robocasa365_client import (EVALUATOR_MODULES, LOOP_ENV, NATIVE_EPISODE, NATIVE_SCHEMA, OPENWAM_SOURCES,
                                 ROBOCASA_SOURCES, ROBOSUITE_SOURCES)
from .robocasa365_evidence import ACTION_SLICES, FIELDS

BENCHMARK = "robocasa365"
# OpenWAM fa431ec benchmarks/robocasa365/setup_env.sh pins both (RoboCasa 1.0.1, with the official 1.5x horizons).
PINNED_ROBOCASA_COMMIT = "a07e365c958c4216cd6bbd5f30b47f09a65c6f00"
PINNED_ROBOSUITE_COMMIT = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
EMPTY_DIFF_SHA256 = hashlib.sha256(b"").hexdigest()
# The benchmark split OpenWAM-alpha's published RoboCasa365 numbers use (policy_config.yml split: pretrain).
SPLIT = "pretrain"
# robocasa's TARGET_TASKS groups (utils/dataset_registry.py): the 50 tasks OpenWAM reports, 18 + 16 + 16.
GROUPS = ("atomic_seen", "composite_seen", "composite_unseen")
EMBODIMENT = "mobile_arm_eef12"
ACTION_FIELDS = tuple(key for key, _, _ in ACTION_SLICES)
NATIVE_ACTION = "robocasa365_action12"
CLIENT_MODULES = {"openwam_direct": "oeh_eval.robocasa365_client", "oeh": "oeh_policy.robocasa365_runner"}
POLICY_ROUTES = {"openwam_direct": "direct", "oeh": "oeh"}
COMPUTE_IDENTITY = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                    "policy_env_identity", "sim_env_identity")
# Where a review teacher's transport reads its credentials (oeh_policy.contracts.TEACHER_CREDENTIALS): a path only.
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
HOST = robocasa365_launch.HOST
# run_eval.sh starts the server with `--device ${SERVER_DEVICE:-cuda:0}`; the attempt's GPU is CUDA_VISIBLE_DEVICES.
SERVER_DEVICE = "cuda:0"
# `openwam.deploy.server._build_argparser` at fa431ec, minus the path/transport flags: run_eval.sh passes none of
# these, so the deploy.yaml values stand (as on RoboTwin, oeh_eval.robotwin.SERVER_DEFAULTS).
SERVER_DEFAULTS = {"denoise_steps": None, "denoise_mode": None, "lead_modality": None, "variance_shift_alpha": None,
                   "linear_offset": None, "compile_enabled": None, "inference_mode": None,
                   "inference_horizon": None, "inference_delay_steps": None, "overrides": []}
# The pinned policy_config.yml values the loop must run with besides the case's seed and num_trials (the launcher
# changes those two lines only, oeh_eval.robocasa365_launch): the released client's transport bound and inputs.
CLIENT_SETTINGS = ("request_timeout", "max_steps_override", "head_camera_key", "left_wrist_camera_key",
                   "right_wrist_camera_key", "image_transform", "state_dim", "action_dim", "debug")
RUNTIME_POLICY_CONFIG = "robocasa365-policy-config.yml"
LAUNCH_FILE = "robocasa365-launch.json"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# The oeh_eval modules a RoboCasa365 attempt executes (runner, sealing, Codex quota gate, this adapter, its launcher,
# the server entry, client hooks and evidence). Reporting stays out of the campaign identity, and so does the bench row
# (robocasa365_provider, robocasa365_emit: compile time only). robotwin_launch, libero_openwam and libero_official left
# the list with B4: since B1 the launcher helpers and the server entry run bench_common's copies, listed below.
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "robocasa365", "robocasa365_launch",
                     "robocasa365_server", "robocasa365_client", "robocasa365_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/launch", "bench_common/openwam_server")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def registry_tables(path: Path) -> dict[str, Any]:
    """robocasa's ``utils/dataset_registry.py`` read without importing robocasa: ``horizons`` {task: horizon} as
    ``get_task_horizon`` looks them up (the atomic table, then the composite one) and ``targets`` {group: [task]}
    (``TARGET_TASKS``)."""
    tables: dict[str, Any] = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)):
            continue
        name = node.targets[0].id
        if name in ("ATOMIC_TASK_DATASETS", "COMPOSITE_TASK_DATASETS"):
            entries = {}
            for keyword in node.value.keywords:
                values = [item.value for item in getattr(keyword.value, "keywords", []) if item.arg == "horizon"]
                entries[keyword.arg] = ast.literal_eval(values[0]) if len(values) == 1 else None
            tables[name] = entries
        elif name == "TARGET_TASKS":
            tables[name] = {keyword.arg: [ast.literal_eval(item) for item in keyword.value.elts]
                            for keyword in node.value.keywords}
    missing = {"ATOMIC_TASK_DATASETS", "COMPOSITE_TASK_DATASETS", "TARGET_TASKS"} - set(tables)
    if missing:
        raise ValueError(f"{path} defines no {sorted(missing)}")
    horizons = {**tables["COMPOSITE_TASK_DATASETS"], **tables["ATOMIC_TASK_DATASETS"]}
    return {"horizons": horizons, "targets": tables["TARGET_TASKS"]}


def yaml_scalars(text: str, keys: tuple[str, ...]) -> dict[str, Any]:
    """The top-level ``key: scalar`` lines of a YAML file, as PyYAML's ``safe_load`` reads these scalars (integers,
    null, true/false, plain or quoted strings); each key must be exactly one such line."""
    values: dict[str, Any] = {}
    for key in keys:
        found = re.findall(rf"(?m)^{re.escape(key)}:[ \t]*(.*?)[ \t]*(?:#.*)?$", text)
        if len(found) != 1 or not found[0] or found[0][0] in "[{|>&*!":
            raise ValueError(f"policy_config.yml must hold one top-level scalar line `{key}: ...`")
        raw = found[0]
        if raw in ("null", "Null", "NULL", "~"):
            values[key] = None
        elif raw in ("true", "True", "TRUE", "false", "False", "FALSE"):
            values[key] = raw.lower() == "true"
        elif re.fullmatch(r"[-+]?[0-9]+", raw):
            values[key] = int(raw)
        elif len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            values[key] = raw[1:-1]
        else:
            values[key] = raw
    return values


_HASHES: dict[tuple[str, int, int], str] = {}


def _sha_once(path: Path) -> str:
    """Hash a file once per campaign process: every condition freezes the same 25 GB checkpoint."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = sha_file(path)
    return _HASHES[key]


def _unfilled(value: Any) -> bool:
    return not value or (isinstance(value, str) and value.startswith("FILL_"))


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _weights(directory: Path | None) -> list[Path]:
    """The checkpoint's weights: openwam/deploy/server.py's `--ckpt-dir` holds config.yaml and checkpoint_step_*.safetensors."""
    return sorted(directory.glob("checkpoint_step_*.safetensors")) if directory and directory.is_dir() else []


def _python(prefix: str) -> Path:
    return Path(prefix).expanduser() / "bin/python"


@dataclass(frozen=True)
class RoboCasa365Config:
    source_file: Path
    root: Path
    robosuite_root: Path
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
        return BENCHMARK

    @classmethod
    def load(cls, path: Path) -> "RoboCasa365Config":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v3" or data.get("adapter") != BENCHMARK:
            raise ValueError("expected v3 RoboCasa365 campaign")
        settings = data.get("benchmark_settings")
        if not isinstance(settings, dict):
            raise ValueError("benchmark_settings must be an object")
        for name in ("task", "split", "group", "source_commit", "robosuite_commit"):
            if not isinstance(settings.get(name), str) or not settings[name]:
                raise ValueError(f"RoboCasa365 setting missing: {name}")
        task = settings["task"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", task):
            raise ValueError("RoboCasa365 task must be a registered task name (robocasa/<Task>)")
        if settings["split"] != SPLIT:
            raise ValueError(f"RoboCasa365 campaigns run the benchmark split {SPLIT} (policy_config.yml)")
        if settings["group"] not in GROUPS:
            raise ValueError(f"RoboCasa365 group must be one of {list(GROUPS)}")
        if settings["source_commit"] != PINNED_ROBOCASA_COMMIT:
            raise ValueError(f"robocasa source must be the unmodified pin {PINNED_ROBOCASA_COMMIT}")
        if settings["robosuite_commit"] != PINNED_ROBOSUITE_COMMIT:
            raise ValueError(f"robosuite source must be the unmodified pin {PINNED_ROBOSUITE_COMMIT}")
        if type(settings.get("native_step_limit")) is not int or settings["native_step_limit"] < 1:
            raise ValueError("RoboCasa365 native_step_limit must be a positive integer")
        if settings.get("num_trials") != 1:
            raise ValueError("RoboCasa365 campaigns run one native episode per attempt (num_trials 1)")
        prefix = settings.get("client_prefix", [])
        if not isinstance(prefix, list) or not all(isinstance(item, str) and item for item in prefix):
            raise ValueError("client_prefix must be a list of argv words")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        seeds = parse_seeds(data.get("seeds"))
        if "task_panel" not in data:
            raise ValueError("RoboCasa365 campaigns bind one frozen task panel case (task_panel)")
        panel = load_case(data["task_panel"], BENCHMARK)
        case = panel.case
        for key in ("task", "split", "group", "native_step_limit", "num_trials"):
            if case.get(key) != settings.get(key):
                raise ValueError(f"{key} differs from the frozen panel case {panel.case_id}")
        if type(case.get("seed")) is not int or case["seed"] < 0 or seeds != (case["seed"],):
            raise ValueError("seeds must be exactly the frozen panel case's native seed")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        for key in ("benchmark_root", "robosuite_root", "openwam_root"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"RoboCasa365 campaigns name {key}")
        return cls(path, Path(data["benchmark_root"]).expanduser().resolve(),
                   Path(data["robosuite_root"]).expanduser().resolve(),
                   Path(data["openwam_root"]).expanduser().resolve(), task, seeds, data["split"], settings,
                   data.get("assets", {}), conditions, comparisons, panel,
                   tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])))

    @property
    def client_dir(self) -> Path:
        return self.openwam_root / "benchmarks/robocasa365"

    @property
    def loop(self) -> Path:
        return self.client_dir / "single_eval.py"

    @property
    def client_file(self) -> Path:
        return self.client_dir / "openwam2robocasa365_interface.py"

    @property
    def policy_config(self) -> Path:
        return self.client_dir / "policy_config.yml"

    @property
    def registry(self) -> Path:
        return self.root / "robocasa/utils/dataset_registry.py"

    @property
    def server_source(self) -> Path:
        return (self.openwam_root / "openwam/deploy/server.py").resolve()

    @property
    def deploy_config(self) -> Path:
        """Resolved, as the server reports the `--config` it read."""
        return (self.openwam_root / "configs/deploy.yaml").resolve()

    def source_files(self) -> dict[str, Path]:
        """What the pinned loop reads, keyed as the client's effective report keys them."""
        files = {f"openwam:{name}": self.openwam_root / name for name in OPENWAM_SOURCES}
        files.update({f"robocasa:{name}": self.root / name for name in ROBOCASA_SOURCES})
        files.update({f"robosuite:{name}": self.robosuite_root / name for name in ROBOSUITE_SOURCES})
        return files

    def pinned_files(self) -> tuple[Path, ...]:
        extra = [self.client_dir / name for name in ("policy_config.yml", "target_tasks.txt", "run_eval.sh",
                                                     "single_eval.sh")]
        extra.append(self.openwam_root / "scripts/deploy.py")
        return (*self.source_files().values(), *extra, self.server_source, self.deploy_config)

    def freeze_shared(self) -> dict[str, Any]:
        settings = self.benchmark_settings
        files = {str(self.source_file): sha_file(self.source_file)}
        modules = [Path(__file__).parent / f"{name}.py" for name in EXECUTION_MODULES]
        for path in (*self.pinned_files(), *self.identity_files, *modules):
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        for name, expected in self.assets.items():
            path = Path(name).expanduser().resolve()
            if not path.is_file() or sha_file(path) != expected:
                raise ValueError(f"RoboCasa365 asset record changed: {name}")
            files[str(path)] = expected
        files[str(self.panel.panel_path)] = self.panel.panel_sha256
        heads = {}
        for label, root, key in (("robocasa", self.root, "source_commit"),
                                 ("robosuite", self.robosuite_root, "robosuite_commit")):
            heads[label] = _git(root, "rev-parse", "HEAD").decode().strip()
            if heads[label] != settings[key]:
                raise ValueError(f"{label} checkout is not at the frozen source commit")
            if hashlib.sha256(_git(root, "diff", "--binary", "HEAD")).hexdigest() != EMPTY_DIFF_SHA256:
                raise ValueError(f"{label} checkout has tracked modifications; the campaign runs it unmodified")
        tables = registry_tables(self.registry)
        limit = tables["horizons"].get(self.task)
        if limit != settings["native_step_limit"]:
            raise ValueError(f"native step limit {settings['native_step_limit']} differs from RoboCasa's horizon "
                             f"{limit} for {self.task} (get_task_horizon, utils/dataset_registry.py)")
        if self.task not in tables["targets"].get(settings["group"], []):
            raise ValueError(f"{self.task} is not one of RoboCasa365's {settings['group']} target tasks")
        client = yaml_scalars(self.policy_config.read_text(encoding="utf-8"), CLIENT_SETTINGS)
        if client["max_steps_override"] is not None:
            raise ValueError("the pinned policy_config.yml sets max_steps_override; the benchmark runs RoboCasa's "
                             "own horizon")
        # What every attempt's client must have loaded: these hashes, not the files as they are at launch.
        self.frozen.clear()
        self.frozen.update(
            sources={key: files[str(path)] for key, path in self.source_files().items()},
            evaluator={name: files[str(Path(__file__).parent / name)] for name in EVALUATOR_MODULES},
            official_client=files[str(self.client_file)], loop=files[str(self.loop)],
            server=files[str(self.server_source)], deploy_config=files[str(self.deploy_config)], client=client)
        return {"files_sha256": files, "source_git_head": heads["robocasa"], "robosuite_git_head": heads["robosuite"],
                "source_tracked_diff_sha256": EMPTY_DIFF_SHA256, "native_step_limit": limit,
                "config_sha256": files[str(self.source_file)]}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("RoboCasa365 conditions name the OpenWAM checkpoint directory the server loads")
        for name in ("config.yaml", "normalization_stats.npy"):
            files[str(directory / name)] = sha_file(directory / name)
        weights = _weights(directory)
        if len(weights) != 1:
            raise FileNotFoundError("the checkpoint must hold exactly one checkpoint_step_*.safetensors")
        files[str(weights[0])] = _sha_once(weights[0])
        observed = hashlib.sha256(files[str(weights[0])].encode()).hexdigest()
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
            benchmark=BENCHMARK, task=self.task, seed=seed,
            reset={"task": self.task, "split": settings["split"], "group": settings["group"], "native_seed": seed,
                   "num_trials": 1, "native_step_limit": settings["native_step_limit"],
                   "panel_case": self.panel.case_id,
                   "method": "single_eval.py _rollout: env.reset(seed=seed + trial), trial 0 of num_trials 1"},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract(
                representation="RoboCasa365 PandaOmron native action12: the arm's OSC_POSE delta, the gripper, the "
                               "mobile base's velocity and the torso, and the base/arm control mode",
                fields=tuple(condition.inputs["action_fields"]),
                frame="arm delta in the PandaOmron base frame (OSC_POSE input_ref_frame base); base velocity in "
                      "the base's own frame (robosuite 5ce6643 default_pandaomron.json)",
                units="arm: 0.05 m and 0.5 rad per unit of [-1, 1]; gripper_close +1 closes, -1 opens; base: "
                      "forward and side 1 m/s, yaw 1.5 rad/s per unit; torso 0.05 m per unit; control_mode > 0 "
                      "base mode",
                limits=condition.inputs["action_limits"],
                max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("RoboCasa _check_success (info success, OR-accumulated by _rollout)",
                                 "gym done or truncated", "RoboCasa task horizon (get_task_horizon)",
                                 "wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "RoboCasa365Scenario":
        return RoboCasa365Scenario(self)

    def make_judge(self) -> "RoboCasa365Judge":
        return RoboCasa365Judge(self)


def run_id(config: RoboCasa365Config, plan: AttemptPlan) -> str:
    """The run id of the attempt's execution in this campaign process (set when it was launched)."""
    run = config.runs.get(plan.attempt_id)
    if not run:
        raise ValueError(f"no execution of {plan.attempt_id} was launched in this campaign process")
    return run


def _pinned_entry(cfg: Mapping[str, Any]) -> str | None:
    """The frozen OEH config's hash of the `oeh_policy/robocasa365_entry.py` the client must import."""
    files = cfg.get("identity_files") if isinstance(cfg.get("identity_files"), dict) else {}
    found = [digest for path, digest in files.items()
             if Path(path).as_posix().endswith("/oeh_policy/robocasa365_entry.py")]
    return found[0] if len(found) == 1 else None


class RoboCasa365Scenario:
    def __init__(self, config: RoboCasa365Config):
        self.config = config

    def runtime_key(self, plan: AttemptPlan, run: str) -> str:
        """The OEH runtime's directory name (`ROBOCASA365_RUN_ID`): the run id, unique per campaign output too."""
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run: str) -> list[Path]:
        """An OEH runtime directory already named after this execution."""
        if plan.condition.policy.kind != "oeh":
            return []
        output = (self._oeh_config(plan.condition)[1] or {}).get("output")
        path = Path(output).resolve() / self.runtime_key(plan, run) if isinstance(output, str) and output else None
        return [path] if path is not None and path.exists() else []

    @staticmethod
    def review_issues(review: Mapping[str, Any]) -> list[str]:
        """A review condition's frozen teacher (oeh_policy.robocasa365_review) runs in the client process, whose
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
            issues.append("the RoboCasa kitchen asset tree's fingerprint must be frozen under assets")
        for path in c.pinned_files():
            if not path.is_file():
                issues.append(f"missing pinned OpenWAM/robocasa/robosuite source: {path}")
        if policy.kind not in CLIENT_MODULES:
            issues.append("RoboCasa365 policy.kind must be openwam_direct or oeh")
        if policy.policy_dir != c.client_dir:
            issues.append("policy.dir must be the pinned OpenWAM benchmarks/robocasa365 directory")
        for label, prefix in (("OpenWAM server env (policy.env)", policy.policy_env),
                              ("RoboCasa365 client env (policy.eval_env)", policy.eval_env)):
            if not os.access(_python(prefix), os.X_OK):
                issues.append(f"{label} has no bin/python")
        directory = policy.checkpoint_dir
        if len(_weights(directory)) != 1 or not all(
                (directory / name).is_file() for name in ("config.yaml", "normalization_stats.npy")):
            issues.append("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                          "checkpoint_step_*.safetensors")
        if set(plan.scenario.permitted_observations) != set(FIELDS):
            issues.append("permitted observations must be exactly the released client's vision, state and instruction")
        if tuple(condition.inputs.get("action_fields") or ()) != ACTION_FIELDS:
            issues.append(f"action fields must be the released client's ACTION_SLICES {list(ACTION_FIELDS)}")
        limits = condition.inputs.get("action_limits")
        if not isinstance(limits, dict) or limits.get("native_action") != NATIVE_ACTION or limits.get("finite") is not True:
            issues.append(f"action limits must freeze the native {NATIVE_ACTION} contract (finite, never clipped)")
        budgets = condition.budgets
        if budgets.get("max_chunk_steps") != 1:
            issues.append("the official loop submits one action per observation: max_chunk_steps must be 1")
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
            issues.append("RoboCasa365 runs no hybrid slow brain: model.gpt_model_id must be absent")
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
            issues.append(f"RoboCasa365 evidence requirements missing: "
                          f"{sorted(required - set(condition.evidence_requirements))}")
        if policy.kind == "oeh":
            issues.extend(self._oeh_issues(plan))
        return issues

    def _oeh_issues(self, plan: AttemptPlan) -> list[str]:
        """The frozen OEH policy config must name exactly this campaign's task, seed, sources and weights."""
        c, condition = self.config, plan.condition
        path, cfg, error = self._oeh_config(condition)
        if error:
            return [error]
        issues = []
        reference = condition.configuration.get("configuration_ref")
        if reference and not _unfilled(reference) and reference != sha_file(path):
            issues.append("configuration_ref differs from the frozen OEH policy config's sha256")
        if cfg.get("schema") != "oeh.policy.v1" or cfg.get("benchmark") != BENCHMARK:
            issues.append("OEH policy config must be an oeh.policy.v1 RoboCasa365 configuration")
        if cfg.get("embodiment") != EMBODIMENT:
            issues.append(f"OEH embodiment profile must be {EMBODIMENT} for RoboCasa365")
        # Review mode where the registry says the policy runtime implements it (oeh_eval.benchmarks review); the
        # RoboCasa365 port implements nothing else (the direct condition is OpenWAM's own client).
        if cfg.get("mode") != "review" or BENCHMARK not in reviewable():
            issues.append(f"OEH policy config mode {cfg.get('mode')!r}; RoboCasa365 runs OEH's review mode only, where "
                          "the registry marks it reviewable")
        review = cfg.get("review") if isinstance(cfg.get("review"), dict) else {}
        teacher_model = (review.get("teacher") or {}).get("model") if cfg.get("mode") == "review" else None
        if condition.model.get("teacher_model_id") != teacher_model:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher_model!r} (and only a review condition has one)")
        if cfg.get("mode") == "review":
            issues.extend(self.review_issues(review))
        native = cfg.get("robocasa365") if isinstance(cfg.get("robocasa365"), dict) else {}
        expected = {"task": c.task, "split": c.benchmark_settings["split"], "seed": plan.scenario.seed}
        for key, value in expected.items():
            if native.get(key) != value:
                issues.append(f"OEH policy config robocasa365.{key} differs from the campaign")
        if review.get("task") != c.task:
            issues.append("OEH policy config review.task differs from the campaign's task")
        if "host" in native or "port" in native:
            issues.append("OEH policy config must not pin the per-attempt server host/port")
        output = cfg.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            issues.append("OEH policy config output must be an absolute path")
        paths = {"root": c.root, "robosuite_root": c.robosuite_root, "openwam_root": c.openwam_root,
                 "official_client_path": c.client_file, "official_eval_path": c.loop}
        directory = condition.policy.checkpoint_dir
        weights = _weights(directory)
        if len(weights) == 1:
            paths["checkpoint_file"] = weights[0]
            paths["normalization_file"] = directory / "normalization_stats.npy"
        for key, value in paths.items():
            if not native.get(key) or Path(native[key]).expanduser().resolve() != value.resolve():
                issues.append(f"OEH policy config robocasa365.{key} differs from the campaign")
        if native.get("source_commit", PINNED_ROBOCASA_COMMIT) != c.benchmark_settings["source_commit"]:
            issues.append("OEH policy config names another robocasa source commit")
        if native.get("robosuite_commit", PINNED_ROBOSUITE_COMMIT) != c.benchmark_settings["robosuite_commit"]:
            issues.append("OEH policy config names another robosuite source commit")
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
            issues.append("OEH policy config does not pin oeh_policy/robocasa365_entry.py in identity_files")
        return issues

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """The merged single_eval config ``run_eval`` must receive and what the official helpers make of it (transport
        keys excluded); the client refuses to start otherwise."""
        c, settings, frozen = self.config, self.config.benchmark_settings, self.config.frozen
        if not frozen:
            raise ValueError("RoboCasa365 sources were not frozen in this campaign run")
        seed = plan.scenario.seed
        return {**frozen["client"], "task": c.task, "split": settings["split"], "seed": seed, "num_trials": 1,
                "resolved": {"max_steps": settings["native_step_limit"], "max_steps_source": "RoboCasa registry",
                             "native_seeds": [seed], "robocasa_root": str(c.root),
                             "robosuite_root": str(c.robosuite_root), "files_sha256": dict(frozen["sources"]),
                             "cwd": str(c.openwam_root), "evaluator_sha256": dict(frozen["evaluator"])}}

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition (run_eval.sh's flags)."""
        c, policy, frozen = self.config, plan.condition.policy, self.config.frozen
        if not frozen:
            raise ValueError("RoboCasa365 sources were not frozen in this campaign run")
        weights = _weights(policy.checkpoint_dir)
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": weights[0].name if len(weights) == 1 else None,
                "device": SERVER_DEVICE, "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": frozen["deploy_config"], "server_args": copy.deepcopy(SERVER_DEFAULTS)}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark: the arguments every RoboCasa365 condition's own server gets
        (`run_eval.sh`'s, `--device` included), so the engine is built exactly as an exclusive attempt's would be."""
        c, policy = self.config, condition.policy
        weights = _weights(policy.checkpoint_dir)
        if len(weights) != 1:
            raise ValueError(f"expected one checkpoint_step_*.safetensors in {policy.checkpoint_dir}")
        official = ["--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                    "--ckpt-name", weights[0].name, "--device", SERVER_DEVICE, "--host", HOST, "--port", "{port}"]
        return {"python": str(_python(policy.policy_env)), "openwam_root": str(c.openwam_root),
                "server_sha256": sha_file(c.server_source), "official": official, "cwd": str(c.openwam_root),
                "env": {"PYTHONUNBUFFERED": "1"}}

    def launch(self, plan: AttemptPlan, run: str, sidecar: Path) -> LaunchSpec:
        c, condition = self.config, plan.condition
        policy, settings, compute = condition.policy, c.benchmark_settings, condition.compute
        c.runs[plan.attempt_id] = run
        gpu = str(compute["env_gpu"])
        # single_eval.sh's exports (EGL rendering on the attempt's GPU), plus the campaign's attempt variables.
        client_env = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": gpu,
                      "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1", "OEH_EVAL_EVENTS": str(sidecar),
                      "OEH_EVAL_CONDITION": condition.id, LOOP_ENV: str(c.loop),
                      runtime_config.EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True)}
        oeh_variables = {"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG", "ROBOCASA365_RUN_ID"}
        if policy.kind == "oeh":
            path, _, _ = self._oeh_config(condition)
            internal = {**condition.configuration, "policy_config": str(path)}  # resolved here, not in the client's cwd
            client_env.update({"OEH_POLICY_CONFIG": str(path), "ROBOCASA365_RUN_ID": self.runtime_key(plan, run),
                               "OEH_EVAL_INTERNAL_CONFIG": json.dumps(internal, sort_keys=True)})
        weights = _weights(policy.checkpoint_dir)
        server = [str(_python(policy.policy_env)), "-m", "oeh_eval.robocasa365_server",
                  "--openwam-root", str(c.openwam_root), "--server-sha256", c.frozen["server"], "--",
                  "--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                  "--ckpt-name", weights[0].name, "--device", SERVER_DEVICE, "--host", HOST, "--port", "{port}"]
        spec = {
            "schema": robocasa365_launch.SCHEMA, "attempt_id": run, "condition": condition.id,
            "kind": policy.kind, "output": str(plan.output), "teardown_seconds": 5,
            "server": {"argv": server, "cwd": str(c.openwam_root), "log": "policy-server.log",
                       "ready_seconds": condition.budgets["server_ready_seconds"],
                       "environment": {"CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1",
                                       "OEH_EVAL_EVENTS": str(sidecar),
                                       runtime_config.EXPECTED_POLICY_ENV:
                                           json.dumps(self.expected_policy_runtime(plan), sort_keys=True)},
                       "unset": sorted(oeh_variables | {"OEH_CODEX_HOME", runtime_config.EXPECTED_ENV, LOOP_ENV})},
            "client": {"python": str(_python(policy.eval_env)), "module": CLIENT_MODULES[policy.kind],
                       "prefix": list(settings.get("client_prefix", [])), "cwd": str(c.openwam_root),
                       "task": c.task, "split": settings["split"],
                       "policy_config_template": str(c.policy_config), "runtime_policy_config": RUNTIME_POLICY_CONFIG,
                       "config": {"seed": plan.scenario.seed, "num_trials": 1},
                       "pythonpath": [str(c.openwam_root), str(c.client_dir)],
                       "unset": sorted((oeh_variables | {"OEH_CODEX_HOME", runtime_config.EXPECTED_POLICY_ENV})
                                       - set(client_env)),
                       "environment": client_env},
        }
        if serving.is_shared(compute):  # the launcher leases a session of the service instead of starting the server
            spec["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute), compute["policy_gpu"])),
                               "attempt": run}  # unique per execution: two cases may share task, seed, arm
        spec_path = plan.output / LAUNCH_FILE
        atomic_json(spec_path, spec)
        return LaunchSpec((sys.executable, "-m", "oeh_eval.robocasa365_launch", str(spec_path)), c.openwam_root,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id},
                          int(condition.budgets["wall_seconds"]))

    def result_path(self, plan: AttemptPlan, run: str) -> Path | None:
        path = plan.output / NATIVE_EPISODE
        return path if path.is_file() else None

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The evaluator's record of every simulator step must match the native count, and OEH's receipts: a step the
        hooks did not see (or one no OEH receipt covers) would mean something other than the recorded policy moved the
        robot. Missing files are reported by the importer and the judge."""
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
                row.get("native_steps_after") != row.get("index", -2) + 1 for row in completed):
            issues.append("the evaluator's simulator step records differ from the native step count")
        submitted = [row.get("sha256") for row in completed]
        expected = "action_executed" if plan.condition.policy.kind == "oeh" else "action_proposed"
        if [row.get("sha256") for row in payloads[expected]] != submitted:
            issues.append(f"simulator steps differ from the recorded {expected} actions")
        return issues

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        evidence = {"robocasa365_launch": plan.output / LAUNCH_FILE,
                    "launcher_report": plan.output / "launcher.json",
                    "policy_server_log": plan.output / "policy-server.log",
                    "runtime_policy_config": plan.output / RUNTIME_POLICY_CONFIG}
        if plan.condition.policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(plan.condition)
            if path is not None:
                evidence["oeh_policy_config"] = path
            run = self.config.runs.get(plan.attempt_id)
            if cfg and run and isinstance(cfg.get("output"), str) and cfg["output"]:
                runtime = Path(cfg["output"]).resolve() / self.runtime_key(plan, run) / str(cfg.get("mode"))
                evidence.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return evidence


class RoboCasa365Judge:
    """Success is the episode's native success as ``_rollout`` accumulates it (``info["success"]`` of any step, the
    environment's ``_check_success``), from the evaluator's record of the official rollout."""

    def __init__(self, config: RoboCasa365Config):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        native_path = plan.output / NATIVE_EPISODE
        if not native_path.is_file():
            return NativeOutcome(False, False, None, None, None, None,
                                 "RoboCasa365 native episode record (native-episode.json) missing")
        try:
            success, layout = self._check(plan, json.loads(native_path.read_text(encoding="utf-8")))
            return NativeOutcome(True, True, success, float(success), layout, native_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return NativeOutcome(False, False, None, None, None, native_path,
                                 f"native RoboCasa365 result invalid: {exc}")

    def _check(self, plan: AttemptPlan, data: dict[str, Any]) -> tuple[bool, str]:
        c, settings, seed = self.config, self.config.benchmark_settings, plan.scenario.seed
        run_id(c, plan)  # this execution was launched by this campaign process
        limit = settings["native_step_limit"]
        expected = {"schema": NATIVE_SCHEMA, "task": c.task, "split": settings["split"], "requested_seed": seed,
                    "num_trials": 1, "max_steps": limit, "policy_route": POLICY_ROUTES[plan.condition.policy.kind],
                    "policy_resets": 1, "cwd": str(c.openwam_root)}
        for key, value in expected.items():
            if data.get(key) != value or type(data.get(key)) is not type(value):
                raise ValueError(f"native episode {key} is {data.get(key)!r}, expected {value!r}")
        resets = data.get("resets")
        if not isinstance(resets, list) or len(resets) != 1 or not isinstance(resets[0], dict) or \
                resets[0].get("seed") != seed:
            raise ValueError(f"one environment reset on the case's native seed {seed} is required")
        layout, style = resets[0].get("layout_id"), resets[0].get("style_id")
        if type(layout) is not int or type(style) is not int:
            raise ValueError("the reset recorded no kitchen layout and style")
        success, steps = data.get("success"), data.get("native_steps")
        if type(success) is not bool or data.get("returned_successes") != int(success):
            raise ValueError("native success must be the boolean whose count _rollout() returned")
        if type(steps) is not int or not 0 < steps <= limit or data.get("acts") != steps:
            raise ValueError("native steps must be one policy act per environment step, within the horizon")
        first = data.get("first_success_step")
        done, truncated = data.get("done"), data.get("truncated")
        if type(done) is not bool or type(truncated) is not bool:
            raise ValueError("native done and truncated must be booleans")
        if success:
            # _rollout stops at the step whose info reports success.
            if first != steps:
                raise ValueError("a successful episode ends at its first successful step")
        elif first is not None or (steps != limit and not (done or truncated)):
            raise ValueError("an unsuccessful episode runs to the horizon unless the environment ended it")
        self._check_log(plan, success, limit)
        return success, f"seed={seed} layout={layout} style={style}"

    def _check_log(self, plan: AttemptPlan, success: bool, limit: int) -> None:
        text = ANSI.sub("", (plan.output / "runner.log").read_text(errors="replace", encoding="utf-8"))
        lines = [line.strip() for line in re.split(r"[\r\n]+", text)]
        evals = [line for line in lines if line.startswith("[eval] task=")]
        if evals != [f"[eval] task={self.config.task} max_steps={limit} (source=RoboCasa registry)"]:
            raise ValueError(f"runner log must show the official horizon line once, found {evals}")
        results = [line for line in lines if line.startswith("[RESULT] ")]
        if results != [f"[RESULT] trial=0 success={success}"]:
            raise ValueError(f"runner log result {results} disagrees with the native success {success}")
        rates = re.findall(r"Success rate:\s*(\d+)/(\d+)", text)
        if rates != [(str(int(success)), "1")]:
            raise ValueError(f"runner log success rate {rates} is not {int(success)}/1")
