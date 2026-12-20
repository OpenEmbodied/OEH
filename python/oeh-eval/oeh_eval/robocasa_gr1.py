"""RoboCasa GR1 tabletop adapter: every condition runs OpenWAM's pinned `benchmarks/robocasa_gr1/single_eval.py` loop.

An attempt is two processes started by `oeh_eval.robocasa_gr1_launch`: OpenWAM's WebSocket policy server (OpenWAM
env, the released EEF33 GR1 checkpoint, `oeh_eval.robocasa_gr1_server`, the same in every condition) and the RoboCasa
GR1 client (the robocasa-gr1 env), which runs the pinned loop for one episode of the case's task at the case's seed
(`num_episodes` 1). Condition 1 runs OpenWAM's released client (`oeh_eval.robocasa_gr1_client`); the review
condition runs the same loop with the OEH endpoint built around that client (`oeh_policy.robocasa_gr1_runner`) and its
frozen OEH policy config. The native judgment is the episode's success as `run_eval` reads it (`info["success"] or
reward > 0` on the step that ended the episode), captured by the evaluator-side client (`native-episode.json`) and
cross-checked against the runner log's `[RESULT]` and `Success rate` lines. A pair's `actual_layout` is the scene the
episode started in: the evaluator's fingerprint of the reset simulation (`robocasa_gr1_evidence.scene_fingerprint`),
which the client's seeding makes the case's own in every condition (`robocasa_gr1_client`, Seeding).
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
from . import codex_quota, robocasa_gr1_launch, runtime_config, serving
from .robocasa_gr1_client import (CLIENT_DIR, EVALUATOR_MODULES, INTERFACE, NATIVE_EPISODE, NATIVE_SCHEMA,
                                  OFFICIAL_CLASS, source_files)
from .robocasa_gr1_evidence import FIELDS

PINNED_ROBOCASA_GR1_COMMIT = "4840e671596f93ca03651524b9f72ffb1aadfeff"
EMPTY_DIFF_SHA256 = hashlib.sha256(b"").hexdigest()
ROBOT = "GR1ArmsAndWaistFourierHands"
# The 24 tabletop tasks (robocasa-gr1-tabletop-tasks 4840e67 README.md, "a full list of 24 tabletop task names"), each
# registered as gr1_unified/<task>_GR1ArmsAndWaistFourierHands_Env (robocasa/utils/gym_utils/gymnasium_groot.py:163-168).
TASKS = ("PnPCupToDrawerClose", "PnPPotatoToMicrowaveClose", "PnPMilkToMicrowaveClose", "PnPBottleToCabinetClose",
         "PnPWineToCabinetClose", "PnPCanToDrawerClose",
         "PosttrainPnPNovelFromCuttingboardToBasketSplitA", "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA",
         "PosttrainPnPNovelFromCuttingboardToPanSplitA", "PosttrainPnPNovelFromCuttingboardToPotSplitA",
         "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA", "PosttrainPnPNovelFromPlacematToBasketSplitA",
         "PosttrainPnPNovelFromPlacematToBowlSplitA", "PosttrainPnPNovelFromPlacematToPlateSplitA",
         "PosttrainPnPNovelFromPlacematToTieredshelfSplitA", "PosttrainPnPNovelFromPlateToBowlSplitA",
         "PosttrainPnPNovelFromPlateToCardboardboxSplitA", "PosttrainPnPNovelFromPlateToPanSplitA",
         "PosttrainPnPNovelFromPlateToPlateSplitA", "PosttrainPnPNovelFromTrayToCardboardboxSplitA",
         "PosttrainPnPNovelFromTrayToPlateSplitA", "PosttrainPnPNovelFromTrayToPotSplitA",
         "PosttrainPnPNovelFromTrayToTieredbasketSplitA", "PosttrainPnPNovelFromTrayToTieredshelfSplitA")
EEF33_FIELDS = ("left_xyz", "left_rot6d", "left_hand", "right_xyz", "right_rot6d", "right_hand", "waist")
EMBODIMENT = "gr1_eef33"
CLIENT_MODULES = {"openwam_direct": "oeh_eval.robocasa_gr1_client", "oeh": "oeh_policy.robocasa_gr1_runner"}
# What the loop constructs where `run_eval` names OpenWAMRoboCasaGR1Policy (the client's effective `policy_factory`),
# and the class of the object it then drives.
POLICY_FACTORIES = {"openwam_direct": f"{INTERFACE}.{OFFICIAL_CLASS}", "oeh": "oeh_policy.robocasa_gr1_entry.make_policy"}
POLICY_CLASSES = {"openwam_direct": OFFICIAL_CLASS, "oeh": "RoboCasaGR1Endpoint"}
OEH_ENTRY = "oeh_policy/robocasa_gr1_entry.py"
COMPUTE_IDENTITY = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                    "policy_env_identity", "sim_env_identity")
# Where a review teacher's transport reads its credentials (oeh_policy.contracts.TEACHER_CREDENTIALS): a path only.
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HOST = robocasa_gr1_launch.HOST
# `single_eval.sh`'s rendering: MuJoCo through EGL (its MUJOCO_GL default), PyOpenGL on EGL with it.
RENDER = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
RUNTIME_POLICY_CONFIG = "robocasa-gr1-policy-config.yml"
# The oeh_eval modules a RoboCasa GR1 attempt executes (runner, sealing, Codex quota gate, this adapter, its launcher,
# the server entry, the client hooks and evidence). Reporting stays out of the campaign identity, and so does the bench
# row (robocasa_gr1_provider, robocasa_gr1_matrix: compile time only). robotwin_launch, libero_openwam and
# robotwin_evidence left the list with B5: since B1 the launcher helpers, the server entry and the evidence log run
# bench_common's copies, listed below. libero_official stays: the review condition's client
# (oeh_policy.robocasa_gr1_runner) still imports split_argv through it.
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "robocasa_gr1", "robocasa_gr1_launch",
                     "robocasa_gr1_server", "libero_official", "robocasa_gr1_client", "robocasa_gr1_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/evidence", "bench_common/launch",
                     "bench_common/openwam_server")
# `openwam.deploy.server._build_argparser` at fa431ec, minus the path/transport flags: the released GR1 flow
# (`bash scripts/deploy.sh <ckpt_dir>`, OpenWAM benchmarks/robocasa_gr1/README.md section 2) passes none of these, so
# the deploy.yaml values stand (as on RoboTwin).
SERVER_DEFAULTS = {"denoise_steps": None, "denoise_mode": None, "lead_modality": None, "variance_shift_alpha": None,
                   "linear_offset": None, "compile_enabled": None, "inference_mode": None,
                   "inference_horizon": None, "inference_delay_steps": None, "overrides": []}
# The pinned policy_config.yml's loop settings every attempt runs (env id and seed are the case's): one episode, no
# settle steps, rendering on (the head camera is the policy's only view), exit status 0 whatever the outcome.
LOOP_PROTOCOL = {"num_episodes": 1, "settle_steps": 0, "fail_on_incomplete": False, "enable_render": True}


def env_id(task: str) -> str:
    """The gym id the released README and `single_eval.sh` run a task under."""
    return f"gr1_unified/{task}_{ROBOT}_Env"


def client_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The released client's constructor settings as `single_eval.run_eval` reads them from its merged config, with
    its defaults and conversions (host and port are the launcher's)."""
    state_dim = cfg.get("state_dim")
    return {"action_mode": cfg.get("action_mode", "eef"), "request_timeout": int(cfg.get("request_timeout", 300)),
            "head_camera_key": cfg.get("head_camera_key", "video.ego_view_pad_res256_freq20"),
            "left_wrist_camera_key": cfg.get("left_wrist_camera_key"),
            "right_wrist_camera_key": cfg.get("right_wrist_camera_key"),
            "prompt_key": cfg.get("prompt_key", "annotation.human.coarse_action"),
            "fallback_prompt_key": cfg.get("fallback_prompt_key", "annotation.human.action.task_description"),
            "send_state": cfg.get("send_state", True), "state_dim": None if state_dim is None else int(state_dim),
            "debug": cfg.get("debug", False), "debug_dir": cfg.get("debug_dir", "./debug_robocasa_gr1")}


def loop_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """`run_eval`'s episode settings from its merged config, with its defaults."""
    return {"policy_name": cfg.get("policy_name"), "num_episodes": int(cfg.get("num_episodes", 1)),
            "max_steps": int(cfg.get("max_steps", 720)), "settle_steps": int(cfg.get("settle_steps", 0)),
            "fail_on_incomplete": cfg.get("fail_on_incomplete", False), "enable_render": cfg.get("enable_render", True)}


def read_policy_config(path: Path) -> dict[str, Any]:
    """The pinned `benchmarks/robocasa_gr1/policy_config.yml` as `single_eval._load_config` reads it."""
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("PyYAML is required to read the pinned RoboCasa GR1 policy_config.yml") from exc
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a mapping")
    return data


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


# The checkout's tracked edits, hashed by the git invocation oeh_eval.matrix_emit.tracked_diff (the compile's pin) and
# oeh_policy.robocasa_gr1.TRACKED_DIFF (the review freeze) use: the asset download writes beside tracked files, so the
# digest may be of a nonempty diff, and all three must hash the same bytes.
TRACKED_DIFF = ("-c", "core.quotePath=false", "diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty",
                "--binary", "HEAD")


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


def deploy_device(text: str) -> str:
    """`openwam.deploy.server.main`'s device without `--device`: deploy.yaml's top-level `device`, else cuda."""
    match = re.search(r"""(?m)^device:[ \t]*["']?([^"'\s#]+)["']?[ \t]*(?:#.*)?$""", text)
    return match[1] if match else "cuda"


@dataclass(frozen=True)
class RoboCasaGR1Config:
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
        return "robocasa_gr1"

    @classmethod
    def load(cls, path: Path) -> "RoboCasaGR1Config":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v3" or data.get("adapter") != "robocasa_gr1":
            raise ValueError("expected v3 RoboCasa GR1 campaign")
        settings = data.get("benchmark_settings")
        if not isinstance(settings, dict):
            raise ValueError("benchmark_settings must be an object")
        for name in ("task", "env_id", "source_commit"):
            if not isinstance(settings.get(name), str) or not settings[name]:
                raise ValueError(f"RoboCasa GR1 setting missing: {name}")
        task = settings["task"]
        if task not in TASKS:
            raise ValueError(f"RoboCasa GR1 task must be one of the 24 tabletop tasks, got {task!r}")
        if settings["env_id"] != env_id(task):
            raise ValueError(f"RoboCasa GR1 env_id must be {env_id(task)!r}, the task's gr1_unified id")
        if settings["source_commit"] != PINNED_ROBOCASA_GR1_COMMIT:
            raise ValueError(f"RoboCasa GR1 source must be the pin {PINNED_ROBOCASA_GR1_COMMIT}")
        if type(settings.get("native_step_limit")) is not int or settings["native_step_limit"] < 1:
            raise ValueError("RoboCasa GR1 native_step_limit must be a positive integer")
        if settings.get("num_episodes") != 1:
            raise ValueError("RoboCasa GR1 campaigns run one native episode per attempt (num_episodes 1)")
        if not _hex64(settings.get("tracked_diff_sha256")):
            raise ValueError("RoboCasa GR1 settings must freeze the checkout's tracked diff (tracked_diff_sha256)")
        prefix = settings.get("client_prefix", [])
        if not isinstance(prefix, list) or not all(isinstance(item, str) and item for item in prefix):
            raise ValueError("client_prefix must be a list of argv words")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        seeds = parse_seeds(data.get("seeds"))
        if "task_panel" not in data:
            raise ValueError("RoboCasa GR1 campaigns bind one frozen task panel case (task_panel)")
        panel = load_case(data["task_panel"], "robocasa_gr1")
        case = panel.case
        for key in ("task", "env_id", "native_step_limit"):
            if case.get(key) != settings.get(key):
                raise ValueError(f"{key} differs from the frozen panel case {panel.case_id}")
        if seeds != (case.get("seed"),):
            raise ValueError("seeds must be exactly the frozen panel case seed")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        return cls(path, Path(data["benchmark_root"]).expanduser().resolve(),
                   Path(data["openwam_root"]).expanduser().resolve(), task, seeds, data["split"], settings,
                   data.get("assets", {}), conditions, comparisons, panel,
                   tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])))

    @property
    def client_dir(self) -> Path:
        return self.openwam_root / CLIENT_DIR

    @property
    def server_source(self) -> Path:
        return (self.openwam_root / "openwam/deploy/server.py").resolve()

    @property
    def deploy_config(self) -> Path:
        """Resolved, as the server reports the `--config` it read."""
        return (self.openwam_root / "configs/deploy.yaml").resolve()

    @property
    def env_id(self) -> str:
        return self.benchmark_settings["env_id"]

    def source_files(self) -> dict[str, Path]:
        """What the pinned loop reads, keyed as the client's effective report keys them."""
        return source_files(self.root, self.openwam_root)

    def pinned_files(self) -> tuple[Path, ...]:
        extra = [self.openwam_root / name for name in (
            f"{CLIENT_DIR}/single_eval.sh", f"{CLIENT_DIR}/smoke_robocasa_gr1.py", "scripts/deploy.sh",
            "scripts/deploy.py")]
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
                raise ValueError(f"RoboCasa GR1 asset fingerprint changed: {name}")
            files[str(path)] = expected
        files[str(self.panel.panel_path)] = self.panel.panel_sha256
        head = _git(self.root, "rev-parse", "HEAD").decode().strip()
        if head != self.benchmark_settings["source_commit"]:
            raise ValueError("RoboCasa GR1 checkout is not at the frozen source commit")
        diff = hashlib.sha256(_git(self.root, *TRACKED_DIFF)).hexdigest()
        if diff != self.benchmark_settings["tracked_diff_sha256"]:
            raise ValueError("RoboCasa GR1 checkout's tracked files differ from the frozen tree (tracked_diff_sha256)")
        cfg = read_policy_config(self.client_dir / "policy_config.yml")
        loop = loop_settings(cfg)
        if loop["max_steps"] != self.benchmark_settings["native_step_limit"]:
            raise ValueError(f"native step limit {self.benchmark_settings['native_step_limit']} differs from the "
                             f"pinned policy_config.yml max_steps {loop['max_steps']}")
        protocol = {key: loop[key] for key in LOOP_PROTOCOL}
        if protocol != LOOP_PROTOCOL or loop["policy_name"] != "openwam":
            raise ValueError(f"the pinned policy_config.yml runs {protocol} as {loop['policy_name']!r}; the campaign "
                             f"runs {LOOP_PROTOCOL} as 'openwam'")
        settings = client_settings(cfg)
        if settings["action_mode"] != "eef" or settings["send_state"] is not True or settings["state_dim"] != 33:
            raise ValueError("the pinned policy_config.yml must run the EEF33 client (action_mode eef, 33-D state)")
        template = (self.client_dir / "policy_config.yml").read_text(encoding="utf-8")
        robocasa_gr1_launch.runtime_policy_config(template, HOST, 1, self.env_id, self.seeds[0])  # one seed line
        # What every attempt's client must have loaded: these hashes, not the files as they are at launch.
        self.frozen.clear()
        self.frozen.update(
            sources={key: files[str(path)] for key, path in self.source_files().items()},
            evaluator={name: files[str(Path(__file__).parent / name)] for name in EVALUATOR_MODULES},
            official_client=files[str(self.client_dir / f"{INTERFACE}.py")],
            server=files[str(self.server_source)], deploy_config=files[str(self.deploy_config)],
            device=deploy_device(self.deploy_config.read_text(encoding="utf-8")),
            client_settings=settings, policy_name=loop["policy_name"])
        return {"files_sha256": files, "source_git_head": head, "source_tracked_diff_sha256": diff,
                "native_step_limit": loop["max_steps"], "config_sha256": files[str(self.source_file)]}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("RoboCasa GR1 conditions name the OpenWAM checkpoint directory the server loads")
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
            benchmark="robocasa_gr1", task=self.task, seed=seed,
            reset={"env_id": settings["env_id"], "seed": seed, "env_seed": seed, "num_episodes": 1,
                   "native_step_limit": settings["native_step_limit"], "panel_case": self.panel.case_id},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract(representation="RoboCasa GR1 EEF33: per arm xyz, rot6d and six Fourier hand "
                                                 "joints, then three waist joints",
                                  fields=tuple(condition.inputs["action_fields"]),
                                  frame="the GR1 robot base (robosuite robot0_base), solved by OpenWAM's released "
                                        "client (gr1_kinematics IK) into absolute arm-joint targets",
                                  units="metres; rot6d = the first two columns of the rotation matrix; the hand "
                                        "and waist values pass through to the env's controllers unchanged",
                                  limits=condition.inputs["action_limits"],
                                  max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("single_eval.py success (info success or reward > 0)", "max_steps",
                                 "wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "RoboCasaGR1Scenario":
        return RoboCasaGR1Scenario(self)

    def make_judge(self) -> "RoboCasaGR1Judge":
        return RoboCasaGR1Judge(self)


def run_id(config: RoboCasaGR1Config, plan: AttemptPlan) -> str:
    """The run id of the attempt's execution in this campaign process (set when it was launched)."""
    run = config.runs.get(plan.attempt_id)
    if not run:
        raise ValueError(f"no execution of {plan.attempt_id} was launched in this campaign process")
    return run


def _python(prefix: str) -> Path:
    return Path(prefix).expanduser() / "bin/python"


def _weights(directory: Path | None) -> list[Path]:
    return sorted(directory.glob("checkpoint_step_*.safetensors")) if directory and directory.is_dir() else []


def _pinned_entry(cfg: Mapping[str, Any]) -> str | None:
    """The frozen OEH config's hash of the `oeh_policy/robocasa_gr1_entry.py` the client must import."""
    files = cfg.get("identity_files") if isinstance(cfg.get("identity_files"), dict) else {}
    found = [digest for path, digest in files.items() if Path(path).as_posix().endswith("/" + OEH_ENTRY)]
    return found[0] if len(found) == 1 else None


class RoboCasaGR1Scenario:
    def __init__(self, config: RoboCasaGR1Config):
        self.config = config

    def runtime_key(self, plan: AttemptPlan, run: str) -> str:
        """The OEH runtime's directory name (`ROBOCASA_GR1_RUN_ID`): the run id, unique per campaign output too."""
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run: str) -> list[Path]:
        """An OEH runtime directory already named after this execution (the native record lives in the fresh
        attempt directory)."""
        if plan.condition.policy.kind != "oeh":
            return []
        output = (self._oeh_config(plan.condition)[1] or {}).get("output")
        if not isinstance(output, str) or not output:
            return []
        path = Path(output).resolve() / self.runtime_key(plan, run)
        return [path] if path.exists() else []

    @staticmethod
    def review_issues(review: Mapping[str, Any]) -> list[str]:
        """A review condition's frozen teacher runs in the client process, whose transport reads the credential file
        the config names (a path; never opened here): a host without it would start the episode with no teacher."""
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
            issues.append("the RoboCasa asset tree fingerprint must be frozen under assets")
        for path in c.pinned_files():
            if not path.is_file():
                issues.append(f"missing pinned RoboCasa GR1/OpenWAM source: {path}")
        if policy.kind not in CLIENT_MODULES:
            issues.append("RoboCasa GR1 policy.kind must be openwam_direct or oeh")
        if policy.policy_dir != c.client_dir:
            issues.append("policy.dir must be the pinned OpenWAM benchmarks/robocasa_gr1 directory")
        for label, prefix in (("OpenWAM server env (policy.env)", policy.policy_env),
                              ("RoboCasa GR1 client env (policy.eval_env)", policy.eval_env)):
            if not os.access(_python(prefix), os.X_OK):
                issues.append(f"{label} has no bin/python")
        directory = policy.checkpoint_dir
        if len(_weights(directory)) != 1 or not all(
                (directory / name).is_file() for name in ("config.yaml", "normalization_stats.npy")):
            issues.append("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                          "checkpoint_step_*.safetensors")
        if set(plan.scenario.permitted_observations) != set(FIELDS):
            issues.append("permitted observations must be exactly the released client's vision, state and instruction")
        if tuple(condition.inputs.get("action_fields") or ()) != EEF33_FIELDS:
            issues.append(f"action fields must be the EEF33 layout {list(EEF33_FIELDS)}")
        if not condition.inputs.get("action_limits"):
            issues.append("action limits must be frozen")
        budgets = condition.budgets
        if budgets.get("max_chunk_steps") != 1:
            issues.append("the official loop steps one env action per act: max_chunk_steps must be 1")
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
            issues.append("RoboCasa GR1 runs no hybrid condition: model.gpt_model_id must be absent")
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
            issues.append(f"RoboCasa GR1 evidence requirements missing: "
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
        if cfg.get("schema") != "oeh.policy.v1" or cfg.get("benchmark") != "robocasa_gr1":
            issues.append("OEH policy config must be an oeh.policy.v1 RoboCasa GR1 configuration")
        embodiment = cfg.get("embodiment")
        name = embodiment.get("profile", embodiment.get("name")) if isinstance(embodiment, dict) else embodiment
        if name != EMBODIMENT:
            issues.append(f"OEH embodiment profile must be {EMBODIMENT} for RoboCasa GR1")
        if cfg.get("mode") != "review" or "robocasa_gr1" not in reviewable():
            issues.append("RoboCasa GR1's OEH condition runs review mode (oeh_policy.robocasa_gr1_review)")
        review = cfg.get("review") if isinstance(cfg.get("review"), dict) else {}
        teacher_model = (review.get("teacher") or {}).get("model")
        if condition.model.get("teacher_model_id") != teacher_model:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher_model!r}")
        issues.extend(self.review_issues(review))
        native = cfg.get("robocasa_gr1") if isinstance(cfg.get("robocasa_gr1"), dict) else {}
        expected = {"task": c.task, "env_id": c.env_id, "seed": plan.scenario.seed,
                    "tracked_diff_sha256": c.benchmark_settings["tracked_diff_sha256"]}
        for key, value in expected.items():
            if native.get(key) != value:
                issues.append(f"OEH policy config robocasa_gr1.{key} differs from the campaign")
        if "host" in native or "port" in native:
            issues.append("OEH policy config must not pin the per-attempt server host/port")
        output = cfg.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            # The runtime resolves it in the client's working directory, the campaign in its own.
            issues.append("OEH policy config output must be an absolute path")
        paths = {"root": c.root, "openwam_root": c.openwam_root,
                 "official_client_path": c.client_dir / f"{INTERFACE}.py",
                 "official_runner_path": c.client_dir / "single_eval.py",
                 "official_config_path": c.client_dir / "policy_config.yml"}
        directory = condition.policy.checkpoint_dir
        weights = _weights(directory)
        if len(weights) == 1:
            paths["checkpoint_file"] = weights[0]
            paths["normalization_file"] = directory / "normalization_stats.npy"
        for key, value in paths.items():
            if not native.get(key) or Path(native[key]).expanduser().resolve() != value.resolve():
                issues.append(f"OEH policy config robocasa_gr1.{key} differs from the campaign")
        if native.get("source_commit", PINNED_ROBOCASA_GR1_COMMIT) != c.benchmark_settings["source_commit"]:
            issues.append("OEH policy config names another RoboCasa GR1 source commit")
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
            issues.append(f"OEH policy config does not pin {OEH_ENTRY} in identity_files")
        return issues

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the client must report the pinned loop is about to run; it refuses to run otherwise."""
        c, settings, frozen = self.config, self.config.benchmark_settings, self.config.frozen
        if not frozen:
            raise ValueError("RoboCasa GR1 sources were not frozen in this campaign run")
        kind = plan.condition.policy.kind
        if kind == "oeh":
            module = {"name": "oeh_policy.robocasa_gr1_entry",
                      "sha256": _pinned_entry(self._oeh_config(plan.condition)[1] or {})}
        else:
            module = {"name": INTERFACE, "sha256": frozen["official_client"]}
        seed = plan.scenario.seed
        return {"env_id": c.env_id, "seed": seed, "max_steps": settings["native_step_limit"], **LOOP_PROTOCOL,
                "env_seed": seed, "env_made": c.env_id, "policy_name": frozen["policy_name"],
                **copy.deepcopy(frozen["client_settings"]), "host": HOST,
                "hash_seed": "0", "hash_randomization": 0, "render": dict(RENDER),
                "robocasa_root": str(c.root), "openwam_root": str(c.openwam_root), "cwd": str(c.openwam_root),
                "files_sha256": dict(frozen["sources"]), "evaluator_sha256": dict(frozen["evaluator"]),
                "policy_factory": POLICY_FACTORIES.get(kind), "policy_module": module}

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition (deploy.sh defaults)."""
        c, policy, frozen = self.config, plan.condition.policy, self.config.frozen
        if not frozen:
            raise ValueError("RoboCasa GR1 sources were not frozen in this campaign run")
        weights = _weights(policy.checkpoint_dir)
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": weights[0].name if len(weights) == 1 else None,
                "device": frozen["device"], "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": frozen["deploy_config"], "server_args": copy.deepcopy(SERVER_DEFAULTS)}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark: the arguments every RoboCasa GR1 condition's own server gets
        (`scripts/deploy.sh`'s), so the engine is built exactly as an exclusive attempt's would be."""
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
        # single_eval.sh's exports (ROBOCASA_GR1_GPU feeds both device variables), PYTHONHASHSEED=0 (the client's
        # Seeding) and the campaign's attempt variables.
        client_env = {"ROBOCASA_GR1_PATH": str(c.root), **RENDER,
                      "MUJOCO_EGL_DEVICE_ID": str(compute["env_gpu"]), "CUDA_VISIBLE_DEVICES": str(compute["env_gpu"]),
                      "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1", "OEH_EVAL_EVENTS": str(sidecar),
                      "OEH_EVAL_CONDITION": condition.id,
                      runtime_config.EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True)}
        oeh_variables = {"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG", "ROBOCASA_GR1_RUN_ID"}
        if policy.kind == "oeh":
            path, _, _ = self._oeh_config(condition)
            internal = {**condition.configuration, "policy_config": str(path)}  # resolved here, not in the client's cwd
            client_env.update({"OEH_POLICY_CONFIG": str(path), "ROBOCASA_GR1_RUN_ID": self.runtime_key(plan, run),
                               "OEH_EVAL_INTERNAL_CONFIG": json.dumps(internal, sort_keys=True)})
        weights = _weights(policy.checkpoint_dir)
        server = [str(_python(policy.policy_env)), "-m", "oeh_eval.robocasa_gr1_server",
                  "--openwam-root", str(c.openwam_root), "--server-sha256", c.frozen["server"], "--",
                  "--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                  "--ckpt-name", weights[0].name, "--host", HOST, "--port", "{port}"]
        spec = {
            "schema": robocasa_gr1_launch.SCHEMA, "attempt_id": run, "condition": condition.id,
            "kind": policy.kind, "output": str(plan.output), "teardown_seconds": 5,
            "server": {"argv": server, "cwd": str(c.openwam_root), "log": "policy-server.log",
                       "ready_seconds": condition.budgets["server_ready_seconds"],
                       "environment": {"CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1",
                                       "OEH_EVAL_EVENTS": str(sidecar),
                                       runtime_config.EXPECTED_POLICY_ENV:
                                           json.dumps(self.expected_policy_runtime(plan), sort_keys=True)},
                       "unset": sorted(oeh_variables | {codex_quota.CODEX_HOME_ENV, runtime_config.EXPECTED_ENV})},
            "client": {"python": str(_python(policy.eval_env)), "module": CLIENT_MODULES[policy.kind],
                       "prefix": list(settings.get("client_prefix", [])), "cwd": str(c.openwam_root),
                       "openwam_root": str(c.openwam_root),
                       "policy_config_template": str(c.client_dir / "policy_config.yml"),
                       "runtime_policy_config": RUNTIME_POLICY_CONFIG, "env_id": c.env_id,
                       "seed": plan.scenario.seed, "pythonpath": [str(c.root), str(c.client_dir)],
                       "unset": sorted({runtime_config.EXPECTED_POLICY_ENV, codex_quota.CODEX_HOME_ENV,
                                        *oeh_variables} - set(client_env)),
                       "environment": client_env},
        }
        if serving.is_shared(compute):  # the shared OpenWAM service, leased for the attempt (oeh_eval.serving)
            spec["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute), compute["policy_gpu"])),
                               "attempt": run}  # unique per execution: two cases may share task, seed, arm
        spec_path = plan.output / "robocasa-gr1-launch.json"
        atomic_json(spec_path, spec)
        return LaunchSpec((sys.executable, "-m", "oeh_eval.robocasa_gr1_launch", str(spec_path)), c.openwam_root,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id},
                          int(condition.budgets["wall_seconds"]))

    def result_path(self, plan: AttemptPlan, run: str) -> Path | None:
        """The evaluator-side record of the pinned `run_eval()` episode, in the attempt's own directory."""
        path = plan.output / NATIVE_EPISODE
        return path if path.is_file() else None

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The evaluator's record of every simulator step must match the native count, the released client's own IK
        solve of the recorded row, and (OEH) the receipts.

        A step the hooks did not see, an env action that is not the IK solve of the recorded EEF33 row, or a row no OEH
        receipt covers would mean something other than the recorded policy moved the robot. Missing files are
        reported by the importer and judge.
        """
        sidecar, native = plan.output / "policy-events.jsonl", plan.output / NATIVE_EPISODE
        try:
            steps = json.loads(native.read_text(encoding="utf-8")).get("native_steps")
            rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError, AttributeError):
            return []
        payloads = {kind: [row["payload"] for row in rows if isinstance(row, dict) and row.get("kind") == kind
                           and isinstance(row.get("payload"), dict)]
                    for kind in ("native_step_completed", "native_step_outside_episode", "action_proposed",
                                 "action_executed")}
        completed = payloads["native_step_completed"]
        issues = []
        if type(steps) is not int or [row.get("index") for row in completed] != list(range(steps)) or any(
                type(row.get("native_steps_before")) is not int or
                row.get("native_steps_after") != row["native_steps_before"] + 1 for row in completed):
            issues.append("the evaluator's simulator step records differ from the native step count")
        if payloads["native_step_outside_episode"]:
            issues.append("the simulator was stepped outside the policy episode")
        if any(row.get("solved") is not True or row.get("solves") != 1 for row in completed):
            issues.append("a simulator step's env action is not the released client's IK solve of exactly one "
                          "recorded EEF33 row")
        submitted = [row.get("sha256") for row in completed]
        expected = "action_executed" if plan.condition.policy.kind == "oeh" else "action_proposed"
        if [row.get("sha256") for row in payloads[expected]] != submitted:
            issues.append(f"simulator steps differ from the recorded {expected} actions")
        return issues

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        evidence = {"robocasa_gr1_launch": plan.output / "robocasa-gr1-launch.json",
                    "launcher_report": plan.output / "launcher.json",
                    "policy_server_log": plan.output / "policy-server.log",
                    "runtime_policy_config": plan.output / RUNTIME_POLICY_CONFIG}
        if plan.condition.policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(plan.condition)
            evidence["oeh_policy_config"] = path
            run = self.config.runs.get(plan.attempt_id)
            if cfg and run and isinstance(cfg.get("output"), str) and cfg["output"]:
                runtime = Path(cfg["output"]).resolve() / self.runtime_key(plan, run) / str(cfg.get("mode"))
                evidence.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return {name: path for name, path in evidence.items() if path is not None}


class RoboCasaGR1Judge:
    """Success is `run_eval`'s own reading of the step that ended the episode (`info["success"] or reward > 0`)."""

    def __init__(self, config: RoboCasaGR1Config):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        native_path = plan.output / NATIVE_EPISODE
        if result_path is None or not native_path.is_file():
            return NativeOutcome(False, False, None, None, None, None,
                                 "RoboCasa GR1 native episode record (native-episode.json) missing")
        try:
            success, scene = self._check(plan, json.loads(native_path.read_text(encoding="utf-8")))
            return NativeOutcome(True, True, success, float(success), scene, native_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return NativeOutcome(False, False, None, None, None, native_path,
                                 f"native RoboCasa GR1 result invalid: {exc}")

    def _check(self, plan: AttemptPlan, data: dict[str, Any]) -> tuple[bool, str]:
        c, settings, seed = self.config, self.config.benchmark_settings, plan.scenario.seed
        run_id(c, plan)  # this execution was launched by this campaign process
        limit = settings["native_step_limit"]
        expected = {"schema": NATIVE_SCHEMA, "env_id": c.env_id, "env_made": c.env_id, "seed": seed,
                    "env_seed": seed, "reset_seeds": [seed], "num_episodes": 1, "max_steps": limit,
                    "settle_steps": 0, "returned": 0, "policy_class": POLICY_CLASSES.get(plan.condition.policy.kind),
                    "policy_resets": 1, "hash_randomization": 0, "cwd": str(c.openwam_root)}
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"native episode {key} is {data.get(key)!r}, expected {value!r}")
        success, steps = data.get("success"), data.get("native_steps")
        terminated, truncated = data.get("terminated"), data.get("truncated")
        if not all(type(value) is bool for value in (success, terminated, truncated)):
            raise ValueError("the native episode's last step must record success, terminated and truncated")
        if type(steps) is not int or not 0 < steps <= limit or data.get("act_calls") != steps:
            raise ValueError(f"native step count {steps!r} with {data.get('act_calls')!r} policy calls is not one "
                             f"policy call per step within the limit {limit}")
        # run_eval's loop: the episode ends on the first step that succeeds, terminates or truncates, else at max_steps.
        ended = success or terminated or truncated
        if not ended and steps != limit:
            raise ValueError(f"the episode stopped after {steps} steps without success, termination or the step "
                             f"limit {limit}")
        scene = data.get("initial_scene_sha256")
        if not _hex64(scene):
            raise ValueError("the episode's initial scene was not fingerprinted (initial_scene_sha256)")
        self._check_log(plan, success, steps, ended, limit)
        return success, scene

    def _check_log(self, plan: AttemptPlan, success: bool, steps: int, ended: bool, limit: int) -> None:
        """`run_eval`'s own report: one `[RESULT] episode=0 success=... step=N` line when a step ended the episode,
        a `failed max_steps` line when it did not succeed, and the success rate over the one episode."""
        text = ANSI.sub("", (plan.output / "runner.log").read_text(errors="replace", encoding="utf-8"))
        ended_lines = re.findall(r"\[RESULT\] episode=(\d+) success=(True|False) step=(\d+) ", text)
        failed_lines = re.findall(r"\[RESULT\] episode=(\d+) failed max_steps=(\d+)", text)
        wanted = [("0", str(success), str(steps))] if ended else []
        if ended_lines != wanted:
            raise ValueError(f"runner log [RESULT] lines {ended_lines} are not {wanted}")
        if failed_lines != ([] if success else [("0", str(limit))]):
            raise ValueError(f"runner log failure lines {failed_lines} disagree with success {success}")
        rates = re.findall(r"Success rate:\s*(\d+)/(\d+) =>", text)
        if rates != [(str(int(success)), "1")]:
            raise ValueError(f"runner log success rate {rates} is not {int(success)}/1")
