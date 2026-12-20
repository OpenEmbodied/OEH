"""VLABench adapter: every condition runs OpenWAM's pinned `benchmarks/vlabench/single_eval.py`, which runs VLABench
cf588fe's own `Evaluator` on one frozen track episode.

An attempt is two processes started by `oeh_eval.vlabench_launch`: OpenWAM's WebSocket policy server (OpenWAM env,
released OpenWAM-Alpha-Sim-VLABench checkpoint, `oeh_eval.vlabench_server`, the same in every condition) and the
VLABench client (VLABench env), which runs single_eval.py's `main` with `single_eval.sh`'s argv for the case's track and
task and `--n-episodes 1`. Condition 1's agent is OpenWAM's released client object (`oeh_eval.vlabench_client`); the OEH
condition's is `oeh_policy.vlabench_entry` around that same object (`oeh_policy.vlabench_runner`), with its frozen OEH
policy config (review mode). The evaluator-side runner narrows the track's episode list to the case's episode, seeds
Python's and NumPy's global random state from the case before the scene is built, and records the episode as
`native-episode.json`; the native judgment is that record, cross-checked against the official `detail_info.json`,
`metrics.json`, single_eval's `evaluation_result.json` and the runner log. Each execution's native result directory
(`<attempt>/vlabench-eval/<run id>`) and OEH runtime directory are named after its run id, so an interrupted
execution's leftovers are never read as a later one's.

Classification (docs/benchmark-adapters/vlabench.md): the Evaluator swallows an exception inside an episode and leaves
the episode out of its metrics (evaluation/evaluator/base.py:83-93). A failure of the benchmark's own scene build,
reset, metrics or close, or dm_control's PhysicsError in a step (the ~1% `mjWARN_BADQACC` OpenWAM's README expects), is
the benchmark voiding the episode (contracts.NATIVE_VOID: excluded for every arm, never rerun). A failure of the
renderer behind `get_observation` is the device's (the client prints RENDER_MARKER; the campaign counts the attempt as
infrastructure). Any other failure ends the attempt as aborted. IK's "Failed to converge after 99 steps" is no failure:
the official loop steps on the returned joint targets anyway; the record counts it (`ik_failures`).
"""

from __future__ import annotations

import ast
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
from .contracts import (NATIVE_VOID, ActionContract, AttemptPlan, ComparisonSpec, ConditionSpec, LaunchSpec,
                        NativeOutcome, ScenarioSpec)
from .panel import PanelCase, load_case
from .record import atomic_json, sha_file
from . import codex_quota, runtime_config, serving, vlabench_launch
from .vlabench_client import (ALLOWED_RANDOMNESS, CASE_ENV, EVALUATOR_MODULES, NATIVE_EPISODE, NATIVE_SCHEMA,
                              RENDER_MARKER, SINGLE_EVAL_ENV, VOID_STAGES, case_seed, episode_sha256, randomness_keys,
                              step_limit)
from .vlabench_evidence import FIELDS

PINNED_VLABENCH_COMMIT = "cf588fe60c0c7282174fe979f5913170cfe69017"
EMPTY_DIFF_SHA256 = hashlib.sha256(b"").hexdigest()
PACKAGE = "VLABench"  # the package directory inside the checkout: VLABENCH_ROOT, as single_eval.sh sets it
EMBODIMENT = "single_arm_ee"
# The five tracks that ship frozen episode configs (configs/evaluation/tracks/ at cf588fe); track 5 has none.
TRACKS = ("track_1_in_distribution", "track_2_cross_category", "track_3_common_sense",
          "track_4_semantic_instruction", "track_6_unseen_texture")
CLIENT_MODULES = {"openwam_direct": "oeh_eval.vlabench_client", "oeh": "oeh_policy.vlabench_runner"}
# The agent VLABench's Evaluator is given, as the client reports its module (policy_module).
AGENT_MODULES = {"openwam_direct": "openwam2vlabench_interface", "oeh": "oeh_policy.vlabench_entry"}
# What the agent's predict returns (evaluation/evaluator/base.py:147): the released client's names for them.
ACTION_FIELDS = ("target_pos", "target_euler", "gripper_state")
COMPUTE_IDENTITY = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                    "policy_env_identity", "sim_env_identity")
# Where a review teacher's transport reads its credentials (oeh_policy.contracts.TEACHER_CREDENTIALS): a path only.
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
HOST = "127.0.0.1"
RESULT_DIR = "vlabench-eval"
# The oeh_eval modules a VLABench attempt executes (runner, sealing, this adapter, its launcher, server entry, client
# hooks and evidence). Reporting stays out, and so does the compile-time bench row (vlabench_provider, vlabench_emit).
# The launcher's process handling and the server entry are the bench.adapter common layer's (B1); B6 dropped
# robotwin_launch, libero_openwam and libero_official, which no VLABench module imports (R7.6, declared migration).
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "vlabench", "vlabench_launch",
                     "vlabench_server", "vlabench_client", "vlabench_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/launch", "bench_common/openwam_server")
# `openwam.deploy.server._build_argparser` at fa431ec, minus the path/transport flags: the official VLABench flow
# (`bash scripts/deploy.sh <ckpt_dir>`) passes none of these, so the deploy.yaml values stand (robotwin.SERVER_DEFAULTS).
SERVER_DEFAULTS = {"denoise_steps": None, "denoise_mode": None, "lead_modality": None, "variance_shift_alpha": None,
                   "linear_offset": None, "compile_enabled": None, "inference_mode": None,
                   "inference_horizon": None, "inference_delay_steps": None, "overrides": []}
# The Evaluator settings every episode runs with: single_eval.py:233-241 (fa431ec) passes max_substeps=1 and the
# config's metrics and visualization; the rest are Evaluator.__init__'s defaults (evaluation/evaluator/base.py:13-59 at
# cf588fe), which single_eval passes none of.
EVALUATOR_DEFAULTS = {"max_substeps": 1, "tolerance": 0.01, "intention_score_threshold": 0.1, "eval_unseen": False,
                      "unnorm_key": "primitive"}
# What single_eval.py's main prints (fa431ec single_eval.py:194-195, 253) that the judge reads back.
LOG_TASKS = re.compile(r"^\[vlabench\] tasks\s*: (.*)$", re.M)
LOG_EPISODES = re.compile(r"^\[vlabench\] episodes: (\d+)$", re.M)
LOG_RESULT = re.compile(r"^\[vlabench\] result -> (.+)$", re.M)
# The VLABench package files an episode's evaluation reads beyond those the client reports.
PACKAGE_FILES = ("utils/utils.py", "robots/base.py", "robots/single_arm/base.py", "robots/single_arm/franka.py",
                 "assets/base/default.xml", "assets/robots/franka_emika_panda/panda.xml")
OPENWAM_FILES = ("benchmarks/vlabench/policy_config.yml", "benchmarks/utils/__init__.py",
                 "benchmarks/utils/action_conversion.py", "benchmarks/utils/client.py", "benchmarks/utils/transport.py",
                 "configs/dataloader/vlabench.yaml", "scripts/deploy.py", "scripts/deploy.sh")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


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


def name2config(path: Path) -> dict[str, Any]:
    """The ``name2config`` literal of the pinned configs/__init__.py (series -> task names), read without importing."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "name2config"
                                                 for target in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise ValueError(f"{path} defines no name2config literal")


def same_number(left: Any, right: Any) -> bool:
    """Equal numbers, NaN equal to NaN (the official files write the KeyError patch's NaN intention score as NaN)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return (math.isnan(left) and math.isnan(right)) if math.isnan(left) or math.isnan(right) else left == right
    return False


def _python(prefix: str) -> Path:
    return Path(prefix).expanduser() / "bin/python"


def _weights(directory: Path | None) -> list[Path]:
    return sorted(directory.glob("checkpoint_step_*.safetensors")) if directory and directory.is_dir() else []


def _pinned_entry(cfg: Mapping[str, Any]) -> str | None:
    """The frozen OEH config's hash of the `oeh_policy/vlabench_entry.py` the client must import."""
    files = cfg.get("identity_files") if isinstance(cfg.get("identity_files"), dict) else {}
    found = [digest for path, digest in files.items() if Path(path).as_posix().endswith("/oeh_policy/vlabench_entry.py")]
    return found[0] if len(found) == 1 else None


@dataclass(frozen=True)
class VLABenchConfig:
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
        return "vlabench"

    @classmethod
    def load(cls, path: Path) -> "VLABenchConfig":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v3" or data.get("adapter") != "vlabench":
            raise ValueError("expected v3 VLABench campaign")
        settings = data.get("benchmark_settings")
        if not isinstance(settings, dict):
            raise ValueError("benchmark_settings must be an object")
        if settings.get("track") not in TRACKS:
            raise ValueError(f"VLABench track must be one of {list(TRACKS)} (track 5 ships no frozen episodes)")
        task = settings.get("task_name")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError("VLABench task_name must be a task name")
        if settings.get("source_commit") != PINNED_VLABENCH_COMMIT:
            raise ValueError(f"VLABench source must be the unmodified pin {PINNED_VLABENCH_COMMIT}")
        for key in ("native_step_limit", "track_episodes"):
            if type(settings.get(key)) is not int or settings[key] < 1:
                raise ValueError(f"VLABench {key} must be a positive integer")
        episode = settings.get("episode")
        if type(episode) is not int or not 0 <= episode < settings["track_episodes"]:
            raise ValueError("VLABench episode must index the track's episodes of the task")
        for key in ("track_sha256", "episode_config_sha256"):
            if not _hex64(settings.get(key)):
                raise ValueError(f"VLABench {key} must be a sha256")
        if settings.get("n_episodes") != 1:
            raise ValueError("VLABench campaigns run one native episode per attempt (n_episodes 1)")
        prefix = settings.get("client_prefix", [])
        if not isinstance(prefix, list) or not all(isinstance(item, str) and item for item in prefix):
            raise ValueError("client_prefix must be a list of argv words")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        seeds = parse_seeds(data.get("seeds"))
        if "task_panel" not in data:
            raise ValueError("VLABench campaigns bind one frozen task panel case (task_panel)")
        panel = load_case(data["task_panel"], "vlabench")
        case = panel.case
        for key in ("track", "task_name", "episode", "native_step_limit", "track_episodes"):
            if case.get(key) != settings.get(key):
                raise ValueError(f"{key} differs from the frozen panel case {panel.case_id}")
        if seeds != (episode,):
            raise ValueError("seeds must be exactly the panel case's track episode index")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        return cls(path, Path(data["benchmark_root"]).expanduser().resolve(),
                   Path(data["openwam_root"]).expanduser().resolve(), task, seeds, data["split"], settings,
                   data.get("assets", {}), conditions, comparisons, panel,
                   tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])))

    @property
    def package(self) -> Path:
        return self.root / PACKAGE

    @property
    def client_dir(self) -> Path:
        return self.openwam_root / "benchmarks/vlabench"

    @property
    def single_eval(self) -> Path:
        return self.client_dir / "single_eval.py"

    @property
    def official_client(self) -> Path:
        return self.client_dir / "openwam2vlabench_interface.py"

    @property
    def policy_config(self) -> Path:
        return self.client_dir / "policy_config.yml"

    @property
    def server_source(self) -> Path:
        return (self.openwam_root / "openwam/deploy/server.py").resolve()

    @property
    def deploy_config(self) -> Path:
        """Resolved, as the server reports the `--config` it read."""
        return (self.openwam_root / "configs/deploy.yaml").resolve()

    @property
    def track_file(self) -> Path:
        return self.package / "configs/evaluation/tracks" / f"{self.benchmark_settings['track']}.json"

    def source_files(self) -> dict[str, Path]:
        """What the pinned loop reads, keyed as the client's effective report keys them."""
        files = {f"vlabench:{name}": self.package / name for name in (
            "evaluation/evaluator/base.py", "envs/__init__.py", "envs/dm_env.py", "tasks/dm_task.py",
            "configs/__init__.py", "configs/task_config.json", "configs/robot_config.json")}
        files[f"vlabench:configs/evaluation/tracks/{self.benchmark_settings['track']}.json"] = self.track_file
        files["openwam:benchmarks/vlabench/single_eval.py"] = self.single_eval
        files["openwam:benchmarks/vlabench/openwam2vlabench_interface.py"] = self.official_client
        return files

    def pinned_files(self) -> tuple[Path, ...]:
        extra = [self.package / name for name in PACKAGE_FILES]
        extra += [self.openwam_root / name for name in OPENWAM_FILES]
        return (*self.source_files().values(), *extra, self.server_source, self.deploy_config)

    def effective_step_limit(self) -> int:
        """The Evaluator's max_episode_length for the task (evaluation/evaluator/base.py:72-75)."""
        configs = json.loads((self.package / "configs/task_config.json").read_text(encoding="utf-8"))
        return step_limit(configs, name2config(self.package / "configs/__init__.py"), self.task)

    def client_config(self) -> dict[str, Any]:
        """The released client config as single_eval.py's `_load_config` reads it (yaml.safe_load)."""
        try:
            import yaml
        except ImportError as exc:  # the campaign runner env reads the pinned YAML itself
            raise ValueError("PyYAML is required to read the pinned VLABench policy_config.yml") from exc
        value = yaml.safe_load(self.policy_config.read_text(encoding="utf-8")) or {}
        if not isinstance(value, dict):
            raise ValueError("the pinned VLABench policy_config.yml is not a mapping")
        return value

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
                raise ValueError(f"VLABench asset changed: {name}")
            files[str(path)] = expected
        files[str(self.panel.panel_path)] = self.panel.panel_sha256
        head = _git(self.root, "rev-parse", "HEAD").decode().strip()
        if head != settings["source_commit"]:
            raise ValueError("VLABench checkout is not at the frozen source commit")
        diff = hashlib.sha256(_git(self.root, "diff", "--binary", "HEAD")).hexdigest()
        if diff != EMPTY_DIFF_SHA256:
            raise ValueError("VLABench checkout has tracked modifications; the campaign runs it unmodified")
        limit = self.effective_step_limit()
        if limit != settings["native_step_limit"]:
            raise ValueError(f"native step limit {settings['native_step_limit']} differs from the pinned step limit "
                             f"{limit} for {self.task}")
        if files[str(self.track_file)] != settings["track_sha256"]:
            raise ValueError(f"{self.track_file.name} differs from the one the panel was drawn from")
        episodes = json.loads(self.track_file.read_text(encoding="utf-8")).get(self.task)
        if not isinstance(episodes, list) or len(episodes) != settings["track_episodes"]:
            raise ValueError(f"{self.track_file.name} lists {len(episodes or [])} episodes of {self.task}, the panel "
                             f"{settings['track_episodes']}")
        chosen = episodes[settings["episode"]]
        if episode_sha256(chosen) != settings["episode_config_sha256"]:
            raise ValueError("the track episode's config differs from the frozen one")
        unknown = randomness_keys(chosen) - ALLOWED_RANDOMNESS
        if unknown:
            raise ValueError(f"the track episode asks for randomness {sorted(unknown)} that no seed of OEH's reaches")
        client = self.client_config()
        # What every attempt's client must have loaded: these hashes, not the files as they are at launch.
        self.frozen.clear()
        self.frozen.update(
            sources={key: files[str(path)] for key, path in self.source_files().items()},
            evaluator={name: files[str(Path(__file__).parent / name)] for name in EVALUATOR_MODULES},
            official_client=files[str(self.official_client)], server=files[str(self.server_source)],
            deploy_config=files[str(self.deploy_config)], client=client,
            device=deploy_device(self.deploy_config.read_text(encoding="utf-8")))
        return {"files_sha256": files, "source_git_head": head, "source_tracked_diff_sha256": diff,
                "native_step_limit": limit, "episode_config_sha256": settings["episode_config_sha256"],
                "config_sha256": files[str(self.source_file)]}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("VLABench conditions name the OpenWAM checkpoint directory the server loads")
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
            benchmark="vlabench", task=self.task, seed=seed,
            reset={"track": settings["track"], "task_name": self.task, "episode": settings["episode"],
                   "episode_config_sha256": settings["episode_config_sha256"],
                   "case_seed": case_seed(settings["track"], self.task, settings["episode"]), "n_episodes": 1,
                   "native_step_limit": settings["native_step_limit"], "panel_case": self.panel.case_id,
                   "official_loop": "OpenWAM benchmarks/vlabench/single_eval.py, VLABench Evaluator.evaluate"},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract(representation="VLABench EE target per predict: (target_pos, target_euler, "
                                                 "gripper_state)",
                                  fields=tuple(condition.inputs["action_fields"]),
                                  frame="VLABench world frame; the Evaluator turns each target into joint targets by "
                                        "inverse kinematics (evaluation/evaluator/base.py:147-158)",
                                  units="metres; extrinsic xyz Euler angles in radians; two finger targets in metres "
                                        "(0.04 open, 0 closed)",
                                  limits=condition.inputs["action_limits"],
                                  max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("VLABench timestep.last() (the task's success conditions)",
                                 "the Evaluator's max_episode_length", "wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "VLABenchScenario":
        return VLABenchScenario(self)

    def make_judge(self) -> "VLABenchJudge":
        return VLABenchJudge(self)


def run_id(config: VLABenchConfig, plan: AttemptPlan) -> str:
    """The run id of the attempt's execution in this campaign process (set when it was launched)."""
    run = config.runs.get(plan.attempt_id)
    if not run:
        raise ValueError(f"no execution of {plan.attempt_id} was launched in this campaign process")
    return run


def result_root(plan: AttemptPlan, run: str) -> Path:
    """single_eval.py's --save-dir for one execution; the Evaluator writes under <it>/<track>."""
    return plan.output.resolve() / RESULT_DIR / run


class VLABenchScenario:
    # A renderer failure behind get_observation is the device's, never the arm's (oeh_eval.vlabench_client).
    crash_markers = (RENDER_MARKER,)

    def __init__(self, config: VLABenchConfig):
        self.config = config

    def runtime_key(self, plan: AttemptPlan, run: str) -> str:
        """The OEH runtime's directory name (`VLABENCH_RUN_ID`): the run id, unique per campaign output too."""
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run: str) -> list[Path]:
        """Native result and OEH runtime directories already named after this execution."""
        paths = [result_root(plan, run)]
        if plan.condition.policy.kind == "oeh":
            output = (self._oeh_config(plan.condition)[1] or {}).get("output")
            if isinstance(output, str) and output:
                paths.append(Path(output).resolve() / self.runtime_key(plan, run))
        return [path for path in paths if path.exists()]

    @staticmethod
    def review_issues(review: Mapping[str, Any]) -> list[str]:
        """The frozen teacher runs in the client process, whose transport reads the credential file the config names
        (a path; never opened here): a host without it would start the episode with no teacher to reach."""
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
            issues.append("the VLABench asset tree fingerprint must be frozen under assets")
        for path in c.pinned_files():
            if not path.is_file():
                issues.append(f"missing pinned VLABench/OpenWAM source: {path}")
        if policy.kind not in CLIENT_MODULES:
            issues.append("VLABench policy.kind must be openwam_direct or oeh")
        if policy.policy_dir != c.client_dir:
            issues.append("policy.dir must be the pinned OpenWAM benchmarks/vlabench directory")
        for label, prefix in (("OpenWAM server env (policy.env)", policy.policy_env),
                              ("VLABench client env (policy.eval_env)", policy.eval_env)):
            if not os.access(_python(prefix), os.X_OK):
                issues.append(f"{label} has no bin/python")
        directory = policy.checkpoint_dir
        if len(_weights(directory)) != 1 or not all(
                (directory / name).is_file() for name in ("config.yaml", "normalization_stats.npy")):
            issues.append("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                          "checkpoint_step_*.safetensors")
        if set(plan.scenario.permitted_observations) != set(FIELDS):
            issues.append("permitted observations must be exactly the released client's vision, state and instruction")
        if condition.inputs.get("action_type") != "ee":
            issues.append("the released VLABench client is an EE agent (control_mode ee): action_type must be ee")
        if tuple(condition.inputs.get("action_fields") or ()) != ACTION_FIELDS:
            issues.append(f"action fields must be the released client's predict return {list(ACTION_FIELDS)}")
        if not condition.inputs.get("action_limits"):
            issues.append("action limits must be frozen")
        budgets = condition.budgets
        if budgets.get("max_chunk_steps") != 1:
            issues.append("VLABench's Evaluator takes one target per predict: max_chunk_steps must be 1")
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
            issues.append("VLABench runs OEH review mode only: no condition has a slow brain (model.gpt_model_id)")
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
            issues.append(f"VLABench evidence requirements missing: {sorted(required - set(condition.evidence_requirements))}")
        if policy.kind == "oeh":
            issues.extend(self._oeh_issues(plan))
        return issues

    def _oeh_issues(self, plan: AttemptPlan) -> list[str]:
        """The frozen OEH policy config must name exactly this campaign's case, sources and weights."""
        c, condition, settings = self.config, plan.condition, self.config.benchmark_settings
        path, cfg, error = self._oeh_config(condition)
        if error:
            return [error]
        issues = []
        reference = condition.configuration.get("configuration_ref")
        if reference and not _unfilled(reference) and reference != sha_file(path):
            issues.append("configuration_ref differs from the frozen OEH policy config's sha256")
        if cfg.get("schema") != "oeh.policy.v1" or cfg.get("benchmark") != "vlabench":
            issues.append("OEH policy config must be an oeh.policy.v1 VLABench configuration")
        embodiment = cfg.get("embodiment")
        name = embodiment.get("profile", embodiment.get("name")) if isinstance(embodiment, dict) else embodiment
        if name != EMBODIMENT:
            issues.append(f"OEH embodiment profile must be {EMBODIMENT} for VLABench")
        if cfg.get("mode") != "review" or "vlabench" not in reviewable():
            issues.append(f"OEH policy config mode {cfg.get('mode')!r}; VLABench runs OEH review mode only")
        review = cfg.get("review") if isinstance(cfg.get("review"), dict) else {}
        teacher_model = (review.get("teacher") or {}).get("model")
        if condition.model.get("teacher_model_id") != teacher_model:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher_model!r}")
        issues.extend(self.review_issues(review))
        native = cfg.get("vlabench") if isinstance(cfg.get("vlabench"), dict) else {}
        for key, value in {"track": settings["track"], "task_name": c.task, "episode": settings["episode"]}.items():
            if native.get(key) != value:
                issues.append(f"OEH policy config vlabench.{key} differs from the campaign")
        output = cfg.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            # The runtime resolves it in the client's working directory, the campaign in its own.
            issues.append("OEH policy config output must be an absolute path")
        paths = {"root": c.root, "openwam_root": c.openwam_root, "official_client_path": c.official_client,
                 "single_eval_path": c.single_eval}
        weights = _weights(condition.policy.checkpoint_dir)
        if len(weights) == 1:
            paths["checkpoint_file"] = weights[0]
            paths["normalization_file"] = condition.policy.checkpoint_dir / "normalization_stats.npy"
        for key, value in paths.items():
            if not native.get(key) or Path(native[key]).expanduser().resolve() != value.resolve():
                issues.append(f"OEH policy config vlabench.{key} differs from the campaign")
        if native.get("source_commit", PINNED_VLABENCH_COMMIT) != settings["source_commit"]:
            issues.append("OEH policy config names another VLABench source commit")
        if cfg.get("native_step_limit") != settings["native_step_limit"]:
            issues.append("OEH policy config step limit differs from the campaign")
        digest = cfg.get("checkpoint_sha256")
        if not _hex64(digest) or hashlib.sha256(digest.encode()).hexdigest() != condition.model.get("checkpoint_sha256"):
            issues.append("OEH policy config checkpoint differs from the condition's weight set")
        if cfg.get("normalization_sha256") != condition.model.get("normalization_sha256"):
            issues.append("OEH policy config normalizer differs from the condition")
        if not Path(str(cfg.get("kernel", ""))).is_file():
            issues.append("OEH kernel named by the policy config is missing")
        if _pinned_entry(cfg) is None:
            issues.append("OEH policy config does not pin oeh_policy/vlabench_entry.py in identity_files")
        return issues

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the client must report the Evaluator is about to run with; it refuses to run otherwise."""
        c, settings, frozen = self.config, self.config.benchmark_settings, self.config.frozen
        if not frozen:
            raise ValueError("VLABench sources were not frozen in this campaign run")
        kind = plan.condition.policy.kind
        if kind == "oeh":
            module_sha256 = _pinned_entry(self._oeh_config(plan.condition)[1] or {})
        else:
            module_sha256 = frozen["official_client"]
        track = settings["track"]
        # single_eval.py:155-168 applies the CLI over the config; the client reports it without host, port, save_dir.
        client = {key: value for key, value in frozen["client"].items() if key not in ("host", "port", "save_dir")}
        client.update(eval_track=track, tasks=[c.task], n_episodes=1)
        return {"track": track, "task": c.task, "episode": settings["episode"],
                "case_seed": case_seed(track, c.task, settings["episode"]),
                "episode_config_sha256": settings["episode_config_sha256"],
                "track_episodes": settings["track_episodes"], "client": client,
                "evaluator": {"tasks": [c.task], "n_episodes": 1, **EVALUATOR_DEFAULTS,
                              "metrics": list(client.get("metrics", ["success_rate"])),
                              "visualization": bool(client.get("visualization", False))},
                "step_limit": settings["native_step_limit"], "agent": {"name": "openwam", "control_mode": "ee"},
                "files_sha256": dict(frozen["sources"]), "evaluator_sha256": dict(frozen["evaluator"]),
                "policy_module": {"name": AGENT_MODULES.get(kind), "sha256": module_sha256},
                "environment": {"VLABENCH_ROOT": str(c.package), "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                                "PYTHONHASHSEED": "0"},
                "save_dir": str(result_root(plan, run_id(c, plan)) / track), "cwd": str(c.openwam_root)}

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition (deploy.sh defaults)."""
        c, policy, frozen = self.config, plan.condition.policy, self.config.frozen
        if not frozen:
            raise ValueError("VLABench sources were not frozen in this campaign run")
        weights = _weights(policy.checkpoint_dir)
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": weights[0].name if len(weights) == 1 else None,
                "device": frozen["device"], "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": frozen["deploy_config"], "server_args": json.loads(json.dumps(SERVER_DEFAULTS))}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark: the arguments every VLABench condition's own server gets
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
        track = settings["track"]
        shared = serving.is_shared(compute)
        save = result_root(plan, run)
        # single_eval.sh's exports (VLABENCH_ROOT, MUJOCO_GL, PYOPENGL_PLATFORM, MUJOCO_EGL_DEVICE_ID; PYTHONPATH in
        # the launcher), the frozen device, a fixed hash seed for every condition, and the attempt's variables.
        client_env = {"VLABENCH_ROOT": str(c.package), "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                      "MUJOCO_EGL_DEVICE_ID": str(compute["env_gpu"]), "CUDA_VISIBLE_DEVICES": str(compute["env_gpu"]),
                      "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0", "OEH_EVAL_EVENTS": str(sidecar),
                      "OEH_EVAL_CONDITION": condition.id, SINGLE_EVAL_ENV: str(c.single_eval),
                      CASE_ENV: json.dumps({"track": track, "task": c.task, "episode": settings["episode"]},
                                           sort_keys=True),
                      runtime_config.EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True)}
        if policy.kind == "oeh":
            path, _, _ = self._oeh_config(condition)
            internal = {**condition.configuration, "policy_config": str(path)}  # resolved here, not in the client's cwd
            client_env.update({"OEH_POLICY_CONFIG": str(path), "VLABENCH_RUN_ID": self.runtime_key(plan, run),
                               "OEH_EVAL_INTERNAL_CONFIG": json.dumps(internal, sort_keys=True)})
        weights = _weights(policy.checkpoint_dir)
        server = [str(_python(policy.policy_env)), "-m", "oeh_eval.vlabench_server",
                  "--openwam-root", str(c.openwam_root), "--server-sha256", c.frozen["server"], "--",
                  "--config", str(c.deploy_config), "--ckpt-dir", str(policy.checkpoint_dir),
                  "--ckpt-name", weights[0].name, "--host", HOST, "--port", "{port}"]
        attempt_only = {"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG", "VLABENCH_RUN_ID", SINGLE_EVAL_ENV, CASE_ENV,
                        runtime_config.EXPECTED_ENV, codex_quota.CODEX_HOME_ENV}
        spec = {
            "schema": vlabench_launch.SCHEMA, "attempt_id": run, "condition": condition.id,
            "kind": policy.kind, "output": str(plan.output), "teardown_seconds": 5,
            "server": {"argv": server, "cwd": str(c.openwam_root), "log": "policy-server.log",
                       "ready_seconds": condition.budgets["server_ready_seconds"],
                       "environment": {"CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1",
                                       "OEH_EVAL_EVENTS": str(sidecar),
                                       runtime_config.EXPECTED_POLICY_ENV:
                                           json.dumps(self.expected_policy_runtime(plan), sort_keys=True)},
                       "unset": sorted(attempt_only)},
            "client": {"python": str(_python(policy.eval_env)), "module": CLIENT_MODULES[policy.kind],
                       "prefix": list(settings.get("client_prefix", [])), "cwd": str(c.openwam_root),
                       # single_eval.sh's argument order, one task and one episode of the case's track.
                       "arguments": ["--config", str(c.policy_config), "--eval-track", track, "--tasks", c.task,
                                     "--n-episodes", "1", "--save-dir", str(save),
                                     "--host", "{host}" if shared else HOST, "--port", "{port}"],
                       "pythonpath": [str(c.root), str(c.client_dir)],
                       "unset": sorted({"OEH_POLICY_CONFIG", "OEH_EVAL_INTERNAL_CONFIG", "VLABENCH_RUN_ID",
                                        "POLICY_CONFIG_PATH", "VLABENCH_SAVE_DIR", runtime_config.EXPECTED_POLICY_ENV,
                                        codex_quota.CODEX_HOME_ENV} - set(client_env)),
                       "environment": client_env},
        }
        if shared:  # the launcher leases a session of the service instead of starting the server
            spec["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute), compute["policy_gpu"])),
                               "attempt": run}  # unique per execution: two cases may share task, seed, arm
        spec_path = plan.output / "vlabench-launch.json"
        atomic_json(spec_path, spec)
        return LaunchSpec((sys.executable, "-m", "oeh_eval.vlabench_launch", str(spec_path)), c.openwam_root,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id},
                          int(condition.budgets["wall_seconds"]))

    def native_files(self, plan: AttemptPlan, run: str) -> dict[str, Path]:
        """Where the official loop writes: the Evaluator's metrics.json and the task's detail_info.json under
        <save-dir>/<track> (base.py:97-108), single_eval's evaluation_result.json under its openwam/ (:248-252)."""
        base = result_root(plan, run) / self.config.benchmark_settings["track"]
        return {"native_detail_info": base / self.config.task / "detail_info.json",
                "native_metrics": base / "metrics.json",
                "native_evaluation_result": base / "openwam" / "evaluation_result.json"}

    def result_path(self, plan: AttemptPlan, run: str) -> Path | None:
        """The task's detail_info.json the Evaluator wrote for this execution, if it wrote one."""
        path = self.native_files(plan, run)["native_detail_info"]
        return path if path.is_file() else None

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The evaluator's record of every simulator step must match the native count, and OEH's receipts.

        A step the hooks did not see (or one no OEH receipt covers) would mean something other than the recorded
        policy moved the robot. Missing files are reported by the importer and judge.
        """
        sidecar, native = plan.output / "policy-events.jsonl", plan.output / NATIVE_EPISODE
        try:
            data = json.loads(native.read_text(encoding="utf-8"))
            steps = data.get("native_steps")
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
        if data.get("evidence_mismatches"):
            issues.append(f"the evaluator's hooks recorded mismatches: {data['evidence_mismatches']}")
        return issues

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        evidence: dict[str, Path | None] = {"vlabench_launch": plan.output / "vlabench-launch.json",
                                            "launcher_report": plan.output / "launcher.json",
                                            "policy_server_log": plan.output / "policy-server.log"}
        run = self.config.runs.get(plan.attempt_id)
        if run:
            evidence.update(self.native_files(plan, run))
        if plan.condition.policy.kind == "oeh":
            path, cfg, _ = self._oeh_config(plan.condition)
            evidence["oeh_policy_config"] = path
            if cfg and run and isinstance(cfg.get("output"), str) and cfg["output"]:
                runtime = Path(cfg["output"]).resolve() / self.runtime_key(plan, run) / str(cfg.get("mode"))
                evidence.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return {name: path for name, path in evidence.items() if path is not None}


class VLABenchJudge:
    """Success is the Evaluator's own `success` for the episode (`timestep.last()` within max_episode_length), read
    from the evaluator-side record and cross-checked against the official files; the score is its progress score."""

    def __init__(self, config: VLABenchConfig):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        native_path = plan.output / NATIVE_EPISODE
        if not native_path.is_file():
            return NativeOutcome(False, False, None, None, None, None,
                                 "VLABench native episode record (native-episode.json) missing")
        try:
            data = json.loads(native_path.read_text(encoding="utf-8"))
            self._identity(plan, data)
            outcome = data.get("outcome")
            if outcome == "void":
                return self._void(plan, data, native_path)
            if outcome == "error":
                failure = data.get("failure") or {}
                return NativeOutcome(False, False, None, None, None, native_path,
                                     f"native VLABench episode failed in {failure.get('stage')}: "
                                     f"{failure.get('error')}: {failure.get('message')}")
            if outcome != "completed":
                raise ValueError(f"native episode outcome {outcome!r} is not completed, void or error")
            success, score, layout = self._completed(plan, data, result_path)
            return NativeOutcome(True, True, success, score, layout, native_path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return NativeOutcome(False, False, None, None, None, native_path, f"native VLABench result invalid: {exc}")

    def _identity(self, plan: AttemptPlan, data: dict[str, Any]) -> None:
        c, settings = self.config, self.config.benchmark_settings
        track, episode = settings["track"], settings["episode"]
        expected = {"schema": NATIVE_SCHEMA, "track": track, "task": c.task, "episode": episode, "episode_id": 0,
                    "episode_config_sha256": settings["episode_config_sha256"],
                    "track_episodes": settings["track_episodes"], "case_seed": case_seed(track, c.task, episode),
                    "cwd": str(c.openwam_root), "agent_resets": 1}
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"native episode {key} is {data.get(key)!r}, expected {value!r}")

    def _official(self, plan: AttemptPlan) -> dict[str, Path]:
        return self.config.make_scenario().native_files(plan, run_id(self.config, plan))

    def _void(self, plan: AttemptPlan, data: dict[str, Any], native_path: Path) -> NativeOutcome:
        """The Evaluator swallowed the episode's exception and left it out of its metrics (base.py:83-93): its
        detail_info.json lists no episode."""
        failure = data.get("failure") or {}
        stage, error = failure.get("stage"), failure.get("error")
        if stage not in VOID_STAGES or (stage == "env_step" and error != "PhysicsError"):
            raise ValueError(f"a failure in {stage} ({error}) does not void a VLABench episode")
        detail = self._official(plan)["native_detail_info"]
        if json.loads(detail.read_text(encoding="utf-8")) != []:
            raise ValueError("the Evaluator's detail_info.json lists an episode the record says it voided")
        return NativeOutcome(False, False, None, None, None, native_path,
                             f"{NATIVE_VOID}: VLABench's Evaluator dropped the episode after {error} in {stage} "
                             "(evaluation/evaluator/base.py:83-93 leaves it out of its metrics)")

    def _completed(self, plan: AttemptPlan, data: dict[str, Any], result_path: Path | None) -> tuple[bool, float, str]:
        c, settings = self.config, self.config.benchmark_settings
        limit = settings["native_step_limit"]
        if data.get("step_limit") != limit or data.get("load_env_calls") != 1:
            raise ValueError("the native episode ran with another step limit or built more than one scene")
        success, consumed, steps = data.get("success"), data.get("consumed_step"), data.get("native_steps")
        if type(success) is not bool or type(consumed) is not int or type(steps) is not int:
            raise ValueError("native success, consumed_step and native_steps are required")
        # base.py:157-168: a successful step breaks before `i += 1`; a failure runs every step of the limit.
        if (success and not (0 < steps <= limit and consumed == steps - 1)) or (
                not success and not (steps == limit and consumed == limit)):
            raise ValueError("native step count is inconsistent with the step limit and outcome")
        if data.get("predict_calls") != steps or data.get("ik_calls") != steps:
            raise ValueError("every native step must follow exactly one predict and one IK solve")
        if data.get("info_task") != c.task:
            raise ValueError("the Evaluator's info names another task")
        progress = data.get("progress_score")
        if isinstance(progress, bool) or not isinstance(progress, (int, float)) or not math.isfinite(progress):
            raise ValueError("native progress score must be a finite number")
        intention = data.get("intention_score")
        if intention is None and data.get("intention_score_unavailable") is not True:
            raise ValueError("native intention score missing")
        files = self._official(plan)
        if result_path is None or Path(result_path).resolve() != files["native_detail_info"].resolve():
            raise ValueError("the Evaluator wrote no detail_info.json for this execution's task")
        detail = json.loads(Path(result_path).read_text(encoding="utf-8"))
        if not isinstance(detail, list) or len(detail) != 1 or not isinstance(detail[0], dict):
            raise ValueError("detail_info.json must list exactly the one episode")
        row = detail[0]
        nan = float("nan")
        recorded_intention = nan if intention is None else intention
        if (row.get("task") != c.task or row.get("success") is not success or row.get("consumed_step") != consumed
                or not same_number(row.get("progress_score"), progress)
                or not same_number(row.get("intention_score"), recorded_intention)):
            raise ValueError("detail_info.json disagrees with the evaluator-side record")
        metrics = json.loads(files["native_metrics"].read_text(encoding="utf-8"))
        if not isinstance(metrics, dict) or set(metrics) != {c.task}:
            raise ValueError("metrics.json must hold exactly the case's task")
        expected_metrics = {"success_rate": float(success), "intention_score": recorded_intention,
                            "progress_score": float(progress)}
        task_metrics = metrics[c.task]
        if not isinstance(task_metrics, dict) or any(
                not same_number(task_metrics.get(key), expected_metrics[key]) for key in task_metrics) or \
                "success_rate" not in task_metrics:
            raise ValueError("metrics.json disagrees with the episode")
        result = json.loads(files["native_evaluation_result"].read_text(encoding="utf-8"))
        if not isinstance(result, dict) or set(result) != {c.task} or result[c.task].get("n_episodes") != 1 or any(
                not same_number(result[c.task].get(key), value) for key, value in task_metrics.items()):
            raise ValueError("single_eval's evaluation_result.json disagrees with metrics.json")
        self._check_log(plan, files["native_evaluation_result"])
        scene = data.get("initial_scene_sha256") or "scene-unrecorded"
        return success, float(progress), f"{settings['track']}/{c.task}/{settings['episode']}@{scene}"

    def _check_log(self, plan: AttemptPlan, result_file: Path) -> None:
        text = (plan.output / "runner.log").read_text(errors="replace", encoding="utf-8")
        if LOG_TASKS.findall(text) != [repr([self.config.task])]:
            raise ValueError(f"runner log must show single_eval resolving the one task {self.config.task!r}")
        if LOG_EPISODES.findall(text) != ["1"]:
            raise ValueError("runner log must show single_eval running one episode")
        written = [Path(item.strip()) for item in LOG_RESULT.findall(text)]
        if len(written) != 1 or written[0].resolve() != result_file.resolve():
            raise ValueError("runner log names another evaluation_result.json")
