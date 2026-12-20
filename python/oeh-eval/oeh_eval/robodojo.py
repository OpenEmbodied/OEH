"""RoboDojo's official runner and native judgment, wrapped without redefining either."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

from . import compute as compute_layout, serving, vulkan_compat
from .contracts import (NATIVE_VOID, ActionContract, AttemptPlan, ComparisonSpec, ConditionSpec, LaunchSpec,
                        NativeOutcome, ScenarioSpec)
from .config_common import parse_comparisons, parse_conditions, parse_seeds
from .direct_bridge import ALLOWED_OBSERVATION, RETENTION_ENV, parse_retention
from .install import (PINNED_OPENWAM_DEPLOY_SHA256, direct_adapter_issues,
                      oeh_adapter_issues, oeh_source_name)
from .panel import PanelCase, load_case
from .record import sha_file
from .runtime_config import EXPECTED_ENV, STEP_LIMIT_OVERRIDE_ENV


# The oeh_eval modules an attempt executes (the Codex quota gate among them). Reporting (report, tables, figures,
# matrix) stays out of the campaign identity, so a reporting fix never blocks resuming a campaign.
EXECUTION_MODULES = ("__init__", "campaign", "record", "robodojo", "direct_bridge", "runtime_config", "install",
                     "panel", "benchmarks", "config_common", "contracts", "codex_quota", "compute", "serving",
                     "robodojo_launch", "score_diagnostics", "camera_calibration", "vulkan_compat")

# Layout selection (rdmem campaign): one attempt runs exactly one frozen layout l of the official set through
# RoboDojo's own resume manifest. RoboDojo ee67a14's official loop walks the layouts of
# Assets/Eval_Layout/RoboDojo/<config_name>/<seed>/ in order (env/seed_manager/seed_manager.py:31-80), so with
# EVAL_NUM=1 it would always run layout 0. Its resume manifest (src/eval_client/main.py:139-181,
# eval_env.py:136-175) excludes the layout ids it lists; the runner writes one before launch that excludes every
# id except l. RoboDojo and XPolicyLab stay unmodified.
LAYOUT_SELECTION_METHOD = "robodojo_resume_manifest"
BENCHMARK_DIR = "RoboDojo"                            # env/global_configs.py BENCHMARK
RESUME_MANIFEST_COPY = "resume-manifest.json"         # the exact bytes the runner wrote (attached as resume_manifest)
LAYOUT_SELECTION_FILE = "layout-selection.json"       # what was written where, with its sha256 (layout_selection)
# The official files the mechanism depends on; hashed into the campaign identity when layout selection is on.
LAYOUT_SELECTION_SOURCES = ("src/eval_client/eval_env.py", "env/seed_manager/seed_manager.py",
                            "scripts/internal/run_policy_eval.sh")
# RoboDojo scripts/internal/run_policy_eval.sh (and XPolicyLab policy eval.sh) name the result directory with it.
ADDITIONAL_INFO_LINE = 'additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"'


def env_config_name(path: Path) -> str:
    """The `config_name` of a RoboDojo env_cfg file (arx_x5.yml: arx_x5), which names the layout directory."""
    match = re.search(r"(?m)^config_name:\s*([A-Za-z0-9_.-]+)\s*(?:#.*)?$", path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"{path} names no config_name")
    return match.group(1)


def official_layout_files(root: Path, config_name: str, seed: int, task: str) -> list[Path]:
    """The layout files the official SeedManager.init_eval enumerates, in its order (layout id = list index)."""
    directory = root / "Assets/Eval_Layout" / BENCHMARK_DIR / config_name / str(seed)
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    return sorted((path for path in directory.iterdir() if pattern.fullmatch(path.name)),
                  key=lambda path: int(path.stem.rsplit("_", 1)[-1]))


def _git_identity(root: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    return {"head": git("rev-parse", "HEAD"),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD").encode()).hexdigest(),
            "status": git("status", "--short", "--untracked-files=no")}


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _slug(value: Any, name: str) -> str:
    value = _required_string(value, name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{name} must be a safe path component")
    return value


@dataclass(frozen=True)
class RoboDojoConfig:
    source_file: Path
    root: Path
    xpolicylab_root: Path
    task: str
    seeds: tuple[int, ...]
    split: str
    env_cfg: str
    assets: Mapping[str, str]
    conditions: Mapping[str, ConditionSpec]
    comparisons: tuple[ComparisonSpec, ...]
    identity_files: tuple[Path, ...]
    panel: PanelCase | None = None
    layout_selection: Mapping[str, Any] | None = None
    # Which observation bytes the attempt keeps (direct_bridge.parse_retention); None keeps everything. Part of the
    # frozen identity (freeze_shared) and handed to the launch as OEH_EVAL_OBSERVATION_RETENTION.
    observation_evidence: Mapping[str, Any] | None = None

    @classmethod
    def load(cls, path: Path) -> "RoboDojoConfig":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "oeh.eval.campaign.v2" or data.get("benchmark") != "robodojo":
            raise ValueError("expected oeh.eval.campaign.v2 RoboDojo configuration")
        split = data.get("split")
        if split not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        for comparison in comparisons:
            if comparison.left not in conditions or comparison.right not in conditions:
                raise ValueError(f"comparison {comparison.id} references an unknown condition")
            # Isaac Sim's rendering is not reproducible run to run, so a pair may match the initial observation
            # without its images (initial_state_sha256) instead of byte for byte.
            if ("actual_layout" not in comparison.match_on or
                    not {"initial_observation_sha256", "initial_state_sha256"} & set(comparison.match_on)):
                raise ValueError("RoboDojo comparisons require actual layout and initial observation")
            if set(comparison.match_on) - {"actual_layout", "initial_observation_sha256", "initial_state_sha256",
                                           "seed"}:
                raise ValueError("unknown RoboDojo matching field")
        seeds = parse_seeds(data.get("seeds"))
        task = _slug(data.get("task"), "task")
        panel = None
        if "task_panel" in data:
            panel = load_case(data["task_panel"], "robodojo")
            if panel.case["runtime_task"] != task:
                raise ValueError("task differs from the frozen panel case")
            if seeds != (panel.case["eval_seed"],):
                raise ValueError("seeds must be exactly the frozen panel case eval_seed")
        selection = data.get("layout_selection")
        if selection is not None:
            if panel is None:
                raise ValueError("layout_selection needs a frozen panel case")
            if not isinstance(selection, dict) or set(selection) != {"method", "layout_count"} or \
                    selection["method"] != LAYOUT_SELECTION_METHOD:
                raise ValueError(f"layout_selection must be {{method: {LAYOUT_SELECTION_METHOD}, layout_count}}")
            count, layout = selection["layout_count"], panel.case.get("layout_id")
            if type(count) is not int or count < 1 or type(layout) is not int or not 0 <= layout < count:
                raise ValueError("layout_selection needs layout_count >= 1 and the panel layout_id below it")
        retention = data.get("observation_evidence")
        if retention is not None:
            retention = parse_retention(retention)  # refuses an unknown policy before any attempt runs
        root = Path(data["robodojo_root"]).expanduser().resolve()
        return cls(
            source_file=path, root=root,
            xpolicylab_root=Path(data["xpolicylab_root"]).expanduser().resolve(),
            task=task, seeds=seeds, split=split,
            env_cfg=_slug(data.get("env_cfg"), "env_cfg"),
            assets=data.get("assets", {}),
            conditions=conditions, comparisons=comparisons,
            identity_files=tuple(Path(p).expanduser().resolve() for p in data.get("identity_files", [])),
            panel=panel, layout_selection=selection, observation_evidence=retention,
        )

    @property
    def benchmark(self) -> str:
        return "robodojo"

    @property
    def benchmark_settings(self) -> dict[str, Any]:
        return {"env_cfg": self.env_cfg}

    @property
    def openwam_launch(self) -> dict[str, str]:
        """The OpenWAM source and deploy config handed to every condition's launcher, as identical strings.

        XPolicyLab's setup_eval_policy_server.sh defaults OPENWAM_ROOT to ``<launched adapter>/OpenWAM`` and
        passes it (and ``<root>/configs/deploy.yaml``) to the Model, so each adapter would otherwise report a
        different path, and one without an ``OpenWAM`` link a path that does not exist.
        """
        root = self.xpolicylab_root / "policy/OpenWAM/OpenWAM"
        return {"OPENWAM_ROOT": str(root), "OPENWAM_DEPLOY_CONFIG": str(root / "configs/deploy.yaml")}

    def make_scenario(self) -> "RoboDojoScenario":
        return RoboDojoScenario(self)

    def make_judge(self) -> "RoboDojoJudge":
        expected = None if self.panel is None else str(self.panel.case["layout_id"])
        return RoboDojoJudge(expected_layout=expected)

    def scenario(self, seed: int, condition_id: str) -> ScenarioSpec:
        condition = self.conditions[condition_id]
        action = ActionContract(
            representation="absolute dual-arm end-effector pose",
            fields=("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"),
            frame="RoboDojo environment-relative world; quaternion wxyz",
            units="metres, radians and gripper opening [0,1]",
            limits=condition.inputs["action_limits"],
            max_chunk_steps=int(condition.budgets["max_chunk_steps"]),
        )
        return ScenarioSpec(
            benchmark="robodojo", task=self.task, seed=seed,
            reset={"method": "RoboDojo native reset", "eval_seed": seed, "num_envs": 1,
                   **({} if self.panel is None else {"panel_case": self.panel.case_id,
                                                      "layout_id": self.panel.case["layout_id"]})},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=action, budgets=condition.budgets,
            terminal_conditions=("RoboDojo native terminal", "RoboDojo task step limit",
                                 "configured wall-clock limit"), assets=self.assets,
        )

    def freeze_shared(self) -> dict[str, Any]:
        files = {str(self.source_file): sha_file(self.source_file)}
        for path in self.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        for path in (self.root / "scripts/robodojo.sh", self.root / "src/eval_client/main.py",
                     self.xpolicylab_root / "policy/OpenWAM/deploy.py",
                     vulkan_compat.DEFAULT_WRAPPER,
                     vulkan_compat.DEFAULT_WRAPPER.with_name("vulkan_probe.py"),
                     *(Path(__file__).with_name(f"{name}.py") for name in EXECUTION_MODULES)):
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        hook = Path(__file__).parents[1] / "ops/stmem-hooks/sitecustomize.py"
        if hook.is_file():
            files[str(hook)] = sha_file(hook)
        for source, expected in self.assets.items():
            path = Path(source).expanduser().resolve()
            if not path.is_file() or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"asset manifest path/hash invalid: {source}")
            actual = sha_file(path)
            if actual != expected:
                raise ValueError(f"asset manifest changed: {source}")
            files[str(path)] = actual
        if self.panel is not None:
            files[str(self.panel.panel_path)] = self.panel.panel_sha256
            layout = self.panel.case["layout"]
            path = self.root / layout["path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            if sha_file(path) != layout["sha256"]:
                raise ValueError(f"panel layout changed: {layout['path']}")
            files[str(path)] = layout["sha256"]
        if self.layout_selection is not None:
            for relative in LAYOUT_SELECTION_SOURCES:
                path = self.root / relative
                if not path.is_file():
                    raise FileNotFoundError(path)
                files[str(path)] = sha_file(path)
        summarizer = self.root / "scripts/internal/summarize_result.py"
        if summarizer.is_file():
            files[str(summarizer)] = sha_file(summarizer)
        return {"config_sha256": files[str(self.source_file)], "files_sha256": files,
                "openwam_launch_env": self.openwam_launch,
                **({"layout_selection": dict(self.layout_selection)} if self.layout_selection is not None else {}),
                **({"observation_evidence": dict(self.observation_evidence)}
                   if self.observation_evidence is not None else {}),
                "robodojo_git": _git_identity(self.root),
                "xpolicylab_git": _git_identity(self.xpolicylab_root)}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files: dict[str, str] = {}
        for name in ("deploy.py", "model.py", "deploy.yml", "eval.sh",
                     "setup_eval_policy_server.sh", "setup_eval_env_client.sh"):
            path = condition.policy.policy_dir / name
            if path.is_file():
                files[str(path)] = sha_file(path)
        if condition.policy.kind == "oeh":
            source_name = oeh_source_name(condition.policy.policy_dir)
            if source_name:
                source_model = condition.policy.policy_dir.parent / source_name / "model.py"
                if source_model.is_file():
                    files[str(source_model)] = sha_file(source_model)
        for path in condition.identity_files:
            if not path.is_file():
                raise FileNotFoundError(path)
            files[str(path)] = sha_file(path)
        observed = None
        if condition.model.get("backend_plugin"):
            # A model backend plugin (WallX): its own checkpoint, by oeh_policy.contracts' rule; the policy entry's
            # checkpoint_dir is only what the official launcher is handed and is not the model that runs.
            from oeh_policy.contracts import backend_checkpoint_identity
            observed, normalization = backend_checkpoint_identity(condition.model["backend_ckpt_dir"])
            if condition.model.get("checkpoint_sha256") != observed:
                raise ValueError("backend checkpoint identity differs from frozen condition")
            if condition.model.get("normalization_sha256") != normalization:
                raise ValueError("backend normalizer identity differs from frozen condition")
        elif condition.policy.checkpoint_dir is not None:
            directory = condition.policy.checkpoint_dir
            for name in ("config.yaml", "normalization_stats.npy"):
                path = directory / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                files[str(path)] = sha_file(path)
            weights = sorted(directory.glob("*.safetensors"))
            if not weights:
                raise FileNotFoundError("checkpoint has no safetensors weights")
            for path in weights:
                files[str(path)] = sha_file(path)
            observed = hashlib.sha256("".join(files[str(p)] for p in weights).encode()).hexdigest()
            if condition.model.get("checkpoint_sha256") != observed:
                raise ValueError("checkpoint weight identity differs from frozen condition")
            if condition.model.get("normalization_sha256") != files[str(directory / "normalization_stats.npy")]:
                raise ValueError("normalizer identity differs from frozen condition")
        return {"files_sha256": files, "checkpoint_weight_set_sha256": observed,
                "compute": condition.compute}

    def freeze(self) -> dict[str, Any]:
        return {"shared": self.freeze_shared(), "conditions": {
            condition_id: self.freeze_condition(condition) for condition_id, condition in self.conditions.items()}}


class RoboDojoScenario:
    # Isaac Sim's own reports of a lost GPU (pod d24tuddy2218c0, L40S, driver 580.159.04, 2026-09-28: a GPU page
    # fault during scene setup). The simulator then hung instead of exiting; campaign._SimulatorCrashWatch stops such
    # a run after a grace period and counts the attempt as infrastructure.
    crash_markers = ("GPU crash is detected", "ERROR_DEVICE_LOST", "A GPU crash occurred")

    def __init__(self, config: RoboDojoConfig):
        self.config = config
        self.runs: dict[str, str] = {}

    def preflight(self, plan: AttemptPlan) -> list[str]:
        c = self.config
        condition = plan.condition
        policy = condition.policy
        issues = []
        if c.panel is not None and not c.panel.complete:
            issues.append("task panel is not frozen for every benchmark it covers; no episode may run before it is")
        if c.layout_selection is not None:
            issues.extend(self._layout_issues())
        for path in (c.root / "scripts/robodojo.sh", c.root / "src/eval_client/main.py",
                     policy.policy_dir / "eval.sh", policy.policy_dir / "deploy.py",
                     policy.policy_dir / "deploy.yml", policy.policy_dir / "model.py",
                     policy.policy_dir / "setup_eval_policy_server.sh",
                     policy.policy_dir / "setup_eval_env_client.sh"):
            if not path.is_file():
                issues.append(f"missing: {path}")
        official_deploy = c.xpolicylab_root / "policy/OpenWAM/deploy.py"
        if official_deploy.is_file() and sha_file(official_deploy) != PINNED_OPENWAM_DEPLOY_SHA256:
            issues.append("official OpenWAM eval_one_episode source differs from tested revision")
        if not Path(c.openwam_launch["OPENWAM_ROOT"]).is_dir():
            issues.append(f"official OpenWAM source missing: {c.openwam_launch['OPENWAM_ROOT']}")
        deploy = policy.policy_dir / "deploy.yml"
        if deploy.is_file() and not re.search(r"(?m)^eval_batch:\s*false\s*(?:#.*)?$", deploy.read_text(encoding="utf-8")):
            issues.append("single-episode trials require eval_batch: false")
        try:  # a driver-595 host never runs the known crashing renderer start (vulkan_compat)
            vulkan_compat.decide(os.environ, compute_layout.live_gpu())
        except ValueError as exc:
            issues.append(f"vulkan compatibility: {exc}")
        shared = serving.is_shared(condition.compute)
        if policy.kind == "openwam_direct":
            issues.extend(direct_adapter_issues(policy.policy_dir, shared=shared))
            if policy.checkpoint_dir is None:
                issues.append("direct OpenWAM requires a local checkpoint directory to freeze")
        elif policy.kind == "oeh":
            issues.extend(oeh_adapter_issues(policy.policy_dir))
        required_evidence = {"native_result", "initial_observation", "proposed_actions", "runner_log"}
        if policy.kind == "oeh":
            required_evidence.update({"executed_actions", "oeh_admission", "oeh_receipt"})
        missing_evidence = required_evidence - set(condition.evidence_requirements)
        if missing_evidence:
            issues.append(f"RoboDojo evidence requirements missing: {sorted(missing_evidence)}")
        if not condition.inputs.get("action_limits") or not c.assets or not condition.budgets:
            issues.append("assets, action limits and budgets must be frozen")
        permitted = set(condition.inputs.get("permitted_observations", ()))
        if not {"vision", "state"}.issubset(permitted) or permitted - ALLOWED_OBSERVATION:
            issues.append("permitted observations must contain vision/state and only supported policy fields")
        compute_fields = ("policy_gpu_model", "env_gpu_model", "driver_version",
                          "simulator_version", "policy_env_identity", "sim_env_identity")
        if any(not condition.compute.get(field) or str(condition.compute.get(field)).startswith("FILL_")
               for field in compute_fields):
            issues.append("compute device, driver, simulator and environments must be frozen")
        layout_issues = serving.static_issues(condition.compute, "xpolicylab")
        issues.extend(layout_issues)
        if serving.block(condition.compute).get("mode") == "external" and not layout_issues:
            issues.extend(serving.external_issues(condition.compute))
        if shared and policy.checkpoint_dir is None:
            issues.append("shared serving compares the service's checkpoint with the condition's: freeze checkpoint_dir")
        elif shared and not layout_issues:
            try:
                expected = self.expected_service(condition)
            except OSError as exc:
                issues.append(f"shared serving: cannot identify the official adapter or deploy config: {exc}")
            else:
                issues.extend(serving.live_issues(compute_layout.bound(condition.compute), expected, "xpolicylab"))
        if type(condition.budgets.get("native_step_limit")) is not int or condition.budgets["native_step_limit"] < 1:
            issues.append("numeric RoboDojo native step limit must be frozen")
        if any(str(value).startswith("FILL_") for value in condition.model.values() if isinstance(value, str)):
            issues.append("model identity has unresolved placeholder")
        wall = condition.budgets.get("wall_seconds")
        if "wall_seconds" not in condition.budgets or (wall is not None and (type(wall) is not int or wall < 1)):
            issues.append("wall_seconds must be null or positive")
        if policy.kind == "oeh" and not condition.configuration:
            issues.append("OEH internal configuration is not frozen")
        if condition.model.get("gpt_model_id"):
            for name in ("gpt_model_id", "gpt_provider", "gpt_inputs", "usage_source"):
                if not condition.model.get(name):
                    issues.append(f"model identity missing {name}")
        return issues

    def command(self, plan: AttemptPlan, run_id: str) -> list[str]:
        c = self.config
        policy = plan.condition.policy
        compute = compute_layout.bound(plan.condition.compute)  # a runner bound to GPU k: k (matrix run --gpu)
        return ["bash", str(c.root / "scripts/robodojo.sh"), "eval",
                "--policy-dir", str(policy.policy_dir), "--task", c.task,
                "--ckpt", policy.checkpoint_name, "--policy-env", policy.policy_env,
                "--eval-env", policy.eval_env, "--env-cfg", c.env_cfg,
                "--action-type", plan.condition.inputs["action_type"], "--seed", str(plan.scenario.seed),
                "--eval-num", "1", "--policy-gpu", str(compute["policy_gpu"]), "--env-gpu", str(compute["env_gpu"])]

    def expected_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """What the GPU's shared service must have built its engine from (`shared_openwam.xpolicylab_view`): this
        condition's checkpoint, the OpenWAM source and deploy config every launcher hands the Model, and the official
        adapter whose constructor loaded it."""
        c = self.config
        launch = c.openwam_launch
        model = c.xpolicylab_root / "policy/OpenWAM/model.py"
        return {"ckpt_dir": str(Path(condition.policy.checkpoint_dir).resolve()),
                "openwam_root": str(Path(launch["OPENWAM_ROOT"]).resolve()),
                "openwam_deploy_config": str(Path(launch["OPENWAM_DEPLOY_CONFIG"]).resolve()),
                "deploy_config_sha256": sha_file(Path(launch["OPENWAM_DEPLOY_CONFIG"])),
                "model_module": "XPolicyLab.policy.OpenWAM.model", "model_sha256": sha_file(model),
                "env_cfg_type": c.env_cfg, "action_type": condition.inputs["action_type"]}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark's GPU (the xpolicylab flavor): the official XPolicyLab Model,
        built with the model_cfg an exclusive launcher hands it for this checkpoint (setup_eval_policy_server.sh), in
        the condition's policy env, with RoboDojo and the OpenWAM source importable as the launcher makes them."""
        c, policy = self.config, condition.policy
        if policy.checkpoint_dir is None:
            raise ValueError("shared serving needs the condition's checkpoint_dir")
        deploy = (c.xpolicylab_root / "policy/OpenWAM/deploy.yml").read_text(encoding="utf-8")
        device = re.search(r"(?m)^device:\s*([^\s#]+)", deploy)
        launch = c.openwam_launch
        model_cfg = {"action_type": condition.inputs["action_type"], "env_cfg_type": c.env_cfg,
                     "ckpt_dir": str(policy.checkpoint_dir), "openwam_root": launch["OPENWAM_ROOT"],
                     "openwam_deploy_config": launch["OPENWAM_DEPLOY_CONFIG"],
                     "device": device.group(1) if device else "cuda"}
        python = Path(policy.policy_env) / "bin/python"
        return {"python": str(python), "cwd": str(c.root), "flavor": "xpolicylab",
                "args": ["--flavor", "xpolicylab", "--model-cfg", json.dumps(model_cfg, sort_keys=True),
                         "--port", "{port}"],
                "official": [],
                "env": {"PYTHONPATH": os.pathsep.join([str(c.root), launch["OPENWAM_ROOT"]]),
                        "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                        "PYTHONWARNINGS": "ignore::UserWarning"}}

    def launch(self, plan: AttemptPlan, run_id: str, sidecar: Path) -> LaunchSpec:
        self.runs[plan.attempt_id] = run_id
        # PYTHONFAULTHANDLER: a native crash in the simulator or policy server prints its Python traceback. The
        # policy server that died sending its final drain (finding L13) left none; the same in every condition.
        environment = {"ROBODOJO_RUN_ID": run_id, "EVAL_NUM": "1", "PYTHONFAULTHANDLER": "1",
                       "ROBODOJO_MAX_BASH_RETRIES": "0", "OEH_EVAL_EVENTS": str(sidecar),
                       "OEH_EVAL_CONDITION": plan.condition.id,
                       "OEH_EVAL_ENDPOINT": plan.condition.policy.endpoint or "",
                       "OEH_EVAL_PERMITTED_OBSERVATIONS": ",".join(plan.scenario.permitted_observations),
                       "OEH_EVAL_INTERNAL_CONFIG": json.dumps(plan.condition.configuration, sort_keys=True),
                       EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True),
                       **self.config.openwam_launch}
        if "step_limit_override" in plan.condition.budgets:  # opt-in; absent, the environment is unchanged
            environment[STEP_LIMIT_OVERRIDE_ENV] = str(plan.condition.budgets["native_step_limit"])
        if plan.condition.policy.checkpoint_dir is not None:
            environment["OPENWAM_CKPT_DIR"] = str(plan.condition.policy.checkpoint_dir)
        if self.config.observation_evidence is not None:
            environment[RETENTION_ENV] = json.dumps(self.config.observation_evidence, sort_keys=True)
        if self.config.layout_selection is not None:
            environment["OEH_EVAL_LAYOUT_ID"] = str(self.write_resume_manifest(plan, run_id)["layout_id"])
        command = self.command(plan, run_id)
        # Isaac Sim 5.1 on a driver-595 host: through the pinned Vulkan compatibility wrapper (oeh_eval.vulkan_compat,
        # ops/vulkan-compat); on any other host, or with OEH_VULKAN_COMPAT=off, the command is unchanged.
        compat = vulkan_compat.decide(os.environ, compute_layout.live_gpu())
        command = vulkan_compat.wrap(command, compat, gpu_index=compute_layout.bound(plan.condition.compute)["env_gpu"])
        if serving.is_shared(plan.condition.compute):
            # The same runner, holding a session of this GPU's shared service for the whole attempt.
            manifest = serving.manifest_path(serving.block(plan.condition.compute),
                                             compute_layout.bound(plan.condition.compute)["policy_gpu"])
            command = [sys.executable, "-m", "oeh_eval.robodojo_launch", "--manifest", str(manifest),
                       "--attempt", run_id, "--", *command]  # unique per execution, not per task/seed/arm
        return LaunchSpec(
            command=tuple(command), cwd=self.config.root,
            environment=environment,
            wall_seconds=plan.condition.budgets["wall_seconds"],
            provenance={"vulkan_compat": compat},
        )

    # ------------------------------------------------------------ layout selection (resume manifest)

    def _layout_issues(self) -> list[str]:
        c = self.config
        issues = []
        for relative in ("src/eval_client/main.py", *LAYOUT_SELECTION_SOURCES):
            if not (c.root / relative).is_file():
                issues.append(f"layout selection: official file missing: {c.root / relative}")
        runner = c.root / "scripts/internal/run_policy_eval.sh"
        if runner.is_file() and ADDITIONAL_INFO_LINE not in runner.read_text(encoding="utf-8"):
            issues.append("layout selection: run_policy_eval.sh no longer names the result directory "
                          f"{ADDITIONAL_INFO_LINE!r}; the resume manifest path would not be the official one")
        try:
            files = official_layout_files(c.root, env_config_name(c.root / "env_cfg" / f"{c.env_cfg}.yml"),
                                          c.seeds[0], c.task)
        except (OSError, ValueError) as exc:
            return issues + [f"layout selection: {exc}"]
        layout = c.panel.case["layout"]["path"]
        if len(files) != c.layout_selection["layout_count"]:
            issues.append(f"layout selection: the official loop enumerates {len(files)} layouts, the config froze "
                          f"{c.layout_selection['layout_count']}")
        elif files[c.panel.case["layout_id"]].resolve() != (c.root / layout).resolve():
            issues.append(f"layout selection: official layout id {c.panel.case['layout_id']} is "
                          f"{files[c.panel.case['layout_id']].name}, not the panel's {layout}")
        return issues

    def resume_manifest_path(self, plan: AttemptPlan, run_id: str) -> Path:
        """Where RoboDojo's main.py looks for this execution's resume manifest (main.py:139-153, relative to the
        RoboDojo root, the eval client's working directory)."""
        c = self.config
        additional_info = (f"ckpt_name={plan.condition.policy.checkpoint_name},"
                           f"action_type={plan.condition.inputs['action_type']}")
        return (c.root / "eval_result" / BENCHMARK_DIR / c.task / plan.condition.policy.policy_dir.name /
                env_config_name(c.root / "env_cfg" / f"{c.env_cfg}.yml") / f"{plan.scenario.seed}_{additional_info}" /
                f"_resume_{run_id}.json")

    def write_resume_manifest(self, plan: AttemptPlan, run_id: str) -> dict[str, Any]:
        """Before launch: the official resume manifest that leaves exactly the panel layout for the official loop.

        The payload has the fields EvalEnv.persist_resume_manifest writes (eval_env.py:677-697) and no save_dir, so
        the result directory stays the one named after the run id. Its exact bytes and a description (path,
        sha256, layout) are written into the attempt directory and attached to the seal.
        """
        c = self.config
        issues = self._layout_issues()
        if issues:
            raise ValueError("; ".join(issues))
        layout_id, count = c.panel.case["layout_id"], c.layout_selection["layout_count"]
        path = self.resume_manifest_path(plan, run_id)
        config_name = path.parent.parent.name
        payload = {"run_id": run_id, "task_name": c.task, "policy_name": plan.condition.policy.policy_dir.name,
                   "config_name": config_name, "eval_seed": plan.scenario.seed,
                   "additional_info": path.parent.name.split("_", 1)[1],
                   "success_nums": 0, "fail_nums": 0, "unstable_nums": 0, "total_score": 0.0,
                   "completed_layout_ids": [],
                   "abandoned_layout_ids": [index for index in range(count) if index != layout_id],
                   "details": {}, "restart_count": 0}
        data = (json.dumps(payload, indent=2) + "\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:  # never reuse a manifest: the run id is fresh per execution
            stream.write(data)
        (plan.output / RESUME_MANIFEST_COPY).write_bytes(data)
        layout_file = official_layout_files(c.root, config_name, plan.scenario.seed, c.task)[layout_id]
        record = {"schema": "oeh.eval.robodojo_layout_selection.v1", "method": LAYOUT_SELECTION_METHOD,
                  "run_id": run_id, "panel_case": c.panel.case_id, "eval_seed": plan.scenario.seed,
                  "layout_id": layout_id, "layout_count": count,
                  "layout_file": str(layout_file.relative_to(c.root)), "layout_sha256": sha_file(layout_file),
                  "manifest_path": str(path), "manifest_sha256": hashlib.sha256(data).hexdigest(),
                  "abandoned_layout_ids": payload["abandoned_layout_ids"],
                  "expect_in_runner_log": [f"[main] resuming from manifest {path.relative_to(c.root)}",
                                           f"[SeedManager] init_eval resume filter: excluded={count - 1} "
                                           f"remaining=1/{count}"]}
        (plan.output / LAYOUT_SELECTION_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        # One method for both sources: the layout selection (rdmem line) and the OEH runtime's own events and seal
        # (review of L13). The merge of those lines first produced two definitions, and Python kept only the last.
        evidence: dict[str, Path] = {}
        if self.config.layout_selection is not None:
            evidence["resume_manifest"] = plan.output / RESUME_MANIFEST_COPY
            evidence["layout_selection"] = plan.output / LAYOUT_SELECTION_FILE
        run_id = self.runs.get(plan.attempt_id)
        events = self.policy_runtime_events(plan, run_id) if run_id else None
        if events is not None:
            evidence["oeh_runtime_events"] = events
            evidence["oeh_runtime_seal"] = events.with_name("seal.json")
        return evidence

    def evidence_issues(self, plan: AttemptPlan) -> list[str]:
        """The official loop must have read the manifest and been left exactly one layout (its own log lines)."""
        if self.config.layout_selection is None:
            return []
        try:
            record = json.loads((plan.output / LAYOUT_SELECTION_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ["layout selection record missing"]
        try:
            log = (plan.output / "runner.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ["layout selection: runner.log missing"]
        return [f"layout selection not confirmed by the official loop: runner.log lacks {line!r}"
                for line in record["expect_in_runner_log"] if line not in log]

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """Eval client settings every condition must actually run with."""
        return {"task_name": self.config.task, "env_cfg_type": self.config.env_cfg,
                "num_envs": 1, "seed": plan.scenario.seed,
                "step_lim": plan.condition.budgets["native_step_limit"]}

    def run_leftovers(self, plan: AttemptPlan, run_id: str) -> list[Path]:
        """Anything already named after this execution's run id: native results or an OEH runtime dir."""
        base = self.config.root / "eval_result/RoboDojo" / self.config.task / plan.condition.policy.policy_dir.name
        found = sorted(base.rglob(run_id)) if base.is_dir() else []
        policy_config = plan.condition.configuration.get("policy_config")
        if policy_config:
            try:
                output = json.loads(Path(policy_config).read_text(encoding="utf-8")).get("output")
            except (OSError, ValueError):
                output = None
            if output and (Path(output) / run_id).exists():
                found.append(Path(output) / run_id)
        return found

    def policy_runtime_events(self, plan: AttemptPlan, run_id: str) -> Path | None:
        """Watch the sealed runtime directly when a failed final drain never reaches the sidecar."""
        if plan.condition.policy.kind != "oeh":
            return None
        policy_config = plan.condition.configuration.get("policy_config")
        if not policy_config:
            return None
        try:
            config = json.loads(Path(policy_config).read_text(encoding="utf-8"))
            output, mode = config["output"], config["mode"]
            if not isinstance(output, str) or not isinstance(mode, str) or not output or not re.fullmatch(r"[A-Za-z0-9_-]+", mode):
                return None
            return Path(output) / run_id / mode / "events.jsonl"
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def result_path(self, plan: AttemptPlan, run_id: str) -> Path | None:
        base = self.config.root / "eval_result/RoboDojo" / self.config.task / plan.condition.policy.policy_dir.name
        matches = [p for p in base.rglob("_result.json") if p.parent.name == run_id] if base.exists() else []
        if len(matches) > 1:
            raise ValueError("multiple native result files for one trial")
        return matches[0] if matches else None

class RoboDojoJudge:
    def __init__(self, expected_layout: str | None = None):
        self.expected_layout = expected_layout

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        if result_path is None:
            return self._voided(plan, None) or NativeOutcome(False, False, None, None, None, None,
                                                             "native result missing")
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
            details = data["details"]
            if details == {} and data.get("eval_time") == 0 and (voided := self._voided(plan, result_path)):
                return voided
            if not isinstance(details, dict) or len(details) != 1 or data["eval_time"] != 1:
                raise ValueError("one native detail and eval_time=1 required")
            row = next(iter(details.values()))
            if type(row["success"]) is not bool or type(row["layout_id"]) is not int:
                raise ValueError("native success/layout type invalid")
            score = row["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("native score invalid")
            if not 0 <= score <= 1:
                raise ValueError("native score outside [0,1]")
            if data.get("success_rate") != float(row["success"]):
                raise ValueError("native aggregate disagrees with detail")
            if self.expected_layout is not None and str(row["layout_id"]) != self.expected_layout:
                raise ValueError(f"native layout {row['layout_id']} differs from frozen panel layout "
                                 f"{self.expected_layout}")
            return NativeOutcome(True, True, row["success"], float(score),
                                 str(row["layout_id"]), result_path)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return NativeOutcome(False, False, None, None, None, result_path, f"native result invalid: {exc}")

    @staticmethod
    def _voided(plan: AttemptPlan, result_path: Path | None) -> NativeOutcome | None:
        """RoboDojo judged no episode because it counted this one unstable: at reset, or mid-episode when a scripted
        support arm failed its setup (make_kong, imitate_sorting_sequence; ee67a14 eval_env.py:786-794). The official
        loop's last line says so (main.py:429); an exception skip reads Unstable nums: 0 and stays invalid."""
        try:
            log = (plan.output / "runner.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        counts = re.findall(r"Success nums: (\d+), Fail nums: (\d+), Unstable nums: (\d+)", log)
        if not counts or counts[-1][:2] != ("0", "0") or int(counts[-1][2]) < 1:
            return None
        return NativeOutcome(False, False, None, None, None, result_path,
                             f"{NATIVE_VOID}: RoboDojo counted the episode unstable (Unstable nums: {counts[-1][2]}) "
                             "and leaves it out of its eval total")
