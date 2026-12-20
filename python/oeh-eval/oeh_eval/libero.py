"""LIBERO, LIBERO-Plus and LIBERO-Pro through OpenWAM's pinned official loop.

Every condition runs `benchmarks/<libero|libero-plus>/single_eval.py` (XPolicyLab
fa431ec; LIBERO-Pro, for which OpenWAM ships no folder, runs `benchmarks/libero` on
its perturbed suites) against a policy server started for that attempt by
`oeh_eval.libero_launch`: condition 1 (`openwam_direct`) the official OpenWAM
server with a transparent evidence shim, OEH conditions (`oeh`)
`oeh_policy.libero_server` with the frozen OEH policy config. The campaign freezes
task, init state, seed, client protocol (copied from the pinned
`policy_config.yml`), checkpoint and server flags; both entry points report what
they actually ran with; the judge reads the official `native-results/results.json`.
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

from . import codex_quota, serving
from .benchmarks import reviewable
from .config_common import parse_comparisons, parse_conditions, parse_seeds
from .contracts import ActionContract, AttemptPlan, ComparisonSpec, ConditionSpec, LaunchSpec, NativeOutcome, ScenarioSpec
from .libero_launch import SCHEMA as LAUNCH_SCHEMA
from .libero_official import FOLDERS
from .libero_openwam import OFFICIAL_SERVER_FLAGS, server_argv
from .panel import PanelCase, load_case
from .record import plain, sha_file
from .runtime_config import EXPECTED_ENV, EXPECTED_POLICY_ENV

# Official per-suite step budgets (policy_config.yml max_steps_by_suite); libero_90 is not served.
SUITES = {"libero_spatial": 600, "libero_object": 600, "libero_goal": 600, "libero_10": 700}
OFFICIAL_SEED = {"libero": (42, "environment"), "libero_plus": (10000, "official_global"),
                 "libero_pro": (42, "environment")}
# LIBERO-Pro (Zxy-MLlab/LIBERO-PRO eafdb80): 20 perturbed suites <base suite>_<perturbation>, each listing its base
# suite's ten task names in order, with their own bddl_files/<suite>/ and init_files/<suite>/ (from HF, not in git:
# ops/pod/32_libero_pro.sh).
PRO_PERTURBATIONS = ("object", "swap", "env", "lan", "task")
# The pinned single_eval sends `task.language`, which LIBERO-Pro derives from the unchanged task file name: a `lan`
# paraphrase never reaches the policy (the episode is the base task) and a `task` redefinition is judged on a goal the
# policy is never told. Neither can run through the pinned loop.
PRO_UNDELIVERED = ("lan", "task")
# The task map lists `env` suites, but no revision of HF datasets/zhouxueyang/LIBERO-Pro (2025-11-05 .. 2026-07-22)
# holds their BDDL or init files (checked on the first dev pod, 2026-10-06), so none can run.
PRO_UNPUBLISHED = ("env",)
# policy_config.yml's max_steps_by_suite names the base suites only: single_eval gives every perturbed suite the
# top-level max_steps (libero_10_* included, 600 where libero_10 has 700).
PRO_MAX_STEPS = 600
# ops/pod/32_libero_pro.sh records every perturbed task's file digests and init-state count here (state/).
PRO_MANIFEST, PRO_MANIFEST_SCHEMA = "libero-pro-manifest.json", "oeh.eval.libero_pro_files.v1"
PERMITTED = ("images", "prompt", "state")
ACTION_LIMITS = {"native": "libero_osc7", "low": -1.0, "high": 1.0}
POLICY_KINDS = ("openwam_direct", "oeh")
DIRECT_EVIDENCE = {"native_result", "initial_observation", "proposed_actions", "runner_log"}
OEH_EVIDENCE = DIRECT_EVIDENCE | {"executed_actions", "oeh_admission", "oeh_receipt"}
COMPUTE_FIELDS = ("policy_gpu_model", "env_gpu_model", "driver_version", "simulator_version",
                  "policy_env_identity", "sim_env_identity")
PLUS_CATEGORIES = ("Objects Layout", "Camera Viewpoints", "Robot Initial States", "Language Instructions",
                   "Light Conditions", "Background Textures", "Sensor Noise")
# Where a review teacher's transport reads its credentials (oeh_policy.contracts.TEACHER_CREDENTIALS): a path only.
TEACHER_CREDENTIAL_FILES = ("api_key_file", "codex_accounts_file", "claude_accounts_file")
# Client protocol keys, copied from the pinned policy_config.yml (num_trials is the campaign's 1).
PROTOCOL_KEYS = ("seed", "rng_mode", "num_trials", "max_steps", "settle_steps", "settle_action",
                 "camera_height", "camera_width", "head_camera_key", "left_wrist_camera_key",
                 "right_wrist_camera_key", "image_transform", "action_mode", "send_state", "state_dim",
                 "action_indices", "action_clip", "reseed_each_trial", "fail_on_incomplete", "debug")
# sha256 of the official loop at XPolicyLab fa431ecd893ee706883e64fe5fe1464ec8cd928d.
_UTILS = {
    "benchmarks/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "benchmarks/utils/__init__.py": "61c0389d3fafcadcdcf0f83c6cdd0da6ffde4a82751c93499d7b3200d917554a",
    "benchmarks/utils/client.py": "20295a27c95656d028a766acc94629dab10f0f011a48b56851726caaf332cb50",
    "benchmarks/utils/transport.py": "f7793c446bfa83a52f8f6672bbd9c56ee304294d10859d8ecb745bc53ff3ffb6",
    "benchmarks/utils/action_conversion.py": "a7ff51ed7194798a59f5f463bd9a50d69415b17981ad203e4e1c6563cd9a1940",
}
PINNED_LOOP_SHA256 = {
    "libero": {**_UTILS,
               "benchmarks/libero/single_eval.py": "d1ba41bdfae5e3c647f77a6059c8a6095f493d1facc28de43d70bbd3ae386aef",
               "benchmarks/libero/openwam2libero_interface.py":
                   "eae994124e4632a1210ad455a6d6b66d0887c22e2e1853fb04f7c28d5b7890b0",
               "benchmarks/libero/policy_config.yml": "d4211e25b46ec5e164b3662f4ed06743bef2be9ca8243f7c41b14e631f1a89cf"},
    "libero_plus": {**_UTILS,
                    "benchmarks/libero-plus/single_eval.py":
                        "44e6bd321f9a1754defbf9a1f14fd000950058f95cb89fcb8ce00e6fba6d746f",
                    "benchmarks/libero-plus/openwam2libero_interface.py":
                        "eae994124e4632a1210ad455a6d6b66d0887c22e2e1853fb04f7c28d5b7890b0",
                    "benchmarks/libero-plus/policy_config.yml":
                        "364855ecd9350b35035590981ff11d15196de60a1461f3bfc5ebf5a41a216209"},
}
PINNED_LOOP_SHA256["libero_pro"] = PINNED_LOOP_SHA256["libero"]  # the same loop, on LIBERO-Pro's suites
HOST = "127.0.0.1"
# The oeh_eval modules a LIBERO attempt executes (runner, sealing, Codex quota gate, this adapter, its launcher,
# official-loop hooks and evidence). Reporting (report, tables, figures, matrix) stays out of the campaign identity.
EXECUTION_MODULES = ("__init__", "campaign", "record", "contracts", "config_common", "panel", "benchmarks",
                     "runtime_config", "codex_quota", "compute", "serving", "libero", "libero_launch", "libero_official",
                     "libero_openwam", "libero_direct", "libero_evidence",
                     # the bench.adapter common layer these modules import (oeh_eval.bench_common)
                     "bench_common/__init__", "bench_common/argv", "bench_common/openwam_server")


def _git_identity(root: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    return {"head": git("rev-parse", "HEAD"),
            "tracked_diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD").encode()).hexdigest()}


def _hex40(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"{name} must be a full 40-character git commit")
    return value


def _absolute(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not Path(value).expanduser().is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return Path(value).expanduser().resolve()


def task_map(path: Path) -> dict[str, list[str]]:
    """The pinned `libero_task_map` literal, read without importing LIBERO."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise ValueError(f"unreadable task map {path}: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "libero_task_map"
                                                for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise ValueError(f"no libero_task_map literal in {path}")


def plus_bddl_name(task_name: str) -> str:
    """The BDDL file LIBERO-Plus opens for a task, relative to ``bddl_files/<suite>/``.

    LIBERO-Plus 4976dc3 ``envs/env_wrapper.py`` (ControlEnv.__init__): a name holding both ``_view_`` and
    ``_initstate_`` is the task before ``_view_`` under a camera / robot-init perturbation, and the loader opens
    that task's BDDL; single_eval passes the full ``<name>.bddl``, which does not exist.
    """
    if "_view_" in task_name and "_initstate_" in task_name:
        parts = task_name.split("_view_")
        if len(parts) != 2:  # the loader unpacks exactly two parts
            raise ValueError(f"LIBERO-Plus cannot split task name {task_name!r} at _view_")
        return parts[0] + ".bddl"
    return task_name + ".bddl"


def plus_init_states_file(suite: str, task_name: str) -> str | None:
    """The init-states file LIBERO-Plus loads for a task, relative to ``init_files/``; None where it resolves none.

    LIBERO-Plus 4976dc3 ``benchmark/__init__.py`` Benchmark.get_task_init_states (single_eval calls it), rule for
    rule: the later matches in the last group override the earlier ones, as upstream's sequential ``if``s do.
    """
    file = f"{task_name}.pruned_init"
    if "_language_" in file:
        return f"{suite}/{file.split('_language_')[0]}.pruned_init"
    if "_view_" in file:
        return f"{suite}/{file.split('_view_')[0]}.pruned_init"
    path = None
    if "_table_" in file:
        path = suite + "/" + re.sub(r"_table_\d+", "", file)
    if "_tb_" in file:
        path = suite + "/" + re.sub(r"_tb_\d+", "", file)
    if "_light_" in file:
        path = f"{suite}/{file.split('_light_')[0]}.pruned_init"
    if "_add_" in file or "_level" in file:
        path = f"libero_newobj/{suite}/{file}"
    return path


def pro_suite(suite: Any) -> tuple[str, str]:
    """(base suite, perturbation) of a LIBERO-Pro suite the pinned loop can run; ValueError for any other name."""
    base, _, kind = suite.rpartition("_") if isinstance(suite, str) else ("", "", "")
    if base not in SUITES or kind not in PRO_PERTURBATIONS:
        raise ValueError(f"LIBERO-Pro suite must be <{'|'.join(SUITES)}>_<{'|'.join(PRO_PERTURBATIONS)}>, "
                         f"got {suite!r}")
    if kind in PRO_UNDELIVERED:
        raise ValueError(f"LIBERO-Pro {suite}: the pinned single_eval sends task.language, derived from the unchanged "
                         f"task file name, so a {kind!r} perturbation never reaches the policy")
    if kind in PRO_UNPUBLISHED:
        raise ValueError(f"LIBERO-Pro {suite}: no revision of HF datasets/zhouxueyang/LIBERO-Pro publishes "
                         f"the {kind!r} suites' BDDL or init files")
    return base, kind


def pro_task_files(root: Path, names: Mapping[str, Any], suite: str, index: int, name: str) -> dict[str, Path]:
    """The BDDL and init states LIBERO-Pro's loader opens for a perturbed task, and its base task's BDDL.

    A perturbed suite lists the base suite's tasks in the base order (LIBERO-PRO eafdb80 libero_suite_task_map.py),
    and Task.problem_folder is the perturbed suite: bddl_files/<suite>/<name>.bddl and
    init_files/<suite>/<name>.pruned_init.
    """
    base, _ = pro_suite(suite)
    if (names.get(base) or [])[index:index + 1] != [name]:
        raise ValueError(f"LIBERO-Pro {suite}[{index}] is {name!r}, not {base}'s task {index}")
    package = root / "libero/libero"
    return {"bddl": package / "bddl_files" / suite / f"{name}.bddl",
            "init": package / "init_files" / suite / f"{name}.pruned_init",
            "base_bddl": package / "bddl_files" / base / f"{name}.bddl"}


def check_pro_task(suite: str, name: str, digests: Mapping[str, str], case: Mapping[str, Any]) -> None:
    """A perturbed task runs only when its BDDL differs from the base task's (a byte-identical one would run the base
    task under the perturbation's name) and its files are the ones the panel froze, when the panel names them."""
    if digests["bddl"] == digests["base_bddl"]:
        raise ValueError(f"LIBERO-Pro {suite}/{name}.bddl is byte-identical to the base task's: a no-op perturbation")
    for key, value in (case.get("files") or {}).items():
        if digests.get(key) != value:
            raise ValueError(f"LIBERO-Pro {suite}/{name}: {key} sha256 {digests.get(key)} is not the panel's {value}")


def _check_settings(benchmark: str, settings: Any) -> None:
    if not isinstance(settings, dict):
        raise ValueError("benchmark_settings must be an object")
    required = {"suite", "task_id", "task_name", "init_state_index", "source_commit", "openwam_commit",
                "protocol", "openwam_server"}
    if benchmark == "libero_plus":
        required.add("category")
    if required - set(settings):
        raise ValueError(f"LIBERO settings missing: {sorted(required - set(settings))}")
    if benchmark == "libero_pro":
        pro_suite(settings["suite"])
    elif settings["suite"] not in SUITES:
        raise ValueError(f"suite must be one the pinned single_eval supports: {sorted(SUITES)}")
    if type(settings["task_id"]) is not int or settings["task_id"] < 0:
        raise ValueError("task_id must be a nonnegative integer")
    if not isinstance(settings["task_name"], str) or \
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", settings["task_name"]):
        raise ValueError("task_name must be a safe path component")
    index = settings["init_state_index"]
    # LIBERO has 50 init states per task; LIBERO-Plus's official protocol is one rollout from trial 0.
    if type(index) is not int or not (0 <= index < 50) or (benchmark == "libero_plus" and index != 0):
        raise ValueError("init_state_index must be 0..49 (LIBERO) or 0 (LIBERO-Plus)")
    _hex40(settings["source_commit"], "source_commit")
    _hex40(settings["openwam_commit"], "openwam_commit")
    protocol = settings["protocol"]
    if not isinstance(protocol, dict) or set(protocol) != set(PROTOCOL_KEYS):
        raise ValueError(f"protocol must declare exactly {sorted(PROTOCOL_KEYS)}")
    if (protocol["seed"], protocol["rng_mode"]) != OFFICIAL_SEED[benchmark]:
        raise ValueError(f"{benchmark} seed/rng_mode must be the official {OFFICIAL_SEED[benchmark]}")
    budget = PRO_MAX_STEPS if benchmark == "libero_pro" else SUITES[settings["suite"]]
    if protocol["num_trials"] != 1 or protocol["max_steps"] != budget:
        raise ValueError("one trial with the official per-suite max_steps is required")
    server = settings["openwam_server"]
    if not isinstance(server, dict) or set(server) != {"deploy_config", "device", "flags"}:
        raise ValueError("openwam_server must declare deploy_config, device and flags")
    _absolute(server["deploy_config"], "openwam_server.deploy_config")
    if not isinstance(server["device"], str) or not server["device"]:
        raise ValueError("openwam_server.device must be a device string")
    if server["flags"] != OFFICIAL_SERVER_FLAGS:
        raise ValueError(f"openwam_server.flags must be the official scheduler's {OFFICIAL_SERVER_FLAGS}")
    if benchmark == "libero_plus":
        if settings["category"] not in PLUS_CATEGORIES:
            raise ValueError(f"category must be one of {PLUS_CATEGORIES}")
        base = settings.get("base_task")
        if base is not None and (not isinstance(base, str) or not settings["task_name"].startswith(base)):
            raise ValueError("base_task must prefix the perturbed task_name")


def check_comparisons(conditions: Mapping[str, ConditionSpec], comparisons: tuple[ComparisonSpec, ...]) -> None:
    for comparison in comparisons:
        if not {"actual_layout", "initial_observation_sha256"}.issubset(comparison.match_on):
            raise ValueError("LIBERO comparisons require actual layout and initial observation")
        for side in (comparison.left, comparison.right):
            # A path that is absent (e.g. `policy.env` for `policy.policy_env`) could never match.
            spec = plain(conditions[side])
            for dotted in comparison.require_equal:
                value: Any = spec
                for part in dotted.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                if value is None:
                    raise ValueError(f"comparison {comparison.id}: {dotted} is absent or null in {side}")


def _check_panel(benchmark: str, settings: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    """The campaign runs exactly its frozen panel case."""
    protocol = settings["protocol"]
    expected = {"suite": settings["suite"], "task_id": settings["task_id"], "task_name": settings["task_name"],
                "init_state_index": settings["init_state_index"], "seed": protocol["seed"],
                "max_steps": protocol["max_steps"]}
    actual = dict(case)
    if benchmark == "libero_plus":
        actual.setdefault("init_state_index", 0)
        actual.setdefault("num_trials", 1)
        expected["num_trials"] = 1
        category = case.get("category", case.get("domain") if case.get("domain") in PLUS_CATEGORIES else None)
        actual["category"] = category
        expected["category"] = settings["category"]
        for key in ("difficulty_level", "base_task"):
            if key in case or key in settings:
                expected[key] = settings.get(key)
    if benchmark == "libero_pro":
        expected["base_suite"], expected["perturbation"] = pro_suite(settings["suite"])
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{key} differs from the frozen panel case: campaign {value!r}, "
                             f"panel {actual.get(key)!r}")


@dataclass(frozen=True)
class LiberoConfig:
    source_file: Path
    benchmark: str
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
    digests: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def load(cls, path: Path) -> "LiberoConfig":
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        benchmark = data.get("adapter")
        if data.get("schema") != "oeh.eval.campaign.v3" or benchmark not in FOLDERS:
            raise ValueError("expected an oeh.eval.campaign.v3 config with adapter libero, libero_plus or libero_pro")
        if data.get("split") not in {"development", "sealed"}:
            raise ValueError("split must be development or sealed")
        settings = data.get("benchmark_settings")
        _check_settings(benchmark, settings)
        conditions = parse_conditions(data.get("conditions"))
        comparisons = parse_comparisons(data.get("comparisons", []), conditions)
        check_comparisons(conditions, comparisons)
        seeds = parse_seeds(data.get("seeds"))
        if seeds != (settings["protocol"]["seed"],):
            raise ValueError("seeds must be exactly the official seed; init_state_index selects the episode")
        if "task_panel" not in data:
            raise ValueError("LIBERO campaigns must bind a frozen task_panel case")
        panel = load_case(data["task_panel"], benchmark)
        _check_panel(benchmark, settings, panel.case)
        assets = data.get("assets", {})
        if not isinstance(assets, dict):
            raise ValueError("assets must map paths to sha256")
        return cls(path, benchmark, _absolute(data.get("benchmark_root"), "benchmark_root"),
                   _absolute(data.get("openwam_root"), "openwam_root"), settings["task_name"], seeds,
                   data["split"], settings, assets, conditions, comparisons, panel)

    @property
    def folder(self) -> str:
        return FOLDERS[self.benchmark]

    @property
    def protocol(self) -> Mapping[str, Any]:
        return self.benchmark_settings["protocol"]

    @property
    def client_config(self) -> Path:
        return self.openwam_root / "benchmarks" / self.folder / "policy_config.yml"

    @property
    def deploy_config(self) -> Path:
        return Path(self.benchmark_settings["openwam_server"]["deploy_config"]).expanduser().resolve()

    @property
    def server_source(self) -> Path:
        return self.openwam_root / "openwam/deploy/server.py"

    def digest(self, path: Path) -> str:
        """sha256 of a file, computed once per content signature (checkpoints are ~25 GB)."""
        path = path.resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino)
        if key not in self.digests:
            self.digests[key] = sha_file(path)
        return self.digests[key]

    def _protocol_from_pinned(self) -> dict[str, Any]:
        """The client protocol as the pinned policy_config.yml defines it for this suite."""
        try:
            import yaml
        except ImportError as exc:  # the campaign runner env reads the pinned YAML itself
            raise ValueError("PyYAML is required to read the pinned policy_config.yml") from exc
        official = yaml.safe_load(self.client_config.read_text(encoding="utf-8")) or {}
        suite = self.benchmark_settings["suite"]
        values = {key: official.get(key) for key in PROTOCOL_KEYS}
        values["num_trials"] = 1  # the campaign's one trial, passed on the official CLI
        values["max_steps"] = (official.get("max_steps_by_suite") or {}).get(suite, official.get("max_steps"))
        return values

    def _task_identity(self, files: dict[str, str]) -> dict[str, Any]:
        s = self.benchmark_settings
        suite, index, name = s["suite"], s["task_id"], s["task_name"]
        map_path = self.root / "libero/libero/benchmark/libero_suite_task_map.py"
        names = task_map(map_path).get(suite)
        files[str(map_path)] = self.digest(map_path)
        # single_eval builds the suite with task_order_index 0, the map's own order.
        if not isinstance(names, list) or not index < len(names) or names[index] != name:
            raise ValueError(f"pinned task map has no task {name!r} at {suite}[{index}]")
        if self.benchmark == "libero_pro":
            return self._pro_task_identity(files, task_map(map_path))
        # The files the pinned loader opens: LIBERO the task's own; LIBERO-Plus resolves perturbed names.
        plus = self.benchmark == "libero_plus"
        bddl = self.root / "libero/libero/bddl_files" / suite / (plus_bddl_name(name) if plus else f"{name}.bddl")
        init_file = plus_init_states_file(suite, name) if plus else f"{suite}/{name}.pruned_init"
        if init_file is None:
            raise ValueError(f"LIBERO-Plus resolves no init-states file for {name!r}")
        init = self.root / "libero/libero/init_files" / init_file
        files[str(bddl)] = self.digest(bddl)
        files[str(init)] = self.digest(init)
        identity: dict[str, Any] = {"suite": suite, "task_id": index, "task_name": name,
                                    "bddl_file": str(bddl), "bddl_sha256": files[str(bddl)],
                                    "init_states_file": str(init), "init_states_sha256": files[str(init)],
                                    "init_state_index": s["init_state_index"]}
        if not plus:
            return identity
        path = self.root / "libero/libero/benchmark/task_classification.json"
        files[str(path)] = self.digest(path)
        rows = [row for row in json.loads(path.read_text(encoding="utf-8")).get(suite, []) if row.get("id") == index + 1]
        if len(rows) != 1 or rows[0].get("name") != name:
            raise ValueError(f"task_classification.json has no {suite} id {index + 1} named {name!r}")
        row = rows[0]
        if row.get("category") != s["category"]:
            raise ValueError(f"pinned category {row.get('category')!r} differs from {s['category']!r}")
        if "difficulty_level" in s and row.get("difficulty_level") != s["difficulty_level"]:
            raise ValueError(f"pinned difficulty_level {row.get('difficulty_level')!r} differs")
        identity["classification"] = row
        return identity

    def _pro_task_identity(self, files: dict[str, str], names: Mapping[str, Any]) -> dict[str, Any]:
        """LIBERO-Pro: the perturbed suite's own BDDL and init states, hashed beside the base task's BDDL."""
        s = self.benchmark_settings
        suite, index, name = s["suite"], s["task_id"], s["task_name"]
        paths = pro_task_files(self.root, names, suite, index, name)
        digests = {}
        for key, path in paths.items():
            files[str(path)] = digests[key] = self.digest(path)
        check_pro_task(suite, name, digests, self.panel.case)
        base_suite, perturbation = pro_suite(suite)
        return {"suite": suite, "task_id": index, "task_name": name, "base_suite": base_suite,
                "perturbation": perturbation, "bddl_file": str(paths["bddl"]), "bddl_sha256": digests["bddl"],
                "init_states_file": str(paths["init"]), "init_states_sha256": digests["init"],
                "base_bddl_file": str(paths["base_bddl"]), "base_bddl_sha256": digests["base_bddl"],
                "init_state_index": s["init_state_index"]}

    def freeze_shared(self) -> dict[str, Any]:
        files = {str(self.source_file): sha_file(self.source_file),
                 str(self.panel.panel_path): self.panel.panel_sha256}
        loop = {}
        for relative in PINNED_LOOP_SHA256[self.benchmark]:
            path = self.openwam_root / relative
            files[str(path)] = loop[relative] = self.digest(path)
        for path in (self.server_source, self.deploy_config,
                     *(Path(__file__).parent / f"{name}.py" for name in EXECUTION_MODULES)):
            files[str(path)] = self.digest(path)
        pinned = self._protocol_from_pinned()
        drift = [key for key in PROTOCOL_KEYS if pinned[key] != self.protocol[key]]
        if drift:
            raise ValueError(f"frozen protocol differs from the pinned policy_config.yml: {drift}")
        task = self._task_identity(files)
        for name, expected in self.assets.items():
            path = Path(name).expanduser().resolve()
            if not path.is_file() or self.digest(path) != expected:
                raise ValueError(f"benchmark asset changed: {name}")
            files[str(path)] = expected
        benchmark_git, openwam_git = _git_identity(self.root), _git_identity(self.openwam_root)
        if benchmark_git["head"] != self.benchmark_settings["source_commit"]:
            raise ValueError("benchmark checkout differs from the frozen source_commit")
        if openwam_git["head"] != self.benchmark_settings["openwam_commit"]:
            raise ValueError("OpenWAM checkout differs from the frozen openwam_commit")
        return {"config_sha256": files[str(self.source_file)], "files_sha256": files,
                "official_loop_sha256": loop, "task": task,
                "benchmark_git": benchmark_git, "openwam_git": openwam_git}

    def freeze_condition(self, condition: ConditionSpec) -> dict[str, Any]:
        files = {}
        for path in condition.identity_files:
            files[str(path)] = self.digest(path)
        directory = condition.policy.checkpoint_dir
        if directory is None:
            raise ValueError("LIBERO conditions need policy.checkpoint_dir")
        for name in ("config.yaml", "normalization_stats.npy"):
            files[str(directory / name)] = self.digest(directory / name)
        weights = sorted(directory.glob("*.safetensors"))
        if directory / condition.policy.checkpoint_name not in weights:
            raise ValueError("checkpoint_name must name a safetensors file in checkpoint_dir")
        for path in weights:
            files[str(path)] = self.digest(path)
        weight_set = hashlib.sha256("".join(files[str(p)] for p in weights).encode()).hexdigest()
        if condition.model.get("checkpoint_sha256") != weight_set:
            raise ValueError("checkpoint weight identity differs from frozen condition")
        if condition.model.get("normalization_sha256") != files[str(directory / "normalization_stats.npy")]:
            raise ValueError("normalizer identity differs from frozen condition")
        if condition.policy.kind == "oeh":
            policy_config = _absolute(condition.configuration.get("policy_config"), "configuration.policy_config")
            files[str(policy_config)] = self.digest(policy_config)
        return {"files_sha256": files, "checkpoint_weight_set_sha256": weight_set,
                "compute": condition.compute}

    def scenario(self, seed: int, condition_id: str) -> ScenarioSpec:
        condition = self.conditions[condition_id]
        s, p = self.benchmark_settings, self.protocol
        reset = {"official_loop": f"OpenWAM benchmarks/{self.folder}/single_eval.py",
                 "suite": s["suite"], "task_id": s["task_id"], "task_name": s["task_name"],
                 "init_state_index": s["init_state_index"], "trial_start": s["init_state_index"],
                 "num_trials": 1, "seed": seed, "rng_mode": p["rng_mode"], "settle_steps": p["settle_steps"],
                 "settle_action": p["settle_action"], "max_steps": p["max_steps"],
                 "panel_case": self.panel.case_id}
        if self.benchmark == "libero_plus":
            reset.update({key: s[key] for key in ("category", "difficulty_level", "base_task") if key in s})
        if self.benchmark == "libero_pro":
            reset["base_suite"], reset["perturbation"] = pro_suite(s["suite"])
        return ScenarioSpec(
            benchmark=self.benchmark, task=self.task, seed=seed, reset=reset,
            permitted_observations=tuple(condition.inputs.get("permitted_observations", ())),
            action=ActionContract(
                representation="LIBERO native 7-D OSC delta from the official OpenWAM EEF10 conversion",
                fields=("action",), frame="robosuite OSC_POSE delta, robot base frame",
                units="normalized OSC command per dimension (controller scales 0.05 m / 0.5 rad)",
                limits=condition.inputs["action_limits"],
                max_chunk_steps=int(condition.budgets["max_chunk_steps"])),
            budgets=condition.budgets,
            terminal_conditions=("LIBERO native done in single_eval", "official max_steps",
                                 "configured wall-clock limit"),
            assets=self.assets)

    def make_scenario(self) -> "LiberoScenario":
        return LiberoScenario(self)

    def make_judge(self) -> "LiberoJudge":
        return LiberoJudge(self)


def _placeholder(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("FILL_")


class LiberoScenario:
    def __init__(self, config: LiberoConfig):
        self.config = config
        self.runs: dict[str, str] = {}  # attempt id -> native run id of its current execution

    def runtime_key(self, plan: AttemptPlan, run_id: str | None = None) -> str:
        """The OEH runtime's output directory name: the execution's run id (never reused, so a rerun of an
        interrupted attempt cannot collide with its leftovers), unique per campaign output as well."""
        run = run_id or self.runs.get(plan.attempt_id, plan.attempt_id)
        return f"{run}-{hashlib.sha256(str(plan.output.resolve()).encode()).hexdigest()[:12]}"

    def run_leftovers(self, plan: AttemptPlan, run_id: str) -> list[Path]:
        """An OEH runtime directory already named after this execution."""
        if plan.condition.policy.kind != "oeh":
            return []
        try:
            output = self._oeh_config(plan.condition).get("output")
        except (OSError, ValueError):
            return []
        path = Path(output) / self.runtime_key(plan, run_id) if isinstance(output, str) and output else None
        return [path] if path is not None and path.exists() else []

    def _oeh_config(self, condition: ConditionSpec) -> dict[str, Any]:
        path = _absolute(condition.configuration.get("policy_config"), "configuration.policy_config")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("frozen OEH policy config must be a JSON object")
        return data

    def oeh_config_issues(self, condition: ConditionSpec) -> list[str]:
        """The frozen OEH policy config must describe this campaign, value for value."""
        c, policy = self.config, condition.policy
        try:
            cfg = self._oeh_config(condition)
        except (OSError, ValueError) as exc:
            return [f"frozen OEH policy config unavailable: {exc}"]
        issues = []
        if cfg.get("schema") != "oeh.policy.libero.v1" or cfg.get("benchmark") != c.benchmark:
            issues.append(f"OEH policy config is {cfg.get('schema')!r} for {cfg.get('benchmark')!r}, "
                          f"not oeh.policy.libero.v1 for {c.benchmark}")
        if cfg.get("embodiment") != "single_arm_eef":
            issues.append(f"OEH embodiment {cfg.get('embodiment')!r} is not LIBERO's single_arm_eef")
        # Review mode where the registry says the policy runtime implements it (oeh_eval.benchmarks review).
        modes = ("fast", "hybrid", "review") if c.benchmark in reviewable() else ("fast", "hybrid")
        if cfg.get("mode") not in modes:
            issues.append(f"OEH policy config mode {cfg.get('mode')!r}; {c.benchmark} runs {' or '.join(modes)}")
        brain_model = (cfg.get("brain") or {}).get("model") if cfg.get("mode") == "hybrid" else None
        if condition.model.get("gpt_model_id") != brain_model:
            issues.append(f"model.gpt_model_id {condition.model.get('gpt_model_id')!r} must name the frozen "
                          f"slow brain's model {brain_model!r} (and only a hybrid condition has one)")
        if cfg.get("mode") == "hybrid":
            issues.extend(self.hybrid_issues(condition, cfg))
        teacher = ((cfg.get("review") or {}).get("teacher") or {}).get("model") if cfg.get("mode") == "review" else None
        if condition.model.get("teacher_model_id") != teacher:
            issues.append(f"model.teacher_model_id {condition.model.get('teacher_model_id')!r} must name the frozen "
                          f"review teacher's model {teacher!r} (and only a review condition has one)")
        if cfg.get("mode") == "review":
            issues.extend(self.review_issues(condition, cfg))
        frozen = cfg.get("configuration_sha256")
        reference = condition.configuration.get("configuration_ref")
        if not isinstance(frozen, str) or not re.fullmatch(r"[0-9a-f]{64}", frozen):
            issues.append("OEH policy config is not frozen (no configuration_sha256)")
        elif reference is not None and reference != frozen:
            issues.append("configuration_ref differs from the frozen OEH policy config")
        s, p = c.benchmark_settings, c.protocol
        checkpoint = policy.checkpoint_dir / policy.checkpoint_name if policy.checkpoint_dir else None
        expected = {"source_root": str(c.openwam_root), "benchmark_root": str(c.root),
                    "checkpoint_dir": str(policy.checkpoint_dir), "checkpoint_name": policy.checkpoint_name,
                    "official_deploy_config": str(c.deploy_config),
                    "official_server": s["openwam_server"]["flags"],
                    # One native action per official call; a review candidate is the official server's chunk.
                    "max_chunk_steps": s["openwam_server"]["flags"]["inference_horizon"]
                    if cfg.get("mode") == "review" else 1, "native_step_limit": p["max_steps"]}
        actual = {key: cfg.get(key) for key in expected}
        expected["compute.device"] = s["openwam_server"]["device"]
        actual["compute.device"] = (cfg.get("compute") or {}).get("device")
        if checkpoint is not None and checkpoint.is_file():
            expected["checkpoint_sha256"] = c.digest(checkpoint)
            actual["checkpoint_sha256"] = cfg.get("checkpoint_sha256")
        native = cfg.get("native") if isinstance(cfg.get("native"), dict) else {}
        for key in PROTOCOL_KEYS:
            expected[f"native.{key}"], actual[f"native.{key}"] = p[key], native.get(key)
        for key in ("suite", "task_id"):
            expected[f"native.{key}"], actual[f"native.{key}"] = s[key], native.get(key)
        issues.extend(f"OEH policy config {key} is {actual[key]!r}, campaign froze {value!r}"
                      for key, value in expected.items() if actual[key] != value)
        return issues

    def codex_home(self, condition: ConditionSpec, cfg: Mapping[str, Any]) -> tuple[str | None, str | None]:
        """(variable, directory) a hybrid runtime's `codex_exec` provider reads the Codex home from."""
        declaration = (cfg.get("brain") or {}).get("provider_declaration") or {}
        if cfg.get("mode") != "hybrid" or declaration.get("api_mode") != "codex_exec":
            return None, None
        name = declaration.get("env") or "OEH_CODEX_HOME"
        return name, condition.configuration.get("codex_home") or os.environ.get(name)

    def hybrid_issues(self, condition: ConditionSpec, cfg: Mapping[str, Any]) -> list[str]:
        issues = []
        # The server's `check` re-reads the OSC scale through this interpreter: it must be the
        # condition's own simulator env, and the policy process must be able to run it.
        python = (cfg.get("osc_controller") or {}).get("python")
        expected = str(Path(condition.policy.eval_env) / "bin/python")
        if python != expected or not os.access(python, os.X_OK):
            issues.append(f"hybrid osc_controller.python {python!r} must be the executable simulator "
                          f"interpreter {expected!r}")
        name, home = self.codex_home(condition, cfg)
        if name and (not isinstance(home, str) or not Path(home).is_absolute() or not Path(home).is_dir()):
            issues.append(f"hybrid condition needs its Codex home: configuration.codex_home or {name} "
                          "in the campaign environment, naming an existing directory")
        elif name:
            # As RoboTwin: the login the runtime uses is the one the campaign's weekly-quota gate probes.
            if not codex_quota.gated(condition):
                issues.append("a codex_exec hybrid needs model.gpt_provider naming codex, so the campaign's quota "
                              "gate probes its login")
            probed = os.environ.get(codex_quota.CODEX_HOME_ENV, "")
            if probed.strip() and Path(probed).expanduser().resolve() != Path(home).resolve():
                issues.append(f"the hybrid's Codex home {home!r} is not the {codex_quota.CODEX_HOME_ENV} the "
                              f"campaign's quota gate probes ({probed!r})")
        return issues

    def review_issues(self, condition: ConditionSpec, cfg: Mapping[str, Any]) -> list[str]:
        """A review condition's frozen teacher (oeh_policy.libero_review): its rows are computed with the OSC_POSE
        scale the server's check re-reads through the simulator interpreter (as the hybrid's), and its transport
        reads the credential file the config names (a path; never opened here)."""
        issues = []
        python = (cfg.get("osc_controller") or {}).get("python")
        expected = str(Path(condition.policy.eval_env) / "bin/python")
        if python != expected or not os.access(python, os.X_OK):
            issues.append(f"review osc_controller.python {python!r} must be the executable simulator "
                          f"interpreter {expected!r}")
        teacher = (cfg.get("review") or {}).get("teacher") or {}
        files = [teacher[key] for key in TEACHER_CREDENTIAL_FILES if key in teacher]
        if not files:
            issues.append(f"the review teacher names none of {list(TEACHER_CREDENTIAL_FILES)}")
        for path in files:
            if not isinstance(path, str) or not Path(path).is_file():
                issues.append(f"the review teacher's credential file {path!r} does not exist on this host")
        return issues

    def preflight(self, plan: AttemptPlan) -> list[str]:
        c, condition = self.config, plan.condition
        policy, budgets, compute = condition.policy, condition.budgets, condition.compute
        issues = []
        if not c.panel.complete:
            issues.append("task panel is not frozen for every benchmark it covers; no episode may run before it is")
        for relative, expected in PINNED_LOOP_SHA256[c.benchmark].items():
            path = c.openwam_root / relative
            if not path.is_file():
                issues.append(f"missing official loop file: {path}")
            elif c.digest(path) != expected:
                issues.append(f"official loop file differs from XPolicyLab fa431ec: {relative}")
        for path in (c.server_source, c.deploy_config):
            if not path.is_file():
                issues.append(f"missing: {path}")
        if policy.kind not in POLICY_KINDS:
            issues.append(f"LIBERO policy.kind must be one of {POLICY_KINDS}")
        if policy.policy_dir != c.openwam_root:
            issues.append("policy.dir must be the campaign's openwam_root")
        for label, prefix in (("policy.env", policy.policy_env), ("policy.eval_env", policy.eval_env)):
            if not Path(prefix).is_absolute() or not (Path(prefix) / "bin/python").is_file():
                issues.append(f"{label} must be an environment prefix with bin/python: {prefix}")
        if policy.checkpoint_dir is None or not (policy.checkpoint_dir / policy.checkpoint_name).is_file():
            issues.append("policy.checkpoint_dir/checkpoint_name must name the served checkpoint file")
        permitted = condition.inputs.get("permitted_observations")
        if not isinstance(permitted, list) or sorted(permitted) != sorted(PERMITTED):
            issues.append(f"permitted observations must be exactly the official wire fields {list(PERMITTED)}")
        limits = condition.inputs.get("action_limits")
        if not isinstance(limits, dict) or any(limits.get(k) != v for k, v in ACTION_LIMITS.items()):
            issues.append(f"action_limits must carry the native OSC7 contract {ACTION_LIMITS}")
        required = OEH_EVIDENCE if policy.kind == "oeh" else DIRECT_EVIDENCE
        if required - set(condition.evidence_requirements):
            issues.append(f"LIBERO evidence requirements missing: "
                          f"{sorted(required - set(condition.evidence_requirements))}")
        if budgets.get("max_chunk_steps") != 1 or budgets.get("native_step_limit") != c.protocol["max_steps"]:
            issues.append("budgets need max_chunk_steps 1 and native_step_limit equal to the official max_steps")
        for key in ("wall_seconds", "server_ready_seconds"):
            if type(budgets.get(key)) is not int or budgets[key] < 1:
                issues.append(f"{key} must be a positive integer")
        if any(not compute.get(key) or _placeholder(compute.get(key)) for key in COMPUTE_FIELDS) or \
                any(type(compute.get(key)) is not int or compute[key] < 0 for key in ("policy_gpu", "env_gpu")):
            issues.append("compute devices, driver, simulator and environments must be frozen")
        serving_issues = serving.static_issues(compute, "official")
        issues.extend(serving_issues)
        if serving.is_shared(compute) and not serving_issues:
            issues.extend(serving.live_issues(compute, self.expected_policy_runtime(plan), "official",
                                              server_sha256=c.digest(c.server_source)))
        if any(_placeholder(value) for value in condition.model.values()) or \
                any(_placeholder(value) for value in condition.configuration.values()):
            issues.append("model identity or configuration has an unresolved placeholder")
        if condition.model.get("gpt_model_id"):
            for name in ("gpt_model_id", "gpt_provider", "gpt_inputs", "usage_source"):
                if not condition.model.get(name):
                    issues.append(f"model identity missing {name}")
        if condition.model.get("teacher_model_id"):
            for name in ("teacher_model_id", "teacher_provider", "teacher_inputs", "usage_source"):
                if not condition.model.get(name):
                    issues.append(f"model identity missing {name}")
        if policy.kind == "oeh":
            issues.extend(self.oeh_config_issues(condition))
        return issues

    def expected_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """The merged single_eval config every condition must run with (transport keys excluded)."""
        c, s = self.config, self.config.benchmark_settings
        expected = {key: c.protocol[key] for key in PROTOCOL_KEYS if key != "max_steps"}
        start = s["init_state_index"]
        expected.update({"suite": s["suite"], "task_id": s["task_id"], "trial_start": start,
                         "seed": plan.scenario.seed, "policy_config_sha256": c.digest(c.client_config),
                         "resolved": {"trial_start": start, "trial_stop": start + 1,
                                      "max_steps": c.protocol["max_steps"]}})
        return expected

    def expected_policy_runtime(self, plan: AttemptPlan) -> dict[str, Any]:
        """What the official OpenWAM server must be built from, in every condition."""
        c, policy = self.config, plan.condition.policy
        server = c.benchmark_settings["openwam_server"]
        return {"ckpt_dir": str(policy.checkpoint_dir), "ckpt_name": policy.checkpoint_name,
                "device": server["device"], "deploy_config": str(c.deploy_config),
                "deploy_config_sha256": c.digest(c.deploy_config),
                "server_args": {**server["flags"], "overrides": []}}

    def shared_service(self, condition: ConditionSpec) -> dict[str, Any]:
        """The shared OpenWAM service for this benchmark's GPU: the direct condition's official server arguments, so
        the engine is built exactly as an exclusive attempt's would be (`{port}` is its control port)."""
        c, policy, s = self.config, condition.policy, self.config.benchmark_settings
        official = server_argv(deploy_config=str(c.deploy_config), ckpt_dir=str(policy.checkpoint_dir),
                               ckpt_name=policy.checkpoint_name, device=s["openwam_server"]["device"],
                               flags=s["openwam_server"]["flags"], host=HOST, port="{port}")
        return {"python": str(Path(policy.policy_env) / "bin/python"), "openwam_root": str(c.openwam_root),
                "server_sha256": c.digest(c.server_source), "official": official, "cwd": str(c.openwam_root),
                "env": {"PYTHONPATH": os.pathsep.join([str(c.openwam_root), str(c.openwam_root / "third_party")]),
                        "PYTHONUNBUFFERED": "1"}}

    def launch(self, plan: AttemptPlan, run_id: str, sidecar: Path) -> LaunchSpec:
        c, condition = self.config, plan.condition
        policy, compute, s = condition.policy, condition.compute, c.benchmark_settings
        policy_python = str(Path(policy.policy_env) / "bin/python")
        sim_python = str(Path(policy.eval_env) / "bin/python")
        official = ["--config", str(c.client_config), "--suite", s["suite"], "--task-id", str(s["task_id"]),
                    "--trial-start", str(s["init_state_index"]), "--num-trials", "1",
                    "--seed", str(plan.scenario.seed), "--host", HOST, "--port", "{port}",
                    "--result-dir", str(plan.output / "native-results")]
        server_env = {"PYTHONPATH": os.pathsep.join([str(c.openwam_root), str(c.openwam_root / "third_party")]),
                      "CUDA_VISIBLE_DEVICES": str(compute["policy_gpu"]), "PYTHONUNBUFFERED": "1"}
        self.runs[plan.attempt_id] = run_id
        shared = serving.is_shared(compute)
        if policy.kind == "oeh":
            config = condition.configuration["policy_config"]
            server = [policy_python, "-m", "oeh_policy.libero_server", "--config", config, "--host", HOST,
                      "--port", "{port}", "--attempt-id", self.runtime_key(plan, run_id)]
            if shared:  # the launcher's leased session; this process loads no weights and sees no GPU
                server += ["--openwam-address", "ws://{openwam_host}:{openwam_port}"]
                server_env["CUDA_VISIBLE_DEVICES"] = ""
            client = [sim_python, "-m", "oeh_policy.libero_eval", "--oeh-config", config, "--", *official]
            grace = 30  # the OEH server seals its runtime and exits after the episode connection closes
            name, home = self.codex_home(condition, self._oeh_config(condition))
            if name:
                server_env[name] = home  # a directory path, never a credential's content
        else:
            server = [policy_python, "-m", "oeh_eval.libero_openwam", "--openwam-root", str(c.openwam_root),
                      "--server-sha256", c.digest(c.server_source), "--",
                      *server_argv(deploy_config=str(c.deploy_config), ckpt_dir=str(policy.checkpoint_dir),
                                   ckpt_name=policy.checkpoint_name, device=s["openwam_server"]["device"],
                                   flags=s["openwam_server"]["flags"], host=HOST, port="{port}")]
            client = [sim_python, "-m", "oeh_eval.libero_direct", "--openwam-root", str(c.openwam_root),
                      "--benchmark", c.benchmark, "--", *official]
            grace = 0
        prefix = "LIBERO" if c.folder == "libero" else "LIBERO_PLUS"  # what the folder's single_eval reads
        config_root = str(plan.output / "libero-config")
        # Process environments of the official managed launcher (scheduler._start_servers / _client_env).
        launch_plan = {
            "schema": LAUNCH_SCHEMA, "host": HOST, "ready_seconds": int(condition.budgets["server_ready_seconds"]),
            "server": None if shared and policy.kind != "oeh" else
            {"argv": server, "cwd": str(c.openwam_root), "grace_seconds": grace, "env": server_env},
            "client": {"argv": client, "cwd": str(c.openwam_root),
                       "env": {"PYTHONPATH": os.pathsep.join([str(c.root), str(c.openwam_root / "benchmarks" / c.folder),
                                                              str(c.openwam_root)]),
                               f"{prefix}_PATH": str(c.root), f"{prefix}_CONFIG_ROOT": config_root,
                               "LIBERO_CONFIG_PATH": config_root, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                               "CUDA_VISIBLE_DEVICES": str(compute["env_gpu"]),
                               "MUJOCO_EGL_DEVICE_ID": str(compute["env_gpu"]), "PYTHONUNBUFFERED": "1",
                               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                               "NUMEXPR_NUM_THREADS": "1"}}}
        if shared:  # this GPU's shared OpenWAM service, leased for the attempt (oeh_eval.serving)
            launch_plan["serving"] = {"manifest": str(serving.manifest_path(serving.block(compute),
                                                                            compute["policy_gpu"])),
                                      "attempt": run_id}  # unique per execution: two cases may share task, seed, arm
        environment = {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": condition.id,
                       "OEH_EVAL_ENDPOINT": policy.endpoint or "",
                       "OEH_EVAL_PERMITTED_OBSERVATIONS": ",".join(plan.scenario.permitted_observations),
                       "OEH_EVAL_INTERNAL_CONFIG": json.dumps(condition.configuration, sort_keys=True),
                       EXPECTED_ENV: json.dumps(self.expected_runtime(plan), sort_keys=True),
                       EXPECTED_POLICY_ENV: json.dumps(self.expected_policy_runtime(plan), sort_keys=True)}
        return LaunchSpec((sys.executable, "-m", "oeh_eval.libero_launch", json.dumps(launch_plan, sort_keys=True)),
                          c.openwam_root, environment, int(condition.budgets["wall_seconds"]))

    def result_path(self, plan: AttemptPlan, run_id: str) -> Path | None:
        path = plan.output / "native-results" / "results.json"
        return path if path.is_file() else None

    def additional_evidence(self, plan: AttemptPlan) -> dict[str, Path]:
        items = {"native_submissions": plan.output / "native-submissions.json"}
        if plan.condition.policy.kind == "oeh":
            try:
                cfg = self._oeh_config(plan.condition)
                runtime = Path(cfg["output"]) / self.runtime_key(plan) / str(cfg["mode"])
            except (OSError, ValueError, KeyError, TypeError):
                return items
            items.update(oeh_runtime_seal=runtime / "seal.json", oeh_runtime_events=runtime / "events.jsonl")
        return items


class LiberoJudge:
    """The official single_eval results.json for exactly the frozen trial; nothing else."""

    def __init__(self, config: LiberoConfig):
        self.config = config

    def read_native(self, plan: AttemptPlan, result_path: Path | None) -> NativeOutcome:
        if result_path is None:
            return NativeOutcome(False, False, None, None, None, None,
                                 "official single_eval native-results/results.json missing")
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
            s, p = self.config.benchmark_settings, self.config.protocol
            start = s["init_state_index"]
            expected = {"action_mode": "eef", "suite": s["suite"], "task_id": s["task_id"], "task": s["task_name"],
                        "trial_start": start, "trial_stop": start + 1, "seed": plan.scenario.seed,
                        "settle_steps": p["settle_steps"], "max_steps": p["max_steps"]}
            for key, value in expected.items():
                if data.get(key) != value or type(data.get(key)) is not type(value):
                    raise ValueError(f"{key} is {data.get(key)!r}, frozen {value!r}")
            trials = data.get("trials")
            if not isinstance(trials, list) or len(trials) != 1 or not isinstance(trials[0], dict):
                raise ValueError("exactly one trial record required")
            trial = trials[0]
            success, steps = trial.get("success"), trial.get("policy_steps")
            if type(trial.get("trial")) is not int or trial["trial"] != start:
                raise ValueError(f"trial {trial.get('trial')!r} is not the frozen init state {start}")
            if type(success) is not bool:
                raise ValueError("native trial success must be a boolean")
            if type(steps) is not int or not (1 if success else 0) <= steps <= p["max_steps"]:
                raise ValueError("native policy_steps outside the official budget")
            if data.get("successes") != int(success):
                raise ValueError("native successes disagree with the trial")
            rate = data.get("success_rate")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or \
                    rate != float(success):
                raise ValueError("native success_rate disagrees with the trial")
            return NativeOutcome(True, True, success, float(success),
                                 f"{s['suite']}/{s['task_id']}/init{start}", result_path)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return NativeOutcome(False, False, None, None, None, result_path,
                                 f"official LIBERO results.json invalid: {exc}")
