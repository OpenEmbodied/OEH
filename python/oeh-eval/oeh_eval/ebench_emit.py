"""EBench's matrix emitter: one frozen panel case -> the campaign.v3 config ``oeh_eval.ebench`` loads, and the frozen
review config its oeh_review condition names.

The compile part of EBench's ``bench.adapter`` Provider (``oeh_eval.ebench_provider``, the row ``bench.ebench``): the
compiler reaches it through that row (``matrix_emit.emitter_for`` / ``freezer_for``), never by importing it, and it
imports from ``oeh_eval.matrix_emit`` only names of ``EMIT_KIT``. Moved unchanged out of the compiler (B7), where it was
the "EBench (oeh_eval.ebench)" section with four table entries: ``emit_ebench``, its spec check
(``ebench_spec_check``), its readers (``_ebench_task``, ``_ebench_assets``, ``_ebench_checkpoint``, ``_ebench_policy``,
``_ebench_review_model``), the policy freezer (``freeze_ebench``, formerly ``_freeze_ebench``) and four constants
(``ROLES``, ``PINS``, ``TEACHER_INPUTS``, ``CASE_KEYS``, formerly ``EBENCH_ROLES``, ``EBENCH_PINS``,
``EBENCH_TEACHER_INPUTS``, ``EBENCH_CASE_KEYS``); the block's required and optional keys are the row module's
``REQUIRED`` and ``block_keys``. The section used one private helper of the compiler, ``_existing``; this module has
its own copy (``_existing`` below: the same refusal text, the same check), as RoboCasa GR1's compile part took the half
of ``_official_sources`` it used (B5).

As every emitter, it types nothing by hand: the case's task file, step limit, physics step and recorded layout come from
the pinned GenManip checkout, the client's request bound from the pinned bridge's ``policy_config.yml``, OpenWAM's chunk
length from its deploy config and the checkpoint's own ``config.yaml``, the weights file from the download the pod
observed, every other identity from the pod state; every file read is hashed into the lock.

EBench runs two conditions: OpenWAM's released bridge loop (``direct``) and the same loop reviewed through OEH
(``oeh_review``, ``oeh_policy.ebench_review``). A spec declaring another role, an oeh_review condition without its
review template, and the review settings only RoboDojo implements are refused by ``ebench_spec_check``, which runs per
case at the top of ``emit_ebench``, as it did in the compiler.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from .matrix_emit import (HEX40, CompileError, EmitContext, Emitted, campaign_launch_environment, case_settings,
                          checked_pins, compute_identity, condition_comparisons, declared_roles, freeze_policy,
                          freeze_subprocess, openwam_chunk_rows, pinned_yaml, review_model_entry,
                          spec_decision_seconds)


def _existing(path: Path | str, what: str) -> Path:
    """matrix_emit's private helper of the same name, which the section used for the official EBench sources (B7):
    the same refusal text."""
    path = Path(path)
    if not path.exists():
        raise CompileError(f"{what} not found: {path}")
    return path


def freeze_ebench(template: Path, output: Path, python: Path) -> dict[str, Any]:
    try:
        from oeh_policy.ebench_freeze import freeze
    except ImportError:
        freeze_subprocess([str(python), "-m", "oeh_policy.ebench_freeze", str(template), str(output)])
        return {}
    freeze(template, output)
    return {}


# EBench runs OpenWAM's released bridge loop directly and OEH's review condition (oeh_policy.ebench_review) only.
ROLES = ("direct", "oeh_review")
PINS = frozenset({"genmanip", "ebench", "genmanip_client", "xpolicylab"})
# What EBench's review teacher reads (oeh_policy.ebench_review packet, prompt set teacher/ebench/): the released bridge's
# three views (overlook and both wrists, not RoboDojo's head camera), the measured finger opening and the mobile base.
TEACHER_INPUTS = ["cam_overlook", "cam_left_wrist", "cam_right_wrist", "ee_state", "gripper_command_ledger",
                         "gripper_measured_opening", "base_pose", "episode_start_ee_state", "task_instruction",
                         "task_context", "native_step", "openwam_candidate", "previous_decision_record"]
CASE_KEYS = ("config_path", "task_name", "genmanip_seed", "seed", "native_step_limit", "family")


def _ebench_review_model(ctx: EmitContext, model: Mapping[str, Any]) -> dict[str, Any]:
    return {**review_model_entry(ctx, model), "teacher_inputs": list(TEACHER_INPUTS)}


def ebench_spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """An EBench block's conditions: direct and oeh_review only, the review one from its template, and none of the
    review settings only RoboDojo implements (oeh_policy.contracts.check_review_benchmark, when importable)."""
    if set(declared) - set(ROLES):
        raise CompileError(f"benchmarks.{name}: EBench runs {list(ROLES)} only (OEH review mode), not "
                           f"{sorted(set(declared) - set(ROLES))}")
    if "oeh_review" in declared and "review" not in (block.get("templates") or {}):
        raise CompileError(f"benchmarks.{name}.templates names no review template for the oeh_review condition")
    if "oeh_review" in declared:
        try:
            from oeh_policy.contracts import check_review_benchmark
        except ImportError:
            return
        try:
            check_review_benchmark("ebench", spec["review"])
        except ValueError as exc:
            raise CompileError(f"benchmarks.{name}: {exc}") from None


def _ebench_task(ctx: EmitContext, root: Path, case: Mapping[str, Any], knobs: Mapping[str, Any]) -> dict[str, Any]:
    """The case's task file as the pinned GenManip reads it (hashed into the lock) and its seed's recorded layout."""
    from .ebench import CONFIG_PATH, SEED, TASK_NAME, task_file_settings
    missing = [key for key in CASE_KEYS if key not in case]
    if missing:
        raise CompileError(f"EBench panel case {case.get('case_id')} lacks {missing}")
    config_path, task_name, seed = case["config_path"], case["task_name"], case["genmanip_seed"]
    if not CONFIG_PATH.fullmatch(str(config_path)) or not TASK_NAME.fullmatch(str(task_name)) or \
            not SEED.fullmatch(str(seed)) or case["seed"] != int(seed) or case["family"] != config_path.split("/")[-1]:
        raise CompileError(f"EBench panel case {case['case_id']}: config_path, task_name, genmanip_seed, seed and "
                           "family must name one GenManip instance (seed = int(genmanip_seed), family = the file name)")
    path = root / "configs/tasks" / f"{config_path}.yml"
    ctx.state.read(path)  # hashed into the lock's sources
    try:
        settings = task_file_settings(root, config_path)
    except (OSError, ValueError) as exc:
        raise CompileError(f"{path}: {exc}") from None
    if settings["task_name"] != task_name:
        raise CompileError(f"{path} evaluates {settings['task_name']!r}, not the panel's {task_name!r}")
    if int(seed) >= settings["num_test"]:
        raise CompileError(f"{case['case_id']}: seed {seed} is not one of {task_name}'s {settings['num_test']} seeds")
    source = f"GenManip {ctx.state.head('genmanip')[:7]} configs/tasks/{config_path}.yml num_steps: " \
             f"{settings['num_steps']}"
    for label, value in (("the panel's native_step_limit", case["native_step_limit"]),
                         ("the spec's native_step_limit", knobs.get("native_step_limit", settings["num_steps"]))):
        if value != settings["num_steps"]:
            raise CompileError(f"{label} {value} differs from the pinned step limit: {source}")
    # GenManip resets the seed's scene from this file (TASKS_DIR/<task>/<seed>/meta_info.pkl); the lock pins it.
    layout = root / "saved/tasks" / task_name / seed / "meta_info.pkl"
    try:
        settings["meta_info_sha256"] = ctx.state.file_sha(layout)
    except CompileError:
        raise CompileError(f"{layout} missing: the EBench assets (saved/tasks) hold no layout for this case; run "
                           "ops/pod/45_ebench.sh") from None
    settings["step_limit_source"] = source
    return settings


def _ebench_assets(ctx: EmitContext, root: Path) -> dict[str, str]:
    """The EBench-Assets fingerprint (ops/fingerprint_assets.py) of this checkout's saved/assets and saved/tasks."""
    path = Path(ctx.block["asset_fingerprint"]).expanduser().resolve()
    rows = ctx.state.json(path)
    for tree in ("saved/assets", "saved/tasks"):
        expected = str((root / tree).resolve())
        if not isinstance(rows, list) or not any(isinstance(row, Mapping) and row.get("root") == expected and
                                                 row.get("tree_sha256") and row.get("files") for row in rows):
            raise CompileError(f"{path} fingerprints no {expected}; run ops/fingerprint_assets.py {path} "
                               f"{root / 'saved/assets'} {root / 'saved/tasks'}")
    return {str(path): ctx.state.sources[str(path)]}


def _ebench_checkpoint(ctx: EmitContext) -> tuple[dict[str, Any], Path, str, str]:
    """The observed download (oeh-identity.json, 45_ebench.sh), its one weight file and its campaign label.

    The spec pins `revision`, `file` and `label` once the pod has downloaded the checkpoint (HF was not readable when
    the spec was written); until then they are the observed manifest's, and the lock records them either way."""
    spec = ctx.block["checkpoint"]
    observed = ctx.state.checkpoint(spec)
    checkpoint = Path(spec["dir"]).expanduser().resolve()
    # OpenWAM's server loads the latest checkpoint_step_*.safetensors of the directory (openwam/deploy/server.py).
    listed = sorted(name for name in (observed.get("files_sha256") or {})
                    if re.fullmatch(r"checkpoint_step_\d+\.safetensors", name))
    weights = spec.get("file") or (listed[0] if len(listed) == 1 else None)
    if weights not in listed or sorted(item.name for item in checkpoint.glob("checkpoint_step_*.safetensors")) != \
            [weights]:
        raise CompileError(f"{checkpoint} must hold exactly one checkpoint_step_*.safetensors"
                           f"{f', {weights},' if weights else ''} listed in {spec['name']}.observed.json")
    revision = observed.get("revision")
    if not isinstance(revision, str) or not HEX40.fullmatch(revision):
        raise CompileError(f"{spec['name']}.observed.json records no HF revision")
    return observed, checkpoint, weights, spec.get("label") or f"{spec['name']}-{revision[:7]}"


def _ebench_policy(ctx: EmitContext, case: Mapping[str, Any], root: Path, openwam: Path, observed: Mapping[str, Any],
                   task: Mapping[str, Any], request_timeout: float, model_id: str, weights: str) -> dict[str, Any]:
    """The review template filled with the case, the pod identities and the spec (as RoboTwin's review condition)."""
    block, spec = ctx.block, ctx.spec
    checkpoint = Path(block["checkpoint"]["dir"]).expanduser().resolve()
    cfg = dict(ctx.state.json(block["templates"]["review"]))
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]), model_id=model_id,
               embodiment=block["embodiment"], native_step_limit=task["num_steps"],
               native_step_limit_source=task["step_limit_source"], wall_seconds=spec["defaults"]["wall_seconds"],
               decision_seconds=spec_decision_seconds(ctx))
    cfg.pop("first_decision_seconds", None)
    cfg.pop("first_decision_seconds_source", None)
    cfg["ebench"] = {**cfg["ebench"], "root": str(root), "openwam_root": str(openwam),
                     "official_bridge_path": str(openwam / "benchmarks/ebench/openwam2ebench_interface.py"),
                     "checkpoint_file": str(checkpoint / weights),
                     "normalization_file": str(checkpoint / "normalization_stats.npy"),
                     "checkpoint_config": str(checkpoint / "config.yaml"),
                     "expected_checkpoint_sha256": observed["files_sha256"][weights],
                     "expected_normalization_sha256": observed["normalization_sha256"],
                     "config_path": case["config_path"], "task_name": case["task_name"],
                     "seed": case["genmanip_seed"], "physics_dt": task["physics_dt"], "send_state": True}
    # One native step is one GenManip physics step; the contract requires review.control_hz = 1 / physics_dt.
    control_hz = 1.0 / task["physics_dt"]
    cfg["review"] = {**json.loads(json.dumps(spec["review"])), "task": case["family"], "control_hz": control_hz,
                     "task_source": f"task panel case {case['case_id']} (its task family, the prompt set's key)"}
    cfg["review_control_hz_source"] = (f"1 / physics_dt = 1 / {task['physics_dt']!r} s: "
                                       f"configs/tasks/{case['config_path']}.yml (GenManip's default 1/30 s when the "
                                       "file sets none); one native EBench step is one physics step")
    rows, rows_source = openwam_chunk_rows(ctx, openwam, observed)
    if cfg["max_chunk_steps"] != rows:
        raise CompileError(f"review: the template's max_chunk_steps {cfg['max_chunk_steps']} is not the {rows} rows "
                           f"one OpenWAM generation gives the released bridge ({rows_source})")
    cfg["max_chunk_steps_source"] = rows_source
    review = cfg["review"]
    first = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0)
    if first > request_timeout:
        raise CompileError(f"review: call_seconds + first_call_extra_seconds = {first:g} s exceeds the released EBench "
                           f"bridge's request_timeout {request_timeout:g} (benchmarks/ebench/policy_config.yml), which "
                           "bounds each OpenWAM request")
    if cfg["decision_seconds"] > request_timeout:
        raise CompileError(f"review: decision_seconds {cfg['decision_seconds']:g} exceeds the bridge's request_timeout "
                           f"{request_timeout:g}")
    return cfg


def emit_ebench(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """EBench through OpenWAM's released bridge loop on GenManip's local server (the schema oeh_eval.ebench loads)."""
    block, spec = ctx.block, ctx.spec
    ebench_spec_check(spec, block, declared_roles(spec), ctx.benchmark)
    pins = checked_pins(ctx)
    if set(pins) != PINS:
        raise CompileError(f"ebench pins must name {sorted(PINS)}")
    root, openwam = Path(block["root"]).expanduser().resolve(), Path(block["openwam_root"]).expanduser().resolve()
    client = Path(block["client_root"]).expanduser().resolve()
    for key, path in (("genmanip", root), ("genmanip_client", client)):
        if Path(pins[key]["root"]).expanduser().resolve() != path:
            raise CompileError(f"benchmarks.{ctx.benchmark}: {path} is not the {key} checkout oeh-identity.json "
                               f"records ({pins[key]['root']})")
    live = subprocess.run(["git", "-C", str(openwam), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    knobs = case_settings(ctx, case)
    task = _ebench_task(ctx, root, case, knobs)
    for path in (root / "ray_eval_server.py", openwam / "benchmarks/ebench/openwam2ebench_interface.py",
                 client / "src/genmanip_client/eval_client.py", client / "src/genmanip_client/submit.py"):
        ctx.state.read(_existing(path, "official EBench source"))
    assets = _ebench_assets(ctx, root)
    request_timeout = float(pinned_yaml(ctx, openwam / "benchmarks/ebench/policy_config.yml")
                            .get("request_timeout", 300))
    observed, checkpoint, weights, label = _ebench_checkpoint(ctx)
    # The released revision is the one the pod downloaded (oeh-identity.json); the spec pins it once known.
    model_id = f"OpenWAM/{block['checkpoint']['name']}@{observed['revision']}"
    model = {"model_id": model_id, "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    launch_environment = campaign_launch_environment(ctx)  # requires the recorded codex_home, the gate's OEH_CODEX_HOME
    budgets = {"max_chunk_steps": 1, "wall_seconds": spec["defaults"]["wall_seconds"],
               "server_ready_seconds": block["server_ready_seconds"]}
    compute = {**compute_identity(ctx), "bridge_env_identity": ctx.state.env_identity(block["bridge_freeze"])}
    settings = {"config_path": case["config_path"], "task_name": case["task_name"],
                "genmanip_seed": case["genmanip_seed"], "source_commit": pins["genmanip"]["head"],
                "client_root": str(client), "sim_env": block["sim_env"], "native_step_limit": task["num_steps"],
                "physics_dt": task["physics_dt"], "request_timeout": request_timeout,
                "sim_ready_seconds": block["sim_ready_seconds"],
                "genmanip_environment": dict(block.get("genmanip_environment") or {}),
                "meta_info_sha256": task["meta_info_sha256"]}
    from .ebench import campaign_task
    # The campaign's task id (attempt ids, record paths): GenManip's task name without `ebench/`, `.` for `/`.
    emitted = Emitted({}, campaign_task(case["task_name"]), [case["seed"]], {}, pins=pins)
    conditions = {}
    for role in declared_roles(spec):
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(openwam / "benchmarks/ebench"),
                  "env": block["policy_env"], "checkpoint_name": label,
                  "checkpoint_dir": str(checkpoint), "eval_env": block["bridge_env"]}
        if oeh:
            policy["endpoint"] = block["endpoint"]
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": _ebench_review_model(ctx, model) if oeh else dict(model),
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            frozen = freeze_policy(ctx, case["case_id"], "review", "ebench",
                                   _ebench_policy(ctx, case, root, openwam, observed, task, request_timeout,
                                                  model_id, weights))
            emitted.policy_configs[role] = frozen
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": "ebench", "split": spec["defaults"]["split"],
                      "benchmark_root": str(root), "openwam_root": str(openwam), "seeds": [case["seed"]],
                      "benchmark_settings": settings, "assets": assets,
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": launch_environment}
    return emitted
