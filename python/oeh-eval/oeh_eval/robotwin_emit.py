"""RoboTwin's matrix emitter: one frozen panel case -> the campaign.v3 config ``oeh_eval.robotwin`` loads, and the frozen
OEH policy configs its fast, hybrid and review conditions name.

The compile half of the ``bench.robotwin`` Provider (``oeh_eval.robotwin_provider``, row ``bench.robotwin`` of service
``bench.adapter``). The matrix compiler reaches it through that row (``oeh_eval.matrix_emit.emitter_for``,
``block_keys``, ``spec_check_for``, ``freezer_for``), never by importing it: the row's module imports this one only
when a RoboTwin case is compiled, so loading a campaign never imports the compiler. Moved unchanged from
``oeh_eval.matrix_emit`` (plugin protocol R1.2, R2.1); it uses the emit vocabulary every emitter shares
(``EmitContext``, ``Emitted``, ``freeze_policy`` ...) from there, as ``oeh_eval.robocasa365_emit`` does.

As every emitter, it types nothing by hand: the step limit comes from the pinned ``_eval_step_limit.yml`` and OpenWAM's
``step_limits.yml``, the camera from the task config, the client's request bound from the pinned ``policy_config.yml``,
OpenWAM's chunk length from its deploy config and the checkpoint's own ``config.yaml``, the kept seed from the
pre-pass's record, every other identity from the pod state; every file read is hashed into the lock.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from .matrix_emit import (ESCALATION_FIELDS, FROZEN_NAMES, MODES, TEACHER_ROLES, CompileError, EmitContext, Emitted,
                          campaign_launch_environment, case_settings, check_first_decision, checked_pins,
                          compute_identity, condition_comparisons, declared_roles, freeze_policy, freeze_subprocess,
                          hybrid_model_entry, knob_source, openwam_chunk_rows, pinned_yaml, review_model_entry,
                          spec_decision_seconds)
from .robotwin import flat_int_yaml


def _robotwin_step_limit(ctx: EmitContext, root: Path, openwam: Path, case: Mapping[str, Any],
                         knobs: Mapping[str, Any]) -> tuple[int, str]:
    """`_eval_step_limit.yml` (1000 when absent) unless OpenWAM's `step_limits.yml` overrides it, as
    RoboTwinConfig.effective_step_limit reads them; the panel case and a case knob must agree."""
    task = case["task_name"]
    paths = (root / "task_config/_eval_step_limit.yml", openwam / "benchmarks/robotwin/step_limits.yml")
    for path in paths:
        ctx.state.read(path)  # hashed into the lock's sources
    try:
        official, overrides = flat_int_yaml(paths[0]), flat_int_yaml(paths[1])
    except ValueError as exc:
        raise CompileError(str(exc)) from None
    limit = overrides.get(task, official.get(task, 1000))
    source = (f"OpenWAM {ctx.state.head('xpolicylab')[:7]} benchmarks/robotwin/step_limits.yml {task}: {limit}"
              if task in overrides else
              f"RoboTwin {ctx.state.head('robotwin')[:7]} task_config/_eval_step_limit.yml {task}: "
              f"{official.get(task, '1000 (absent)')} (OpenWAM step_limits.yml overrides none)")
    for label, value in (("the panel's native_step_limit", case["native_step_limit"]),
                         ("case_overrides native_step_limit", knobs.get("native_step_limit", limit))):
        if value != limit:
            raise CompileError(f"{label} {value} differs from the pinned step limit: {source}")
    return limit, source


def _robotwin_camera(ctx: EmitContext, root: Path, task_config: str) -> dict[str, Any]:
    """The camera the pinned loop builds: the task config's `camera` block and `_camera_config.yml`'s sizes."""
    camera = pinned_yaml(ctx, root / f"task_config/{task_config}.yml").get("camera") or {}
    sizes = pinned_yaml(ctx, root / "task_config/_camera_config.yml")
    keys = ("head_camera_type", "wrist_camera_type", "collect_head_camera", "collect_wrist_camera")
    if any(key not in camera for key in keys):
        raise CompileError(f"task_config/{task_config}.yml camera lacks {[key for key in keys if key not in camera]}")
    result = {key: camera[key] for key in keys}
    for slot, key in (("head", "head_camera_type"), ("wrist", "wrist_camera_type")):
        if not isinstance(sizes.get(camera[key]), dict):
            raise CompileError(f"task_config/_camera_config.yml defines no camera {camera[key]!r}")
        result[slot] = dict(sizes[camera[key]])
    return result


def _robotwin_assets(ctx: EmitContext, root: Path) -> dict[str, str]:
    """The asset-tree fingerprint (ops/fingerprint_assets.py) of this checkout's assets/, by its sha256."""
    path = Path(ctx.block["asset_fingerprint"]).expanduser().resolve()
    rows = ctx.state.json(path)
    expected = str((root / "assets").resolve())
    if not isinstance(rows, list) or not any(isinstance(row, Mapping) and row.get("root") == expected and
                                             row.get("tree_sha256") and row.get("files") for row in rows):
        raise CompileError(f"{path} fingerprints no {expected}; run ops/fingerprint_assets.py {path} {expected}")
    return {str(path): ctx.state.sources[str(path)]}


def _robotwin_policy(ctx: EmitContext, case: Mapping[str, Any], mode: str, root: Path, openwam: Path,
                     observed: Mapping[str, Any], step_limit: int, step_source: str,
                     knobs: Mapping[str, Any], request_timeout: float) -> dict[str, Any]:
    """The repository template for this mode, filled with the case, the pod identities and the spec."""
    block, spec = ctx.block, ctx.spec
    checkpoint, weights = Path(block["checkpoint"]["dir"]).expanduser().resolve(), block["checkpoint"]["file"]
    cfg = dict(ctx.state.json(block["templates"][mode]))
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]),
               model_id=block["checkpoint"]["model_id"], embodiment=block["embodiment"],
               native_step_limit=step_limit, native_step_limit_source=step_source,
               wall_seconds=spec["defaults"]["wall_seconds"], decision_seconds=spec_decision_seconds(ctx))
    cfg["robotwin"] = {**cfg["robotwin"], "root": str(root), "openwam_root": str(openwam),
                       "official_client_path": str(openwam / "benchmarks/robotwin/openwam2robotwin_interface.py"),
                       "official_wrapper_path": str(openwam / "benchmarks/robotwin/eval_policy_wrapper.py"),
                       "checkpoint_file": str(checkpoint / weights),
                       "normalization_file": str(checkpoint / "normalization_stats.npy"),
                       "expected_checkpoint_sha256": observed["files_sha256"][weights],
                       "expected_normalization_sha256": observed["normalization_sha256"],
                       "task_name": case["task_name"], "task_config": case["task_config"],
                       "instruction_type": case["instruction_type"], "seed": case["seed"]}
    if "first_decision_seconds" in knobs:
        cfg["first_decision_seconds"] = knobs["first_decision_seconds"]
        cfg["first_decision_seconds_source"] = knob_source(ctx, case, "first_decision_seconds")
    if mode == "review":
        # As RoboDojo's review condition (_robodojo_policy): the spec's review block, the case's task and the
        # benchmark's control rate. A review call is bounded by review.call_seconds (plus first_call_extra_seconds on
        # the first), not by the fast path's first-decision knob. The teacher's key stays in the file the block names.
        cfg.pop("first_decision_seconds", None)
        cfg.pop("first_decision_seconds_source", None)
        cfg["review"] = {**json.loads(json.dumps(spec["review"])), "task": case["task_name"],
                         "control_hz": block["control_hz"], "task_source": f"task panel case {case['case_id']}"}
        if block.get("control_hz_source"):
            # The rate the contract requires of review.control_hz, and where the spec's value comes from.
            cfg["review_control_hz_source"] = (f"oeh_policy.robotwin_hybrid.CONTROL_HZ = 250/15, which the RoboTwin "
                                               f"contract requires: {block['control_hz_source']}")
        # The candidate is one whole OpenWAM chunk read row by row through the released client
        # (oeh_policy.robotwin.OpenWAMBackend.review_chunk): max_chunk_steps must be exactly the chunk the server
        # generates, or the candidate would stop short of it or run into the next generation.
        rows, rows_source = openwam_chunk_rows(ctx, openwam, observed)
        if cfg["max_chunk_steps"] != rows:
            raise CompileError(f"review: the template's max_chunk_steps {cfg['max_chunk_steps']} is not the "
                               f"{rows} rows one OpenWAM generation gives the released client ({rows_source})")
        cfg["max_chunk_steps_source"] = rows_source
        review = cfg["review"]
        first = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0)
        # The official client's WebSocket bounds every OpenWAM request at request_timeout in both conditions; a first
        # call allowed longer would only outlast the request it waits on (the fast path's decision_seconds check).
        if first > request_timeout:
            raise CompileError(f"review: call_seconds + first_call_extra_seconds = {first:g} s exceeds the official "
                               f"RoboTwin client's request_timeout {request_timeout:g} "
                               "(benchmarks/robotwin/policy_config.yml), which bounds each OpenWAM request")
    if mode == "hybrid":
        brain = spec["brain"]
        cfg["brain"] = {"provider": brain["provider"], "model": brain["model"], "providers": brain["providers"],
                        "max_calls": brain["max_calls"], "max_tokens": brain["max_tokens"]}
        cfg["decision_seconds"] = brain["decision_seconds"]
        cfg["escalation"] = {"control_hz": block["control_hz"],
                             **{key: spec["escalation"][key] for key in ESCALATION_FIELDS},
                             **({"control_hz_source": block["control_hz_source"]}
                                if block.get("control_hz_source") else {})}
    # Every VLA inference crosses OpenWAM's released client, whose WebSocket gives one request request_timeout;
    # a longer OEH decision budget would never be reached, the transport would cut the inference first.
    for key in ("decision_seconds", "first_decision_seconds"):
        if cfg.get(key, cfg["decision_seconds"]) > request_timeout:
            raise CompileError(f"{mode}: {key} {cfg[key]:g} exceeds the official RoboTwin client's request_timeout "
                               f"{request_timeout:g} (benchmarks/robotwin/policy_config.yml), which ends every "
                               "inference first")
    check_first_decision(mode, cfg)
    return cfg



def _robotwin_kept_seed(ctx: EmitContext, case: Mapping[str, Any], pins: Mapping[str, Any]) -> tuple[int, str] | None:
    """The seed the kept-seed pre-pass's expert-check search kept for this case (L14, oeh_eval.robotwin_kept_seed):
    every condition of the case runs it. None without `kept_seeds` in the spec (each condition then searches)."""
    from .robotwin_kept_seed import SCHEMA as KEPT_SCHEMA, kept_from_trail
    if not ctx.block.get("kept_seeds"):
        return None
    path = Path(ctx.block["kept_seeds"]).expanduser().resolve()
    record = ctx.state.json(path)  # hashed into the lock's sources
    if not isinstance(record, Mapping) or record.get("schema") != KEPT_SCHEMA:
        raise CompileError(f"{path} is no {KEPT_SCHEMA} record (python -m oeh_eval.robotwin_kept_seed find)")
    if (record.get("panel") or {}).get("sha256") != ctx.panel_sha256:
        raise CompileError(f"{path} holds the kept seeds of another panel than {ctx.panel_path}; run the pre-pass "
                           "on this panel")
    if (record.get("robotwin") or {}).get("head") != pins["robotwin"]["head"]:
        raise CompileError(f"{path} was found on RoboTwin {(record.get('robotwin') or {}).get('head')}, not the pin "
                           f"{pins['robotwin']['head']}")
    entry = (record.get("cases") or {}).get(case["case_id"])
    if not isinstance(entry, Mapping):
        raise CompileError(f"{path} holds no kept seed for {case['case_id']}; run the pre-pass for it "
                           "(--cases-from with this case list)")
    for key in ("task_name", "task_config", "seed", "native_seed_start"):
        if entry.get(key) != case.get(key):
            raise CompileError(f"{path} {case['case_id']}: {key} {entry.get(key)!r} is not the panel's "
                               f"{case.get(key)!r}")
    try:
        kept = kept_from_trail(entry.get("trail") or [], case["native_seed_start"])
    except ValueError as exc:
        raise CompileError(f"{path} {case['case_id']}: {exc}") from None
    if entry.get("kept_seed") != kept:
        raise CompileError(f"{path} {case['case_id']}: kept_seed {entry.get('kept_seed')!r} is not the seed its "
                           f"trail kept, {kept}")
    return kept, (f"{path} (sha256 {ctx.state.file_sha(path)[:12]}): the pre-pass's official expert-check search "
                  f"from {case['native_seed_start']} kept {kept} ({entry.get('probed_utc')})")


def emit_robotwin(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """RoboTwin through its pinned script/eval_policy.py loop (the campaign.v3 schema oeh_eval.robotwin loads)."""
    block, spec = ctx.block, ctx.spec
    pins = checked_pins(ctx)
    if set(pins) != {"robotwin", "xpolicylab"}:
        raise CompileError("robotwin pins must name robotwin and xpolicylab")
    root, openwam = Path(block["root"]).expanduser().resolve(), Path(block["openwam_root"]).expanduser().resolve()
    live = subprocess.run(["git", "-C", str(openwam), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    if case.get("native_seed_start") != 100000 * (case["seed"] + 1) or case.get("test_num") != 1:
        raise CompileError("the panel case must start at native seed 100000*(seed+1) with test_num 1")
    knobs = case_settings(ctx, case)
    step_limit, step_source = _robotwin_step_limit(ctx, root, openwam, case, knobs)
    for path in (root / f"envs/{case['task_name']}.py", root / "script/eval_policy.py"):
        ctx.state.read(path)
    settings = {"task_name": case["task_name"], "task_config": case["task_config"],
                "instruction_type": case["instruction_type"], "source_commit": pins["robotwin"]["head"],
                "native_step_limit": step_limit, "test_num": 1,
                "camera": _robotwin_camera(ctx, root, case["task_config"]), "planner_fallback": False,
                "client_prefix": []}
    if "oeh_review" in declared_roles(spec) and not (settings["camera"]["collect_head_camera"]
                                                     and settings["camera"]["collect_wrist_camera"]):
        raise CompileError(f"task_config/{case['task_config']}.yml collects no head or wrist camera; the review "
                           "teacher reads the head and both wrist views")
    kept = _robotwin_kept_seed(ctx, case, pins)
    if kept is not None:
        settings["kept_seed"], settings["kept_seed_source"] = kept
    assets = _robotwin_assets(ctx, root)
    request_timeout = pinned_yaml(ctx, openwam / "benchmarks/robotwin/policy_config.yml").get("request_timeout", 300)
    observed = ctx.state.checkpoint(block["checkpoint"])
    checkpoint, weights = Path(block["checkpoint"]["dir"]).expanduser().resolve(), block["checkpoint"]["file"]
    if weights not in (observed.get("files_sha256") or {}) or \
            sorted(item.name for item in checkpoint.glob("checkpoint_step_*.safetensors")) != [weights]:
        raise CompileError(f"{checkpoint} must hold exactly one checkpoint_step_*.safetensors, {weights}, listed in "
                           f"{block['checkpoint']['name']}.observed.json")
    model = {"model_id": block["checkpoint"]["model_id"], "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    codex_home = ctx.state.identity.get("codex_home")
    launch_environment = campaign_launch_environment(ctx)  # requires the recorded codex_home, the gate's OEH_CODEX_HOME
    budgets = {"max_chunk_steps": 1, "wall_seconds": spec["defaults"]["wall_seconds"],
               "server_ready_seconds": block["server_ready_seconds"]}
    compute = compute_identity(ctx)
    emitted = Emitted({}, case["task_name"], [case["seed"]], {}, pins=pins)
    if kept is None and len(declared_roles(spec)) > 1:
        emitted.warnings.append("no kept_seeds: each condition runs the official expert-check search itself and may "
                                "keep another seed than the others (L14); run python -m oeh_eval.robotwin_kept_seed "
                                "find on the pod and set benchmarks.robotwin.kept_seeds")
    conditions = {}
    for role in declared_roles(spec):
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(openwam / "benchmarks/robotwin"),
                  "env": block["policy_env"], "checkpoint_name": block["checkpoint"]["label"],
                  "checkpoint_dir": str(checkpoint), "eval_env": block["sim_env"]}
        if oeh:
            policy["endpoint"] = block["endpoint"]
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": (hybrid_model_entry(ctx, model) if role == "oeh_hybrid" else
                           review_model_entry(ctx, model, role) if role in TEACHER_ROLES else dict(model)),
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            mode = MODES[role]
            frozen = freeze_policy(ctx, case["case_id"], FROZEN_NAMES.get(role, mode), "robotwin",
                                   _robotwin_policy(ctx, case, mode, root, openwam, observed, step_limit,
                                                    step_source, knobs, request_timeout))
            emitted.policy_configs[role] = frozen
            # The loader matches configuration_ref against the frozen file's own sha256.
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
            if mode == "hybrid":
                entry["configuration"]["codex_home"] = codex_home  # the same directory as OEH_CODEX_HOME
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": "robotwin", "split": spec["defaults"]["split"],
                      "benchmark_root": str(root), "openwam_root": str(openwam), "seeds": [case["seed"]],
                      "benchmark_settings": settings, "assets": assets,
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": launch_environment}
    return emitted


def robotwin_spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """A RoboTwin block's conditions, checked before any case is compiled: RoboTwin runs direct, oeh_fast, oeh_hybrid
    and oeh_review (oeh_policy.robotwin_review), each OEH one from its template. The review settings only RoboDojo
    implements (the guard, the on_stall schedule, the brain channel) are refused by the policy contract's own rule
    (oeh_policy.contracts.check_review_benchmark) when oeh_policy is importable; else the freeze refuses them."""
    if "oeh_hybrid_v4" in declared:
        raise CompileError(f"benchmarks.{name}: oeh_hybrid_v4 (the review teacher on the on_stall schedule) runs on "
                           "RoboDojo only")
    missing = sorted({MODES[role] for role in declared if role in MODES} - set(block.get("templates") or {}))
    if missing:
        raise CompileError(f"benchmarks.{name}.templates names no {missing} template for the declared conditions")
    if "oeh_review" in declared:
        try:
            from oeh_policy.contracts import check_review_benchmark
        except ImportError:
            return
        try:
            check_review_benchmark("robotwin", spec["review"])
        except ValueError as exc:
            raise CompileError(f"benchmarks.{name}: {exc}") from None


def freeze_robotwin(template: Path, output: Path, python: Path) -> dict[str, Any]:
    try:
        from oeh_policy.robotwin_freeze import freeze
    except ImportError:
        freeze_subprocess([str(python), "-m", "oeh_policy.robotwin_freeze", str(template), str(output)])
        return {}
    freeze(template, output)
    return {}
