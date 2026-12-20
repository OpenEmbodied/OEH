"""The LIBERO family's matrix emitter: one frozen panel case of LIBERO, LIBERO-Plus or LIBERO-Pro -> the campaign.v3
config ``oeh_eval.libero`` loads, and the frozen OEH policy configs its fast, hybrid and review conditions name.

The compile half of the ``bench.libero`` Provider (``oeh_eval.libero_provider``, the module of the rows
``bench.libero``, ``bench.libero_plus`` and ``bench.libero_pro`` of service ``bench.adapter``). The matrix compiler
reaches it through those rows (``oeh_eval.matrix_emit.emitter_for``, ``block_keys``, ``spec_check_for``,
``freezer_for``), never by importing it: the row module imports this one only when a LIBERO-family case is compiled,
so loading a campaign never imports the compiler. Moved unchanged from ``oeh_eval.matrix_emit`` (plugin protocol R1.2,
R2.1; the policy freezer renamed ``_freeze_libero`` -> ``freeze_libero``, the kit's helpers by their public names)
together with the emit-time
constants of the benchmark's two entries, ``oeh_eval.libero_official.FOLDERS`` (the official client loop's folder per
benchmark) and ``oeh_eval.libero_openwam.OFFICIAL_SERVER_FLAGS`` (the official server's flags), which the compiler no
longer imports. The shared emit vocabulary comes from ``oeh_eval.matrix_emit``'s public ``EMIT_KIT``, as for RoboTwin.

As every emitter, it types nothing by hand: the client protocol and step budget come from the pinned
``policy_config.yml``, the client's request bound from the pinned ``single_eval.py``, the task files from the pinned
checkouts (LIBERO-Pro's against the pod's ``state/libero-pro-manifest.json``), every other identity from the pod state;
every file read is hashed into the lock.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from .libero import PROTOCOL_KEYS as LIBERO_PROTOCOL_KEYS, plus_bddl_name, plus_init_states_file, \
    task_map as libero_task_map
from .libero import PRO_MANIFEST, PRO_MANIFEST_SCHEMA, check_pro_task, pro_task_files
from .libero_official import FOLDERS as LIBERO_FOLDERS
from .libero_openwam import OFFICIAL_SERVER_FLAGS
from .matrix_emit import (CLIENT_MARGIN_SECONDS, ESCALATION_FIELDS, FROZEN_NAMES, MODES, TEACHER_ROLES, CompileError,
                          EmitContext, Emitted, campaign_launch_environment, case_settings, check_first_decision,
                          checked_pins, compute_identity, condition_comparisons, declared_roles, freeze_policy,
                          freeze_subprocess, hybrid_model_entry, knob_source, model_call_seconds, review_model_entry,
                          spec_decision_seconds)
from .record import encoded


def _libero_protocol(ctx: EmitContext, openwam: Path, suite: str) -> dict[str, Any]:
    """The client protocol exactly as the pinned policy_config.yml defines it (LiberoConfig._protocol_from_pinned)."""
    try:
        import yaml
    except ImportError as exc:
        raise CompileError("PyYAML is required to read the pinned policy_config.yml: pip install "
                           "'oeh-eval[matrix]'") from exc
    path = openwam / "benchmarks" / LIBERO_FOLDERS[ctx.benchmark] / "policy_config.yml"
    official = yaml.safe_load(ctx.state.read(path)) or {}
    values = {key: official.get(key) for key in LIBERO_PROTOCOL_KEYS}
    values["num_trials"] = 1  # the campaign's one trial, passed on the official CLI
    values["max_steps"] = (official.get("max_steps_by_suite") or {}).get(suite, official.get("max_steps"))
    return values


def _libero_task(ctx: EmitContext, root: Path, case: Mapping[str, Any]) -> None:
    """The panel case must exist in the pinned checkout the way the loader's freeze resolves it."""
    suite, index, name = case["suite"], case["task_id"], case["task_name"]
    map_path = root / "libero/libero/benchmark/libero_suite_task_map.py"
    ctx.state.read(map_path)
    names = libero_task_map(map_path).get(suite)
    if not isinstance(names, list) or not index < len(names) or names[index] != name:
        raise CompileError(f"the pinned task map has no task {name!r} at {suite}[{index}]")
    if ctx.benchmark == "libero":
        ctx.state.read(root / "libero/libero/bddl_files" / suite / f"{name}.bddl")
        ctx.state.read(root / "libero/libero/init_files" / suite / f"{name}.pruned_init")
        return
    if ctx.benchmark == "libero_pro":
        _libero_pro_task(ctx, root, case, libero_task_map(map_path))
        return
    # LIBERO-Plus opens the base task's BDDL and init states for a perturbed name (LiberoConfig._task_identity).
    init_file = plus_init_states_file(suite, name)
    if init_file is None:
        raise CompileError(f"LIBERO-Plus resolves no init-states file for {name!r}")
    try:
        bddl_file = plus_bddl_name(name)
    except ValueError as exc:
        raise CompileError(str(exc)) from exc
    ctx.state.read(root / "libero/libero/bddl_files" / suite / bddl_file)
    ctx.state.read(root / "libero/libero/init_files" / init_file)
    category = case.get("category") or case.get("domain")
    rows = [row for row in (ctx.state.json(root / "libero/libero/benchmark/task_classification.json")
                            .get(suite) or []) if row.get("id") == index + 1]
    if len(rows) != 1 or rows[0].get("name") != name or rows[0].get("category") != category or \
            ("difficulty_level" in case and rows[0].get("difficulty_level") != case["difficulty_level"]):
        raise CompileError(f"task_classification.json {suite} id {index + 1} is not the panel's {name!r} "
                           f"({category}, level {case.get('difficulty_level')})")


def _libero_pro_task(ctx: EmitContext, root: Path, case: Mapping[str, Any], names: Mapping[str, Any]) -> None:
    """LIBERO-Pro: the perturbed suite's BDDL and init states (lock sources) and the base task's BDDL they must differ
    from (LiberoConfig._pro_task_identity), checked against the pod's record of those files (32_libero_pro.sh): the
    case's init state must exist, since single_eval would silently take init_state_index modulo the file's count."""
    suite, index, name = case["suite"], case["task_id"], case["task_name"]
    try:
        paths = pro_task_files(root, names, suite, index, name)
        digests = {key: ctx.state.file_sha(path) for key, path in paths.items()}
        check_pro_task(suite, name, digests, case)
    except ValueError as exc:
        raise CompileError(str(exc)) from None
    record = ctx.state.directory / PRO_MANIFEST
    if not record.is_file():
        raise CompileError(f"{record} missing: run ops/pod/32_libero_pro.sh, which records LIBERO-Pro's task files")
    manifest = ctx.state.json(record)
    rows = [row for row in ((manifest.get("suites") or {}).get(suite) or {}).get("tasks") or []
            if isinstance(row, Mapping) and row.get("task_id") == index]
    if manifest.get("schema") != PRO_MANIFEST_SCHEMA or len(rows) != 1 or rows[0].get("task_name") != name:
        raise CompileError(f"state/{PRO_MANIFEST} records no {suite}[{index}] {name!r}: run ops/pod/32_libero_pro.sh")
    recorded = {key: rows[0].get(f"{key}_sha256") for key in ("bddl", "base_bddl")}
    recorded["init"] = rows[0].get("init_states_sha256")
    if recorded != digests:
        raise CompileError(f"{suite}/{name}: the task files differ from state/{PRO_MANIFEST}; re-run 32_libero_pro.sh")
    count, start = rows[0].get("init_states"), case.get("init_state_index", 0)
    if type(count) is not int or not start < count:
        raise CompileError(f"{case['case_id']}: init_state_index {start}, but {suite}/{name}.pruned_init holds {count} "
                           "init states (select_libero_pro_panel50.py --pod-manifest keeps to the recorded counts)")


def _libero_policy(ctx: EmitContext, case: Mapping[str, Any], mode: str, protocol: Mapping[str, Any],
                   knobs: Mapping[str, Any]) -> dict[str, Any]:
    """The repository template for this mode, filled with the case, the pod identities and the spec."""
    block, spec = ctx.block, ctx.spec
    openwam = Path(block["openwam_root"])
    gpu, driver = ctx.state.gpu()
    cfg = dict(ctx.state.json(block["templates"][mode]))
    cfg.update(model_id=block["checkpoint"]["model_id"], source_root=str(openwam), benchmark_root=block["root"],
               checkpoint_dir=block["checkpoint"]["dir"], checkpoint_name=block["checkpoint"]["file"],
               official_deploy_config=str(openwam / "configs/deploy.yaml"),
               official_client_config=str(openwam / "benchmarks" / LIBERO_FOLDERS[ctx.benchmark] /
                                          "policy_config.yml"),
               official_server=dict(OFFICIAL_SERVER_FLAGS), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]),
               compute={"device": block["server_device"], "gpu": f"{gpu} (driver {driver})",
                        "server_env": ctx.state.env_identity(block["policy_freeze"])},
               max_chunk_steps=1, native_step_limit=protocol["max_steps"],
               wall_seconds=spec["defaults"]["wall_seconds"], decision_seconds=spec_decision_seconds(ctx),
               native={**cfg.get("native", {}), **protocol, "suite": case["suite"], "task_id": case["task_id"]})
    if "first_decision_seconds" in knobs:
        cfg["first_decision_seconds"] = knobs["first_decision_seconds"]
        cfg["first_decision_seconds_source"] = knob_source(ctx, case, "first_decision_seconds")
    if mode == "hybrid":
        brain = spec["brain"]
        cfg["brain"] = {"provider": brain["provider"], "model": brain["model"],
                        "reasoning_effort": brain["reasoning_effort"], "providers_path": brain["providers"],
                        "max_calls": brain["max_calls"], "max_tokens": brain["max_tokens"]}
        cfg["decision_seconds"] = brain["decision_seconds"]
        cfg["escalation"] = {"control_hz": block["control_hz"],
                             **{key: spec["escalation"][key] for key in ESCALATION_FIELDS},
                             **({"control_hz_source": block["control_hz_source"]}
                                if block.get("control_hz_source") else {})}
        # The server's check re-runs this interpreter to re-read robosuite's OSC_POSE scale.
        cfg["osc_controller"] = {"python": str(Path(block["sim_env"]) / "bin/python")}
    elif mode == "review":
        _libero_review(ctx, case, cfg)
    check_first_decision(mode, cfg)
    return cfg


# What a LIBERO-family teacher is shown (oeh_policy.libero_review): the two official views, the measured pose with the
# commanded and the measured opening, and the packet fields every review benchmark shares.
LIBERO_TEACHER_INPUTS = ["agentview", "eye_in_hand", "ee_state", "gripper_command_ledger", "gripper_measured_opening",
                         "episode_start_ee_state", "task_instruction", "task_context", "native_step",
                         "openwam_candidate", "previous_decision_record"]


def libero_review_task(case: Mapping[str, Any]) -> tuple[str | None, str]:
    """A LIBERO-family case's review.task and where it comes from. The teacher's task notes
    (teacher/<benchmark>/task_context.json) are keyed by the base task a case perturbs, which a LIBERO-Plus panel case
    names (base_task); a LIBERO task is its own base. A Language Instructions case gets none: its perturbation is the
    instruction's wording, and the note, written from the base task's goal, would hand the teacher the original back."""
    if (case.get("category") or case.get("domain")) == "Language Instructions":
        return None, (f"none: task panel case {case['case_id']} is a Language Instructions variant (the base task's "
                      "note would restate the instruction it rewords)")
    key = "base_task" if case.get("base_task") else "task_name"
    return case[key], f"task panel case {case['case_id']} {key}"


def libero_request_timeout(ctx: EmitContext) -> tuple[float, str]:
    """The time the official LIBERO-family client gives one policy request, read from the pinned sources:
    single_eval.py builds OpenWAMLiberoPolicy with ``request_timeout=int(cfg.get("request_timeout", <default>))``
    from the pinned policy_config.yml (the campaign passes no request timeout on the command line)."""
    folder = Path(ctx.block["openwam_root"]) / "benchmarks" / LIBERO_FOLDERS[ctx.benchmark]
    found = re.findall(r'request_timeout=int\(cfg\.get\("request_timeout", (\d+)\)\)',
                       ctx.state.read(folder / "single_eval.py").decode())
    if len(found) != 1:
        raise CompileError(f"{folder / 'single_eval.py'}: expected one request_timeout=int(cfg.get(...)) call, found "
                           f"{len(found)}; the official client's request timeout is unknown")
    try:
        import yaml
    except ImportError as exc:
        raise CompileError("PyYAML is required to read the pinned policy_config.yml: pip install "
                           "'oeh-eval[matrix]'") from exc
    value = (yaml.safe_load(ctx.state.read(folder / "policy_config.yml")) or {}).get("request_timeout", int(found[0]))
    return float(int(value)), (f"benchmarks/{folder.name}/policy_config.yml request_timeout {value} through "
                               f"single_eval.py (default {found[0]})")


def _libero_review(ctx: EmitContext, case: Mapping[str, Any], cfg: dict[str, Any]) -> None:
    """The review condition of a LIBERO-family case: the spec's review block with the case's task and the benchmark's
    control rate, one review candidate per official server chunk, and the call bound the direct arm's client sets."""
    block = ctx.block
    # A review call is bounded by review.call_seconds (+ first_call_extra_seconds on the first call), not by the
    # first-decision knob of the fast path; decision_seconds bounds only the harness's own hold and fallback rows.
    cfg.pop("first_decision_seconds", None)
    cfg.pop("first_decision_seconds_source", None)
    task, source = libero_review_task(case)
    # The teacher's key stays in the file the block names; never in a config.
    cfg["review"] = {**json.loads(json.dumps(ctx.spec["review"])), "task": task, "task_source": source,
                     "control_hz": block["control_hz"]}
    if block.get("control_hz_source"):
        cfg["control_hz_source"] = block["control_hz_source"]
    # One candidate is the chunk the official server executes before it observes again (LiberoBackend.chunk).
    cfg["max_chunk_steps"] = OFFICIAL_SERVER_FLAGS["inference_horizon"]
    # The server's check re-runs this interpreter to re-read robosuite's OSC_POSE scale (the review rows use it).
    cfg["osc_controller"] = {"python": str(Path(block["sim_env"]) / "bin/python")}
    longest = model_call_seconds(cfg)
    limit, limit_source = libero_request_timeout(ctx)
    if longest > limit - CLIENT_MARGIN_SECONDS:
        raise CompileError(f"review: the OEH server's first call may take {longest:g} s (review.call_seconds "
                           f"{cfg['review'].get('call_seconds', 90):g} + first_call_extra_seconds "
                           f"{cfg['review'].get('first_call_extra_seconds', 0):g} + 15), more than the {limit:g} s the "
                           f"official {ctx.benchmark} client allows one request ({limit_source}) minus "
                           f"{CLIENT_MARGIN_SECONDS:g} s: the review arm would get more time per call than the direct "
                           f"arm's client gives")


def emit_libero(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """LIBERO, LIBERO-Plus and LIBERO-Pro through OpenWAM's pinned single_eval (the campaign.v3 schema
    oeh_eval.libero loads)."""
    block, spec, benchmark = ctx.block, ctx.spec, ctx.benchmark
    pins = checked_pins(ctx)
    if set(pins) != {benchmark, "xpolicylab"}:
        raise CompileError(f"{benchmark} pins must name {benchmark} and xpolicylab")
    root, openwam = Path(block["root"]), Path(block["openwam_root"])
    live = subprocess.run(["git", "-C", str(openwam), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    protocol = _libero_protocol(ctx, openwam, case["suite"])
    if (protocol["seed"], protocol["max_steps"]) != (case["seed"], case["max_steps"]):
        raise CompileError(f"panel seed/max_steps {case['seed']}/{case['max_steps']} differ from the pinned "
                           f"policy_config.yml {protocol['seed']}/{protocol['max_steps']}")
    knobs = case_settings(ctx, case)
    if knobs.get("native_step_limit", protocol["max_steps"]) != protocol["max_steps"]:
        raise CompileError(f"{benchmark} runs the official per-suite max_steps {protocol['max_steps']}; "
                           f"case_overrides native_step_limit {knobs['native_step_limit']} cannot change it")
    _libero_task(ctx, root, case)
    settings: dict[str, Any] = {
        "suite": case["suite"], "task_id": case["task_id"], "task_name": case["task_name"],
        "init_state_index": case.get("init_state_index", 0), "source_commit": pins[benchmark]["head"],
        "openwam_commit": pins["xpolicylab"]["head"], "protocol": protocol,
        "openwam_server": {"deploy_config": str(openwam / "configs/deploy.yaml"), "device": block["server_device"],
                           "flags": dict(OFFICIAL_SERVER_FLAGS)}}
    ctx.state.read(openwam / "configs/deploy.yaml")
    if benchmark == "libero_plus":
        settings["category"] = case.get("category") or case.get("domain")
        settings.update({key: case[key] for key in ("difficulty_level", "base_task") if key in case})
    observed = ctx.state.checkpoint(block["checkpoint"])
    weights = block["checkpoint"]["file"]
    if weights not in (observed.get("files_sha256") or {}):
        raise CompileError(f"{block['checkpoint']['name']}.observed.json lists no {weights}")
    model = {"model_id": block["checkpoint"]["model_id"], "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    codex_home = ctx.state.identity.get("codex_home")
    if not isinstance(codex_home, str) or not Path(codex_home).is_dir():
        raise CompileError("oeh-identity.json names no existing codex_home for the hybrid condition")
    budgets = {"max_chunk_steps": 1, "native_step_limit": protocol["max_steps"],
               "wall_seconds": spec["defaults"]["wall_seconds"], "server_ready_seconds": block["server_ready_seconds"]}
    compute = compute_identity(ctx)
    emitted = Emitted({}, case["task_name"], [protocol["seed"]], {}, pins=pins)
    conditions = {}
    for role in declared_roles(spec):
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(openwam), "env": block["policy_env"],
                  "eval_env": block["sim_env"], "checkpoint_dir": block["checkpoint"]["dir"],
                  "checkpoint_name": weights}
        if oeh:
            policy["endpoint"] = block["endpoint"]
        if role == "oeh_hybrid_v4":
            raise CompileError("oeh_hybrid_v4 (review.schedule on_stall) runs on RoboDojo only")
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": (hybrid_model_entry(ctx, model) if role == "oeh_hybrid" else
                           {**review_model_entry(ctx, model, role), "teacher_inputs": list(LIBERO_TEACHER_INPUTS)}
                           if role in TEACHER_ROLES else dict(model)),
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            mode = MODES[role]
            frozen = freeze_policy(ctx, case["case_id"], FROZEN_NAMES.get(role, mode), "libero",
                                   _libero_policy(ctx, case, mode, protocol, knobs))
            emitted.policy_configs[role] = frozen
            # The loader matches configuration_ref against the frozen config's own configuration_sha256.
            entry["configuration"] = {"policy_config": frozen["path"],
                                      "configuration_ref": frozen["configuration_sha256"]}
            if mode == "hybrid":
                entry["configuration"]["codex_home"] = codex_home
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": benchmark, "split": spec["defaults"]["split"],
                      "seeds": [protocol["seed"]], "benchmark_root": str(root), "openwam_root": str(openwam),
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "benchmark_settings": settings, "assets": {}, "conditions": conditions,
                      "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": campaign_launch_environment(ctx)}
    return emitted


def freeze_libero(template: Path, output: Path, python: Path) -> dict[str, Any]:
    """The freezer of the `libero` policy schema (oeh_policy.libero_config), in this process when oeh_policy imports,
    else in the policy env's interpreter."""
    try:
        from oeh_policy.libero_config import freeze
    except ImportError:
        return freeze_subprocess([str(python), "-m", "oeh_policy.libero_config", "freeze", str(template),
                                  str(output)])
    frozen = freeze(json.loads(template.read_text(encoding="utf-8")))
    with output.open("xb") as stream:
        stream.write(encoded(frozen))
    return {"configuration_sha256": frozen["configuration_sha256"]}
