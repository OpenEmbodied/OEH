"""RoboCasa365's matrix emitter: one frozen panel case -> the campaign.v3 config ``oeh_eval.robocasa365`` loads, and the
frozen review config its oeh_review condition names.

The compile part of RoboCasa365's ``bench.adapter`` Provider (``oeh_eval.robocasa365_provider``, the row
``bench.robocasa365``): the compiler reaches it through that row (``matrix_emit.emitter_for`` / ``freezer_for``), never by
importing it, and it imports from ``oeh_eval.matrix_emit`` only names of ``EMIT_KIT``. Moved unchanged out of the
compiler's tables (B4): ``emit_robocasa365``, ``robocasa365_spec_check`` and the policy freezer (``freeze_robocasa365``,
formerly ``_freeze_robocasa365``); the block's required keys are the row module's ``REQUIRED``.

As every emitter, it types nothing by hand: the task's group and horizon come from the pinned robocasa registry, the
client's request bound from the pinned ``policy_config.yml``, OpenWAM's chunk length from its deploy config and the
checkpoint's own ``config.yaml``, the checkpoint's revision and weights file from the download the pod observed, every
other identity from the pod state; every file read is hashed into the lock.

RoboCasa365 runs two conditions: OpenWAM's released client in the pinned loop (``direct``) and the same client
reviewed through OEH (``oeh_review``, ``oeh_policy.robocasa365_review``). OEH's fast, hybrid and hybrid-v4 paths are
not ported to the mobile base, so a spec declaring them is refused.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from . import robocasa365
from .matrix_emit import (HEX40, CompileError, EmitContext, Emitted, campaign_launch_environment, case_settings,
                          checked_pins, compute_identity, condition_comparisons, declared_roles, freeze_policy,
                          freeze_subprocess, knob_source, openwam_chunk_rows, review_model_entry, spec_decision_seconds)
from .robocasa365_client import OPENWAM_SOURCES, ROBOCASA_SOURCES, ROBOSUITE_SOURCES

BENCHMARK = robocasa365.BENCHMARK
# The checkouts a RoboCasa365 block pins (oeh-identity.json keys, written by ops/pod/44_robocasa365.sh and 35_openwam).
PIN_KEYS = ("robocasa365", "robosuite_rc365", "xpolicylab")
ROLES = ("direct", "oeh_review")
# What a RoboCasa365 review teacher is shown (oeh_policy.robocasa365_review): the gym wrapper's three views, the arm's
# measured pose with the commanded and the measured opening, the mobile base's pose and the base motion OpenWAM's
# proposal commands, and the packet fields every review benchmark shares.
TEACHER_INPUTS = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right", "ee_state",
                  "gripper_command_ledger", "gripper_measured_opening", "mobile_base", "episode_start_ee_state",
                  "task_instruction", "task_context", "native_step", "openwam_candidate", "openwam_base_motion",
                  "previous_decision_record"]
TEMPLATE_MODE = "review"


def robocasa365_spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], name: str) -> None:
    """A RoboCasa365 block's conditions: direct and oeh_review only, the review one from a review template. The review
    settings only RoboDojo implements (the guard, the on_stall schedule, the brain channel) are refused by the policy
    contract's own rule (oeh_policy.contracts.check_review_benchmark) when oeh_policy is importable; else the freeze
    refuses them."""
    declared = declared_roles(spec)
    other = [role for role in declared if role not in ROLES]
    if other:
        raise CompileError(f"benchmarks.{name}: RoboCasa365 runs the direct and oeh_review conditions only (OEH's "
                           f"review port, oeh_policy.robocasa365_review), not {other}")
    templates = set(block.get("templates") or {})
    if templates - {TEMPLATE_MODE} or ("oeh_review" in declared and TEMPLATE_MODE not in templates):
        raise CompileError(f"benchmarks.{name}.templates names the review template only "
                           f"(oeh_policy/examples/robocasa365-review.template.json), found {sorted(templates)}")
    if "oeh_review" in declared:
        try:
            from oeh_policy.contracts import check_review_benchmark
        except ImportError:
            return
        try:
            check_review_benchmark(BENCHMARK, spec["review"])
        except ValueError as exc:
            raise CompileError(f"benchmarks.{name}: {exc}") from None


def _git_head(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()


def _checkouts(ctx: EmitContext) -> tuple[dict[str, dict[str, Any]], Path, Path, Path]:
    """The pins, each at the commit OpenWAM's setup_env.sh pins and unmodified, and the block's roots as the pod
    recorded them."""
    block = ctx.block
    pins = checked_pins(ctx)
    if set(pins) != set(PIN_KEYS):
        raise CompileError(f"benchmarks.{ctx.benchmark}.pins must name exactly {list(PIN_KEYS)}")
    root = Path(block["root"]).expanduser().resolve()
    robosuite = Path(block["robosuite_root"]).expanduser().resolve()
    openwam = Path(block["openwam_root"]).expanduser().resolve()
    for key, field, path, pin in (("robocasa365", "root", root, robocasa365.PINNED_ROBOCASA_COMMIT),
                                  ("robosuite_rc365", "robosuite_root", robosuite,
                                   robocasa365.PINNED_ROBOSUITE_COMMIT)):
        if pins[key]["head"] != pin:
            raise CompileError(f"pins.{key} {pins[key]['head']} is not the commit OpenWAM's "
                               f"benchmarks/robocasa365/setup_env.sh pins, {pin}")
        if Path(pins[key]["root"]).resolve() != path:
            raise CompileError(f"benchmarks.{ctx.benchmark}.{field} {path} is not the {key} checkout the pod "
                               f"recorded, {pins[key]['root']}")
        if pins[key]["dirty"]:
            raise CompileError(f"{key} checkout {path} has tracked edits {pins[key]['dirty']}; RoboCasa365 runs it "
                               "unmodified")
    live = _git_head(openwam)
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    return pins, root, robosuite, openwam


def _task(ctx: EmitContext, case: Mapping[str, Any], root: Path, openwam: Path,
          pins: Mapping[str, Any]) -> tuple[int, str]:
    """The case's task, group and horizon as the pinned sources state them: one of the registry's target tasks of its
    group (and of OpenWAM's target_tasks.txt), run with RoboCasa's own horizon; the panel and any case knob agree."""
    for key, value in (("split", robocasa365.SPLIT), ("num_trials", 1)):
        if case.get(key) != value:
            raise CompileError(f"the panel case's {key} is {case.get(key)!r}; RoboCasa365 campaigns run {value!r}")
    if type(case.get("seed")) is not int or case["seed"] < 0:
        raise CompileError("the panel case needs a non-negative integer native seed")
    task, group = case.get("task"), case.get("group")
    if group not in robocasa365.GROUPS:
        raise CompileError(f"the panel case's group {group!r} is not one of {list(robocasa365.GROUPS)}")
    registry = root / "robocasa/utils/dataset_registry.py"
    ctx.state.read(registry)  # hashed into the lock's sources
    try:
        tables = robocasa365.registry_tables(registry)
    except (OSError, SyntaxError, ValueError) as exc:
        raise CompileError(f"{registry}: {exc}") from None
    head = pins["robocasa365"]["head"][:7]
    if task not in tables["targets"].get(group, []):
        raise CompileError(f"{task!r} is not one of RoboCasa365's {group} target tasks (robocasa {head} "
                           "robocasa/utils/dataset_registry.py TARGET_TASKS)")
    listed = [line.strip() for line in ctx.state.read(openwam / "benchmarks/robocasa365/target_tasks.txt")
              .decode("utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
    if task not in listed:
        raise CompileError(f"{task} is not in OpenWAM's benchmarks/robocasa365/target_tasks.txt")
    horizon = tables["horizons"].get(task)
    if type(horizon) is not int or horizon < 1:
        raise CompileError(f"robocasa {head} defines no horizon for {task}")
    source = (f"robocasa {head} robocasa/utils/dataset_registry.py {task} horizon {horizon}: robocasa's "
              f"get_task_horizon, which OpenWAM {pins['xpolicylab']['head'][:7]} benchmarks/robocasa365/single_eval.py "
              "_resolve_max_steps returns with max_steps_override null (policy_config.yml)")
    knobs = case_settings(ctx, case)
    if "first_decision_seconds" in knobs:
        raise CompileError(f"{knob_source(ctx, case, 'first_decision_seconds')}: first_decision_seconds bounds a fast "
                           "decision; RoboCasa365 runs review mode, whose calls review.call_seconds bounds")
    for label, value in (("the panel's native_step_limit", case.get("native_step_limit")),
                         (knob_source(ctx, case, "native_step_limit"), knobs.get("native_step_limit", horizon))):
        if value != horizon:
            raise CompileError(f"{label} {value} differs from RoboCasa's horizon: {source}")
    return horizon, source


def _client_settings(ctx: EmitContext, openwam: Path) -> dict[str, Any]:
    """The pinned policy_config.yml lines the loop runs with (the adapter freezes the same ones)."""
    path = openwam / "benchmarks/robocasa365/policy_config.yml"
    try:
        client = robocasa365.yaml_scalars(ctx.state.read(path).decode("utf-8"), robocasa365.CLIENT_SETTINGS)
    except ValueError as exc:
        raise CompileError(f"{path}: {exc}") from None
    if client["max_steps_override"] is not None:
        raise CompileError(f"{path} sets max_steps_override; the benchmark runs RoboCasa's own horizon")
    if type(client["request_timeout"]) is not int or client["request_timeout"] < 1:
        raise CompileError(f"{path}: request_timeout {client['request_timeout']!r} is not a positive integer")
    return client


def _assets(ctx: EmitContext, root: Path) -> dict[str, str]:
    """The kitchen asset tree's fingerprint (ops/fingerprint_assets.py) of this checkout's robocasa/models/assets, the
    folder robocasa's download_kitchen_assets fills, by its sha256."""
    path = Path(ctx.block["asset_fingerprint"]).expanduser().resolve()
    rows = ctx.state.json(path)
    expected = str((root / "robocasa/models/assets").resolve())
    if not isinstance(rows, list) or not any(isinstance(row, Mapping) and row.get("root") == expected and
                                             row.get("tree_sha256") and row.get("files") for row in rows):
        raise CompileError(f"{path} fingerprints no {expected}; run ops/fingerprint_assets.py {path} {expected}")
    return {str(path): ctx.state.sources[str(path)]}


def _checkpoint(ctx: EmitContext) -> tuple[dict[str, Any], Path, str, str, list[str]]:
    """The released checkpoint as the pod downloaded it: its observed manifest, directory, weights file and model id
    (the repository at the observed revision). A spec without a pinned revision compiles against the observed one,
    with a warning."""
    spec = ctx.block["checkpoint"]
    observed = ctx.state.checkpoint(spec)  # cross-checked against oeh-identity.json and any pinned revision
    directory = Path(spec["dir"]).expanduser().resolve()
    files = observed.get("files_sha256") or {}
    listed = sorted(name for name in files if re.fullmatch(r"checkpoint_step_\d+\.safetensors", name))
    present = sorted(item.name for item in directory.glob("checkpoint_step_*.safetensors"))
    if len(listed) != 1 or present != listed:
        raise CompileError(f"{directory} must hold exactly one checkpoint_step_*.safetensors, the one "
                           f"{spec['name']}.observed.json lists (listed {listed}, present {present})")
    weights = listed[0]
    if spec.get("file") not in (None, weights):
        raise CompileError(f"checkpoint.file {spec['file']} is not the observed download's weights {weights}")
    for name in ("config.yaml", "normalization_stats.npy"):
        if name not in files:
            raise CompileError(f"{spec['name']}.observed.json lists no {name}")
    repo, _, pinned = str(spec["model_id"]).partition("@")
    revision = observed.get("revision")
    if observed.get("repo") != repo:
        raise CompileError(f"the observed download is {observed.get('repo')!r}, the spec's checkpoint {repo!r}")
    if not isinstance(revision, str) or not HEX40.fullmatch(revision):
        raise CompileError(f"{spec['name']}.observed.json records no 40-hex revision")
    if pinned and pinned != revision:
        raise CompileError(f"checkpoint.model_id names revision {pinned}, the download is {revision}")
    warnings = [] if spec.get("revision") else [
        f"checkpoint {spec['name']} has no pinned revision: compiled against the observed download {revision} "
        f"(state {spec['name']}.observed.json); pin benchmarks.{ctx.benchmark}.checkpoint.revision before the formal "
        "round"]
    return observed, directory, weights, f"{repo}@{revision}", warnings


def _policy(ctx: EmitContext, case: Mapping[str, Any], paths: Mapping[str, Path], observed: Mapping[str, Any],
            weights: str, model_id: str, horizon: int, horizon_source: str, request_timeout: int) -> dict[str, Any]:
    """The repository's review template, filled with the case, the pod identities and the spec."""
    block, spec = ctx.block, ctx.spec
    checkpoint, openwam = paths["checkpoint"], paths["openwam"]
    cfg = dict(ctx.state.json(block["templates"][TEMPLATE_MODE]))
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]), model_id=model_id,
               embodiment=block["embodiment"], native_step_limit=horizon, native_step_limit_source=horizon_source,
               wall_seconds=spec["defaults"]["wall_seconds"], decision_seconds=spec_decision_seconds(ctx))
    folder = openwam / "benchmarks/robocasa365"
    cfg["robocasa365"] = {**cfg["robocasa365"], "root": str(paths["root"]), "robosuite_root": str(paths["robosuite"]),
                          "openwam_root": str(openwam),
                          "official_client_path": str(folder / "openwam2robocasa365_interface.py"),
                          "official_eval_path": str(folder / "single_eval.py"),
                          "checkpoint_file": str(checkpoint / weights),
                          "normalization_file": str(checkpoint / "normalization_stats.npy"),
                          "expected_checkpoint_sha256": observed["files_sha256"][weights],
                          "expected_normalization_sha256": observed["normalization_sha256"],
                          "task": case["task"], "split": case["split"], "seed": case["seed"]}
    # As RoboTwin's review condition: the spec's review block, the case's task and the benchmark's control rate. The
    # teacher's credentials stay in the file the block names.
    cfg["review"] = {**json.loads(json.dumps(spec["review"])), "task": case["task"],
                     "control_hz": block["control_hz"], "task_source": f"task panel case {case['case_id']}"}
    if block.get("control_hz_source"):
        cfg["review_control_hz_source"] = (f"oeh_policy.robocasa365.CONTROL_HZ = 20, which the RoboCasa365 contract "
                                           f"requires: {block['control_hz_source']}")
    # The candidate is one fresh full OpenWAM chunk read row by row through the released client
    # (oeh_policy.robocasa365.OpenWAMBackend.review_chunk): exactly the rows one generation gives.
    rows, rows_source = openwam_chunk_rows(ctx, openwam, observed)
    if cfg["max_chunk_steps"] != rows:
        raise CompileError(f"review: the template's max_chunk_steps {cfg['max_chunk_steps']} is not the {rows} rows "
                           f"one OpenWAM generation gives the released client ({rows_source})")
    cfg["max_chunk_steps_source"] = rows_source
    review = cfg["review"]
    first = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0)
    # The released client's WebSocket bounds every OpenWAM request at request_timeout in both conditions; a first call
    # allowed longer would only outlast the request it waits on.
    if first > request_timeout:
        raise CompileError(f"review: call_seconds + first_call_extra_seconds = {first:g} s exceeds the official "
                           f"RoboCasa365 client's request_timeout {request_timeout} "
                           "(benchmarks/robocasa365/policy_config.yml), which bounds each OpenWAM request")
    if cfg["decision_seconds"] > request_timeout:
        raise CompileError(f"review: decision_seconds {cfg['decision_seconds']:g} exceeds the official RoboCasa365 "
                           f"client's request_timeout {request_timeout} (benchmarks/robocasa365/policy_config.yml)")
    return cfg


def emit_robocasa365(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """RoboCasa365 through OpenWAM's pinned benchmarks/robocasa365/single_eval.py loop (the campaign.v3 schema
    oeh_eval.robocasa365 loads)."""
    block, spec = ctx.block, ctx.spec
    robocasa365_spec_check(spec, block, ctx.benchmark)
    pins, root, robosuite, openwam = _checkouts(ctx)
    horizon, horizon_source = _task(ctx, case, root, openwam, pins)
    client = _client_settings(ctx, openwam)
    # What the loop executes or reads, hashed into the lock's sources (the adapter freezes the same files).
    for path in ([openwam / name for name in OPENWAM_SOURCES] + [root / name for name in ROBOCASA_SOURCES]
                 + [robosuite / name for name in ROBOSUITE_SOURCES]):
        ctx.state.read(path)
    assets = _assets(ctx, root)
    observed, checkpoint, weights, model_id, warnings = _checkpoint(ctx)
    model = {"model_id": model_id, "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    label = f"{block['checkpoint']['label']}-{observed['revision'][:7]}"
    launch_environment = campaign_launch_environment(ctx)  # requires the recorded codex_home (OEH_CODEX_HOME)
    budgets = {"max_chunk_steps": 1, "wall_seconds": spec["defaults"]["wall_seconds"],
               "server_ready_seconds": block["server_ready_seconds"]}
    compute = compute_identity(ctx)
    settings = {"task": case["task"], "split": case["split"], "group": case["group"],
                "source_commit": pins["robocasa365"]["head"], "robosuite_commit": pins["robosuite_rc365"]["head"],
                "native_step_limit": horizon, "num_trials": 1, "client_prefix": []}
    emitted = Emitted({}, case["task"], [case["seed"]], {}, pins=pins, warnings=warnings)
    paths = {"root": root, "robosuite": robosuite, "openwam": openwam, "checkpoint": checkpoint}
    conditions = {}
    for role in declared_roles(spec):
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(openwam / "benchmarks/robocasa365"),
                  "env": block["policy_env"], "checkpoint_name": label, "checkpoint_dir": str(checkpoint),
                  "eval_env": block["sim_env"]}
        if oeh:
            policy["endpoint"] = block["endpoint"]
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": ({**review_model_entry(ctx, model, role), "teacher_inputs": list(TEACHER_INPUTS)} if oeh
                           else dict(model)),
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            frozen = freeze_policy(ctx, case["case_id"], TEMPLATE_MODE, BENCHMARK,
                                   _policy(ctx, case, paths, observed, weights, model_id, horizon, horizon_source,
                                           client["request_timeout"]))
            emitted.policy_configs[role] = frozen
            # The loader matches configuration_ref against the frozen file's own sha256.
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": BENCHMARK, "split": spec["defaults"]["split"],
                      "benchmark_root": str(root), "robosuite_root": str(robosuite), "openwam_root": str(openwam),
                      "seeds": [case["seed"]], "benchmark_settings": settings, "assets": assets,
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": launch_environment}
    return emitted


def freeze_robocasa365(template: Path, output: Path, python: Path) -> dict[str, Any]:
    try:
        from oeh_policy.robocasa365_freeze import freeze
    except ImportError:
        freeze_subprocess([str(python), "-m", "oeh_policy.robocasa365_freeze", str(template), str(output)])
        return {}
    freeze(template, output)
    return {}

