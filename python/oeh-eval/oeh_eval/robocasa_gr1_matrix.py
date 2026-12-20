"""RoboCasa GR1's matrix emitter: (spec block, frozen panel case, pod state) -> one campaign config in the schema
`oeh_eval.robocasa_gr1` loads, plus the frozen review policy config of its OEH condition.

The compile part of RoboCasa GR1's `bench.adapter` Provider (`oeh_eval.robocasa_gr1_provider`, the row
`bench.robocasa_gr1`): the compiler reaches `emit`, `freeze` and `spec_check` through that row
(`matrix_emit.emitter_for`, `freezer_for`, `spec_check_for`; `matrix.load_spec` runs the check before any case
compiles), never by importing this module, and this module imports from `oeh_eval.matrix_emit` only names of `EMIT_KIT`.
B5 took GR1 out of the compiler's tables and out of `load_spec`'s own branch; the three functions are unchanged, the
block's required keys are the row module's `REQUIRED`, and the official-sources hashing is this module's own
(`_official_sources`).

Like RoboTwin's emitter, nothing is typed by hand: the pins, the step limit and the released client's settings come from
the pinned checkouts (`benchmarks/robocasa_gr1/policy_config.yml`), the task and seed from the panel case, the
checkpoint from the pod's observed download, the asset tree from its fingerprint, the compute from the pod's host
record; every file read is hashed into the lock. The GR1 checkpoint's HF revision is the one the pod resolved and
downloaded (`ops/pod/43_robocasa_gr1.sh`): the spec may pin it (`checkpoint.revision`, then enforced) and the model id
carries it either way.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from .contracts import safe_id
from .matrix_emit import (CompileError, EmitContext, Emitted, campaign_launch_environment, case_settings,
                          check_first_decision, checked_pins, compute_identity, condition_comparisons, declared_roles,
                          freeze_policy, knob_source, openwam_chunk_rows, pinned_yaml, review_model_entry,
                          spec_decision_seconds)
from .robocasa_gr1 import (EMBODIMENT, LOOP_PROTOCOL, PINNED_ROBOCASA_GR1_COMMIT, TASKS, client_settings, env_id,
                           loop_settings)
from .robocasa_gr1_client import CLIENT_DIR, INTERFACE

ROLES = ("direct", "oeh_review")
PINS = {"robocasa_gr1", "xpolicylab"}
# robocasa-gr1-tabletop-tasks' robosuite, as the uv env installs it (python 3.10, oeh_eval.benchmarks).
ROBOSUITE = "lib/python3.10/site-packages/robosuite"
ASSETS = "robocasa/models/assets"
# What the GR1 review teacher reads (oeh_policy.robocasa_gr1_review): the ego view, each hand's pose and closure, the
# waist, the episode-start poses, the task and its notes, the step, OpenWAM's chunk and the previous decision's record.
TEACHER_INPUTS = ["cam_ego_view", "ee_state", "hand_closure", "waist", "episode_start_ee_state", "task_instruction",
                  "task_context", "native_step", "openwam_candidate", "previous_decision_record"]
# The released client's settings the frozen review config names (oeh_policy.robocasa_gr1.CLIENT_KEYS).
CLIENT_KEYS = ("action_mode", "request_timeout", "head_camera_key", "left_wrist_camera_key", "right_wrist_camera_key",
               "prompt_key", "fallback_prompt_key", "send_state", "state_dim")


def _official_sources(ctx: EmitContext, paths: list[Path]) -> None:
    """Hash the official loop's files into the lock's sources. The part of the compiler's private helper GR1 used (it
    named no adapter directory; RoboDojo's emitter keeps the whole helper), moved here with B5: the same refusal text,
    the same reads in the same order."""
    for path in paths:
        if not Path(path).exists():
            raise CompileError(f"official source not found: {path}")
        ctx.state.read(Path(path))


def _policy_config(ctx: EmitContext, openwam: Path) -> dict[str, Any]:
    """The pinned `policy_config.yml` the loop reads (hashed into the lock)."""
    data = pinned_yaml(ctx, openwam / CLIENT_DIR / "policy_config.yml")
    if not isinstance(data, Mapping):
        raise CompileError(f"{openwam / CLIENT_DIR / 'policy_config.yml'} is not a mapping")
    return dict(data)


def _step_limit(ctx: EmitContext, pinned: Mapping[str, Any], case: Mapping[str, Any],
                knobs: Mapping[str, Any]) -> tuple[int, str]:
    """The released loop's max_steps (720 for every task); the panel case and a case knob must agree."""
    limit = loop_settings(pinned)["max_steps"]
    source = (f"OpenWAM {ctx.state.head('xpolicylab')[:7]} {CLIENT_DIR}/policy_config.yml max_steps: {limit} "
              "(single_eval.py runs every task with it)")
    for label, value in (("the panel's native_step_limit", case["native_step_limit"]),
                         ("case_overrides native_step_limit", knobs.get("native_step_limit", limit))):
        if value != limit:
            raise CompileError(f"{label} {value} differs from the pinned step limit: {source}")
    return limit, source


def _assets(ctx: EmitContext, root: Path) -> dict[str, str]:
    """The asset-tree fingerprint (ops/fingerprint_assets.py) of this checkout's robocasa/models/assets, by its sha256:
    the downloaded objects, fixtures and textures the scenes are built from."""
    path = Path(ctx.block["asset_fingerprint"]).expanduser().resolve()
    rows = ctx.state.json(path)
    expected = str((root / ASSETS).resolve())
    if not isinstance(rows, list) or not any(isinstance(row, Mapping) and row.get("root") == expected and
                                             row.get("tree_sha256") and row.get("files") for row in rows):
        raise CompileError(f"{path} fingerprints no {expected}; run ops/fingerprint_assets.py {path} {expected}")
    return {str(path): ctx.state.sources[str(path)]}


def _checkpoint(ctx: EmitContext) -> tuple[dict[str, Any], Path, str, str, str]:
    """(observed manifest, directory, weight file, model id with the revision the pod downloaded, the conditions'
    checkpoint name: the spec's label, else the checkpoint's name and the revision's first 7 characters, as
    RoboTwin's label reads)."""
    spec = ctx.block["checkpoint"]
    observed = ctx.state.checkpoint(spec)
    directory = Path(spec["dir"]).expanduser().resolve()
    listed = sorted(name for name in observed.get("files_sha256") or {} if name.endswith(".safetensors"))
    present = sorted(item.name for item in directory.glob("checkpoint_step_*.safetensors"))
    weights = spec.get("file") or (listed[0] if len(listed) == 1 else None)
    if weights is None or listed != [weights] or present != [weights]:
        raise CompileError(f"{directory} must hold exactly one checkpoint_step_*.safetensors listed in "
                           f"{spec['name']}.observed.json (found {present}, listed {listed})")
    revision = observed.get("revision")
    if not isinstance(revision, str) or not revision:
        raise CompileError(f"{spec['name']}.observed.json records no HF revision")
    label = spec.get("label") or f"{spec['name']}-{revision[:7]}"
    if not safe_id(label):
        raise CompileError(f"checkpoint label {label!r} is not a safe identifier")
    return observed, directory, weights, f"{spec['model_id']}@{revision}", label


def _review_policy(ctx: EmitContext, case: Mapping[str, Any], root: Path, openwam: Path, pinned: Mapping[str, Any],
                   observed: Mapping[str, Any], directory: Path, weights: str, model_id: str, step_limit: int,
                   step_source: str) -> dict[str, Any]:
    """The repository's review template, filled with the case, the pod identities and the spec."""
    block, spec = ctx.block, ctx.spec
    cfg = dict(ctx.state.json(block["templates"]["review"]))
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]),
               model_id=model_id, embodiment=block["embodiment"], native_step_limit=step_limit,
               native_step_limit_source=step_source, wall_seconds=spec["defaults"]["wall_seconds"],
               decision_seconds=spec_decision_seconds(ctx))
    client = openwam / CLIENT_DIR
    settings = client_settings(pinned)
    cfg["robocasa_gr1"] = {**cfg["robocasa_gr1"], "root": str(root),
                           "robosuite_root": str(Path(block["sim_env"]).expanduser().resolve() / ROBOSUITE),
                           "openwam_root": str(openwam), "official_client_path": str(client / f"{INTERFACE}.py"),
                           "official_runner_path": str(client / "single_eval.py"),
                           "official_config_path": str(client / "policy_config.yml"),
                           "checkpoint_file": str(directory / weights),
                           "normalization_file": str(directory / "normalization_stats.npy"),
                           "expected_checkpoint_sha256": observed["files_sha256"][weights],
                           "expected_normalization_sha256": observed["normalization_sha256"],
                           "task": case["task"], "env_id": case["env_id"], "seed": case["seed"],
                           **{key: settings[key] for key in CLIENT_KEYS}}
    # As RoboTwin's review condition: the spec's review block, the case's task (the key of its teacher notes) and the
    # benchmark's control rate. A review call is bounded by review.call_seconds (plus first_call_extra_seconds on the
    # first), not by the fast path's first-decision knob. The teacher's key stays in the file the block names.
    cfg.pop("first_decision_seconds", None)
    cfg.pop("first_decision_seconds_source", None)
    cfg["review"] = {**json.loads(json.dumps(spec["review"])), "task": case["task"],
                     "control_hz": block["control_hz"], "task_source": f"task panel case {case['case_id']}"}
    if block.get("control_hz_source"):
        cfg["review_control_hz_source"] = (f"oeh_policy.robocasa_gr1.CONTROL_HZ, which the RoboCasa GR1 contract "
                                           f"requires: {block['control_hz_source']}")
    # The candidate is one whole OpenWAM chunk read row by row through the released client
    # (oeh_policy.robocasa_gr1.OpenWAMBackend.review_chunk): max_chunk_steps must be exactly the chunk the server
    # generates, or the candidate would stop short of it or run into the next generation.
    rows, rows_source = openwam_chunk_rows(ctx, openwam, observed)
    if cfg["max_chunk_steps"] != rows:
        raise CompileError(f"review: the template's max_chunk_steps {cfg['max_chunk_steps']} is not the {rows} rows "
                           f"one OpenWAM generation gives the released client ({rows_source})")
    cfg["max_chunk_steps_source"] = rows_source
    request_timeout = settings["request_timeout"]
    review = cfg["review"]
    first = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0)
    # The released client's WebSocket bounds every OpenWAM request at request_timeout in both conditions; a first call
    # allowed longer would only outlast the request it waits on.
    if first > request_timeout:
        raise CompileError(f"review: call_seconds + first_call_extra_seconds = {first:g} s exceeds the released "
                           f"RoboCasa GR1 client's request_timeout {request_timeout:g} ({CLIENT_DIR}/policy_config.yml), "
                           "which bounds each OpenWAM request")
    if cfg["decision_seconds"] > request_timeout:
        raise CompileError(f"review: decision_seconds {cfg['decision_seconds']:g} exceeds the released client's "
                           f"request_timeout {request_timeout:g}")
    check_first_decision("review", cfg)
    return cfg


def emit(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """RoboCasa GR1 through OpenWAM's pinned single_eval.py loop (the campaign.v3 schema oeh_eval.robocasa_gr1 loads)."""
    block, spec = ctx.block, ctx.spec
    pins = checked_pins(ctx)
    if set(pins) != PINS:
        raise CompileError(f"robocasa_gr1 pins must name {sorted(PINS)}")
    if pins["robocasa_gr1"]["head"] != PINNED_ROBOCASA_GR1_COMMIT:
        raise CompileError(f"robocasa_gr1 must be pinned at {PINNED_ROBOCASA_GR1_COMMIT}, the commit the adapter, its "
                           "prompt set and its workspace derivation were written against")
    root, openwam = Path(block["root"]).expanduser().resolve(), Path(block["openwam_root"]).expanduser().resolve()
    if Path(pins["robocasa_gr1"]["root"]).resolve() != root:
        raise CompileError(f"benchmarks.{ctx.benchmark}.root {root} is not the recorded robocasa_gr1 checkout "
                           f"{pins['robocasa_gr1']['root']}")
    live = subprocess.run(["git", "-C", str(openwam), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    task = case.get("task")
    if task not in TASKS or case.get("env_id") != env_id(task) or type(case.get("seed")) is not int or \
            case["seed"] < 0 or case.get("num_episodes") != 1:
        raise CompileError("the panel case must name one of the 24 tabletop tasks, its gr1_unified env id, a "
                           "nonnegative seed and num_episodes 1")
    knobs = case_settings(ctx, case)
    pinned = _policy_config(ctx, openwam)
    step_limit, step_source = _step_limit(ctx, pinned, case, knobs)
    loop = loop_settings(pinned)
    if {key: loop[key] for key in LOOP_PROTOCOL} != LOOP_PROTOCOL:
        raise CompileError(f"{CLIENT_DIR}/policy_config.yml no longer runs {LOOP_PROTOCOL}")
    _official_sources(ctx, [openwam / CLIENT_DIR / name for name in ("single_eval.py", f"{INTERFACE}.py",
                                                                     "single_eval.sh")] +
                      [root / "robocasa/utils/gym_utils/gymnasium_groot.py",
                       root / "robocasa/utils/gym_utils/gymnasium_basic.py",
                       openwam / "openwam/dataloader/utils/gr1_kinematics.py"])
    settings = {"task": task, "env_id": case["env_id"], "source_commit": pins["robocasa_gr1"]["head"],
                "native_step_limit": step_limit, "num_episodes": 1,
                # The checkout as the pod left it: the asset download writes beside tracked files (the lock and every
                # attempt's shared freeze re-check this digest).
                "tracked_diff_sha256": pins["robocasa_gr1"]["diff_sha256"], "client_prefix": []}
    if pins["robocasa_gr1"]["dirty"]:
        settings["tracked_diff_files"] = list(pins["robocasa_gr1"]["dirty"])
    assets = _assets(ctx, root)
    observed, directory, weights, model_id, label = _checkpoint(ctx)
    model = {"model_id": model_id, "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    launch_environment = campaign_launch_environment(ctx)  # requires the recorded codex_home, the gate's OEH_CODEX_HOME
    budgets = {"max_chunk_steps": 1, "wall_seconds": spec["defaults"]["wall_seconds"],
               "server_ready_seconds": block["server_ready_seconds"]}
    compute = compute_identity(ctx)
    emitted = Emitted({}, task, [case["seed"]], {}, pins=pins)
    if pins["robocasa_gr1"]["dirty"]:
        emitted.warnings.append(f"the RoboCasa GR1 checkout differs from {PINNED_ROBOCASA_GR1_COMMIT} in tracked "
                                f"files {pins['robocasa_gr1']['dirty']}; the campaign runs it as recorded")
    conditions = {}
    for role in declared_roles(spec):
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(openwam / CLIENT_DIR),
                  "env": block["policy_env"], "checkpoint_name": label,
                  "checkpoint_dir": str(directory), "eval_env": block["sim_env"]}
        if oeh:
            policy["endpoint"] = block["endpoint"]
            entry_model = {**review_model_entry(ctx, model, role), "teacher_inputs": list(TEACHER_INPUTS)}
        else:
            entry_model = dict(model)
        entry = {"display_name": condition["display_name"], "policy": policy, "model": entry_model,
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            frozen = freeze_policy(ctx, case["case_id"], "review", "robocasa_gr1",
                                   _review_policy(ctx, case, root, openwam, pinned, observed, directory, weights,
                                                  model_id, step_limit, step_source))
            emitted.policy_configs[role] = frozen
            # The loader matches configuration_ref against the frozen file's own sha256.
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
        conditions[condition["id"]] = entry
    if "first_decision_seconds" in knobs:
        emitted.warnings.append(f"{knob_source(ctx, case, 'first_decision_seconds')} is ignored: a review call is "
                                "bounded by review.call_seconds and first_call_extra_seconds")
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": "robocasa_gr1", "split": spec["defaults"]["split"],
                      "benchmark_root": str(root), "openwam_root": str(openwam), "seeds": [case["seed"]],
                      "benchmark_settings": settings, "assets": assets,
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": launch_environment}
    return emitted


def spec_check(spec: Mapping[str, Any], block: Mapping[str, Any], declared: list[str], name: str) -> None:
    """A RoboCasa GR1 block's conditions, checked before any case is compiled: GR1 runs direct and oeh_review
    (oeh_policy.robocasa_gr1_review) from its review template, and its embodiment is the GR1 EEF33 profile. The review
    settings only RoboDojo implements (the guard, the on_stall schedule, the brain channel) are refused by the policy
    contract's own rule (oeh_policy.contracts.check_review_benchmark) when oeh_policy is importable; else the freeze
    refuses them."""
    if set(declared) - set(ROLES):
        raise CompileError(f"benchmarks.{name}: RoboCasa GR1 runs {list(ROLES)} only, not "
                           f"{sorted(set(declared) - set(ROLES))}")
    if block.get("embodiment") != EMBODIMENT:
        raise CompileError(f"benchmarks.{name}.embodiment must be {EMBODIMENT}")
    if "oeh_review" in declared:
        if "review" not in (block.get("templates") or {}):
            raise CompileError(f"benchmarks.{name}.templates names no review template for the oeh_review condition")
        try:
            from oeh_policy.contracts import check_review_benchmark
        except ImportError:
            return
        try:
            check_review_benchmark("robocasa_gr1", spec["review"])
        except ValueError as exc:
            raise CompileError(f"benchmarks.{name}: {exc}") from None


def freeze(template: Path, output: Path, python: Path) -> dict[str, Any]:
    """`oeh_policy.robocasa_gr1_freeze`, in this process when oeh_policy is importable, else in the policy env."""
    try:
        from oeh_policy.robocasa_gr1_freeze import freeze as freeze_config
    except ImportError:
        from .matrix_emit import freeze_subprocess
        freeze_subprocess([str(python), "-m", "oeh_policy.robocasa_gr1_freeze", str(template), str(output)])
        return {}
    freeze_config(template, output)
    return {}
