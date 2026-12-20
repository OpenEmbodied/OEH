"""VLABench's matrix emitter: one frozen panel case -> the campaign.v3 config ``oeh_eval.vlabench`` loads, and the
frozen review config its oeh_review condition names.

The compile part of VLABench's ``bench.adapter`` Provider (``oeh_eval.vlabench_provider``, the row ``bench.vlabench``):
the compiler reaches it through that row (``matrix_emit.emitter_for`` / ``freezer_for``), never by importing it, and it
imports from ``oeh_eval.matrix_emit`` only names of ``EMIT_KIT``. Moved unchanged out of the compiler (B6), where it was
the "VLABench (review mode only)" section with four table entries: ``emit_vlabench``, its readers
(``_vlabench_step_limit``, ``_vlabench_episode``, ``_vlabench_assets``, ``vlabench_request_timeout``,
``_vlabench_weights``, ``_vlabench_policy``), the policy freezer (``freeze_vlabench``, formerly ``_freeze_vlabench``),
the teacher inputs (``TEACHER_INPUTS``, formerly ``VLABENCH_TEACHER_INPUTS``) and the client's launch variables
(``CLIENT_SETS``, formerly ``VLABENCH_CLIENT_SETS``); the block's required keys are the row module's ``REQUIRED``.

As every emitter, it types nothing by hand: the task's step limit comes from the pinned VLABench task config, the frozen
episode from the pinned track file the panel was drawn from, the client's request bound from the pinned
``policy_config.yml``, OpenWAM's chunk length from its deploy config and the checkpoint's own ``config.yaml``, the
weights file from the download the pod observed, every other identity from the pod state; every file read is hashed
into the lock.

VLABench runs two conditions: OpenWAM's released client in the pinned loop (``direct``) and the same client reviewed
through OEH (``oeh_review``, ``oeh_policy.vlabench_review``). The hybrid primitives are not ported to it, so a spec
declaring another role is refused; that check, and the review template's, run per case at the top of ``emit_vlabench``,
as they did in the compiler.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from .matrix_emit import (CompileError, EmitContext, Emitted, campaign_launch_environment, case_settings,
                          check_first_decision, checked_pins, compute_identity, condition_comparisons, declared_roles,
                          freeze_policy, freeze_subprocess, openwam_chunk_rows, pinned_yaml, review_model_entry,
                          spec_decision_seconds)


def freeze_vlabench(template: Path, output: Path, python: Path) -> dict[str, Any]:
    try:
        from oeh_policy.vlabench_freeze import freeze
    except ImportError:
        freeze_subprocess([str(python), "-m", "oeh_policy.vlabench_freeze", str(template), str(output)])
        return {}
    freeze(template, output)
    return {}


# What VLABench's review teacher is shown (oeh_policy.vlabench_review): the three views the released client sends
# OpenWAM, the measured pose with the commanded and the measured opening, and the packet fields every review benchmark
# shares.
TEACHER_INPUTS = ["forward", "wrist", "right", "ee_state", "gripper_command_ledger", "gripper_measured_opening",
                  "episode_start_ee_state", "task_instruction", "task_context", "native_step", "openwam_candidate",
                  "previous_decision_record"]
# The variables the VLABench adapter launches every condition's client with (oeh_eval.vlabench VLABenchScenario.launch).
CLIENT_SETS = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONHASHSEED": "0"}


def _vlabench_step_limit(ctx: EmitContext, package: Path, case: Mapping[str, Any],
                         knobs: Mapping[str, Any]) -> tuple[int, str]:
    """The Evaluator's max_episode_length for the case's task, read as evaluation/evaluator/base.py:72-75 reads it
    (configs/task_config.json under the task's series, 200 when the series sets none); the panel and a case knob
    must agree."""
    from .vlabench import name2config
    from .vlabench_client import step_limit
    task = case["task_name"]
    configs = json.loads(ctx.state.read(package / "configs/task_config.json"))
    ctx.state.read(package / "configs/__init__.py")  # hashed into the lock's sources
    mapping = name2config(package / "configs/__init__.py")
    limit = step_limit(configs, mapping, task)
    series = next((key for key, value in mapping.items()
                   if (isinstance(value, list) and task in value) or value == task), task)
    set_by_series = bool((configs.get(series) or {}).get("evaluation", {}).get("max_episode_length"))
    source = (f"VLABench {ctx.state.head('vlabench')[:7]} configs/task_config.json {series} "
              f"evaluation.max_episode_length: {limit}" if set_by_series else
              f"VLABench {ctx.state.head('vlabench')[:7]} evaluation/evaluator/base.py:72 default {limit} "
              f"(configs/task_config.json {series} sets no evaluation.max_episode_length)")
    for label, value in (("the panel's native_step_limit", case["native_step_limit"]),
                         ("case_overrides native_step_limit", knobs.get("native_step_limit", limit))):
        if value != limit:
            raise CompileError(f"{label} {value} differs from the pinned step limit: {source}")
    return limit, source


def _vlabench_episode(ctx: EmitContext, package: Path, case: Mapping[str, Any]) -> dict[str, Any]:
    """The case's frozen track episode, read from the pinned track file the panel was drawn from."""
    from .vlabench import TRACKS
    from .vlabench_client import ALLOWED_RANDOMNESS, episode_sha256, randomness_keys
    track, task, episode = case["track"], case["task_name"], case["episode"]
    if track not in TRACKS:
        raise CompileError(f"VLABench track {track!r} ships no frozen episodes; expected one of {list(TRACKS)}")
    path = package / "configs/evaluation/tracks" / f"{track}.json"
    episodes = json.loads(ctx.state.read(path)).get(task)
    digest = ctx.state.sources[str(path.resolve())]
    if digest != case["track_sha256"]:
        raise CompileError(f"{path} (sha256 {digest}) is not the track file the panel was drawn from "
                           f"({case['track_sha256']})")
    if not isinstance(episodes, list) or len(episodes) != case["track_episodes"]:
        raise CompileError(f"{path.name} lists {len(episodes or [])} episodes of {task}, the panel "
                           f"{case['track_episodes']}")
    if type(episode) is not int or not 0 <= episode < len(episodes):
        raise CompileError(f"{path.name} has no episode {episode!r} of {task}")
    if episode_sha256(episodes[episode]) != case["episode_config_sha256"]:
        raise CompileError(f"{path.name} {task}[{episode}] differs from the panel's episode_config_sha256")
    unknown = randomness_keys(episodes[episode]) - ALLOWED_RANDOMNESS
    if unknown:
        raise CompileError(f"{path.name} {task}[{episode}] asks for randomness {sorted(unknown)}, which no seed of "
                           "OEH's reaches (oeh_eval.vlabench_client.ALLOWED_RANDOMNESS)")
    return {"track_episodes": len(episodes), "track_sha256": digest,
            "episode_config_sha256": case["episode_config_sha256"]}


def _vlabench_assets(ctx: EmitContext, package: Path) -> dict[str, str]:
    """The asset-tree fingerprint (ops/fingerprint_assets.py) of the checkout's VLABench/assets, by its sha256: the
    tracked files and what scripts/download_assets.py extracted there (ops/pod/40_vlabench.sh)."""
    path = Path(ctx.block["asset_fingerprint"]).expanduser().resolve()
    rows = ctx.state.json(path)
    expected = str((package / "assets").resolve())
    if not isinstance(rows, list) or not any(isinstance(row, Mapping) and row.get("root") == expected and
                                             row.get("tree_sha256") and row.get("files") for row in rows):
        raise CompileError(f"{path} fingerprints no {expected}; run ops/fingerprint_assets.py {path} {expected}")
    return {str(path): ctx.state.sources[str(path)]}


def vlabench_request_timeout(ctx: EmitContext, openwam: Path) -> tuple[float, str]:
    """The time the released VLABench client gives one OpenWAM request: single_eval.py builds OpenWAMVLABenchPolicy
    with ``request_timeout=int(cfg.get("request_timeout", <default>))`` from the pinned policy_config.yml (the
    campaign passes no request timeout on the command line)."""
    folder = openwam / "benchmarks/vlabench"
    found = re.findall(r'request_timeout=int\(cfg\.get\("request_timeout", (\d+)\)\)',
                       ctx.state.read(folder / "single_eval.py").decode())
    if len(found) != 1:
        raise CompileError(f"{folder / 'single_eval.py'}: expected one request_timeout=int(cfg.get(...)) call, found "
                           f"{len(found)}; the released client's request timeout is unknown")
    value = pinned_yaml(ctx, folder / "policy_config.yml").get("request_timeout", int(found[0]))
    return float(int(value)), (f"benchmarks/vlabench/policy_config.yml request_timeout {value} through "
                               f"single_eval.py (default {found[0]})")


def _vlabench_weights(ctx: EmitContext, observed: Mapping[str, Any]) -> tuple[Path, str]:
    """The checkpoint directory and its one weights file: the spec's `file`, else the one checkpoint_step_*.safetensors
    the observed download lists (the released VLABench checkpoint's file name is read from the pod's record)."""
    spec = ctx.block["checkpoint"]
    directory = Path(spec["dir"]).expanduser().resolve()
    listed = sorted(name for name in observed.get("files_sha256") or {}
                    if re.fullmatch(r"checkpoint_step_\d+\.safetensors", name))
    weights = spec.get("file") or (listed[0] if len(listed) == 1 else None)
    if weights is None or weights not in listed or \
            sorted(item.name for item in directory.glob("checkpoint_step_*.safetensors")) != [weights]:
        raise CompileError(f"{directory} must hold exactly one checkpoint_step_*.safetensors"
                           f"{f', {weights},' if weights else ''} listed in {spec['name']}.observed.json "
                           f"(listed: {listed})")
    return directory, weights


def _vlabench_policy(ctx: EmitContext, case: Mapping[str, Any], root: Path, openwam: Path,
                     observed: Mapping[str, Any], weights: str, step_limit: int, step_source: str,
                     request_timeout: float, timeout_source: str) -> dict[str, Any]:
    """The repository's review template, filled with the case, the pod identities and the spec's review block."""
    block, spec = ctx.block, ctx.spec
    checkpoint = Path(block["checkpoint"]["dir"]).expanduser().resolve()
    client = openwam / "benchmarks/vlabench"
    cfg = dict(ctx.state.json(block["templates"]["review"]))
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]),
               model_id=block["checkpoint"]["model_id"], embodiment=block["embodiment"],
               native_step_limit=step_limit, native_step_limit_source=step_source,
               wall_seconds=spec["defaults"]["wall_seconds"], decision_seconds=spec_decision_seconds(ctx))
    cfg["vlabench"] = {**cfg["vlabench"], "root": str(root), "openwam_root": str(openwam),
                       "official_client_path": str(client / "openwam2vlabench_interface.py"),
                       "single_eval_path": str(client / "single_eval.py"),
                       "checkpoint_file": str(checkpoint / weights),
                       "normalization_file": str(checkpoint / "normalization_stats.npy"),
                       "expected_checkpoint_sha256": observed["files_sha256"][weights],
                       "expected_normalization_sha256": observed["normalization_sha256"],
                       "track": case["track"], "task_name": case["task_name"], "episode": case["episode"]}
    # As RoboTwin's review condition: the spec's review block, the case's task and the benchmark's control rate. The
    # teacher's key stays in the file the block names.
    cfg["review"] = {**json.loads(json.dumps(spec["review"])), "task": case["task_name"],
                     "control_hz": block["control_hz"], "task_source": f"task panel case {case['case_id']}"}
    if block.get("control_hz_source"):
        cfg["review_control_hz_source"] = (f"oeh_policy.vlabench.CONTROL_HZ = 10, which the VLABench contract "
                                           f"requires: {block['control_hz_source']}")
    # The candidate is one whole OpenWAM chunk read row by row through the released client
    # (oeh_policy.vlabench.OpenWAMBackend.review_chunk): max_chunk_steps must be exactly the chunk the server generates.
    rows, rows_source = openwam_chunk_rows(ctx, openwam, observed)
    if cfg["max_chunk_steps"] != rows:
        raise CompileError(f"review: the template's max_chunk_steps {cfg['max_chunk_steps']} is not the {rows} rows "
                           f"one OpenWAM generation gives the released client ({rows_source})")
    cfg["max_chunk_steps_source"] = rows_source
    review = cfg["review"]
    first = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0)
    # The released client's WebSocket bounds every OpenWAM request at request_timeout in both conditions; a first call
    # allowed longer would only outlast the request it waits on (RoboTwin's rule).
    if first > request_timeout:
        raise CompileError(f"review: call_seconds + first_call_extra_seconds = {first:g} s exceeds the released "
                           f"VLABench client's request_timeout {request_timeout:g} ({timeout_source}), which bounds "
                           "each OpenWAM request")
    if cfg["decision_seconds"] > request_timeout:
        raise CompileError(f"review: decision_seconds {cfg['decision_seconds']:g} exceeds the released VLABench "
                           f"client's request_timeout {request_timeout:g} ({timeout_source})")
    check_first_decision("review", cfg)
    return cfg


def emit_vlabench(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    """VLABench through OpenWAM's pinned benchmarks/vlabench/single_eval.py (the campaign.v3 schema oeh_eval.vlabench
    loads): direct and OEH review mode only."""
    block, spec = ctx.block, ctx.spec
    declared = declared_roles(spec)
    if set(declared) - {"direct", "oeh_review"}:
        raise CompileError(f"VLABench runs the direct and oeh_review conditions only (OEH review mode; the hybrid "
                           f"primitives are not ported to it), not {sorted(set(declared) - {'direct', 'oeh_review'})}")
    if "oeh_review" in declared and "review" not in (block.get("templates") or {}):
        raise CompileError("benchmarks.vlabench.templates names no review template for the oeh_review condition")
    pins = checked_pins(ctx)
    if set(pins) != {"vlabench", "xpolicylab"}:
        raise CompileError("vlabench pins must name vlabench and xpolicylab")
    root, openwam = Path(block["root"]).expanduser().resolve(), Path(block["openwam_root"]).expanduser().resolve()
    if root != Path(pins["vlabench"]["root"]).expanduser().resolve():
        raise CompileError(f"benchmarks.vlabench.root {root} is not the VLABench checkout oeh-identity.json records "
                           f"({pins['vlabench']['root']})")
    live = subprocess.run(["git", "-C", str(openwam), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    if live != pins["xpolicylab"]["head"]:
        raise CompileError(f"OpenWAM root {openwam} is at {live or 'no git head'}, not XPolicyLab "
                           f"{pins['xpolicylab']['head']}")
    if case.get("n_episodes", 1) != 1:
        raise CompileError("a VLABench panel case is one native episode (n_episodes 1)")
    knobs = case_settings(ctx, case)
    if "first_decision_seconds" in knobs:
        raise CompileError("VLABench review mode bounds its first call with review.first_call_extra_seconds, not "
                           "first_decision_seconds")
    package = root / "VLABench"
    step_limit, step_source = _vlabench_step_limit(ctx, package, case, knobs)
    episode = _vlabench_episode(ctx, package, case)
    client = openwam / "benchmarks/vlabench"
    for path in (package / "evaluation/evaluator/base.py", package / "envs/__init__.py", package / "envs/dm_env.py",
                 package / "tasks/dm_task.py", client / "single_eval.py", client / "openwam2vlabench_interface.py"):
        ctx.state.read(path)  # the official loop's files, hashed into the lock's sources
    settings = {"track": case["track"], "task_name": case["task_name"], "episode": case["episode"],
                "source_commit": pins["vlabench"]["head"], "native_step_limit": step_limit,
                "native_step_limit_source": step_source, **episode, "n_episodes": 1, "client_prefix": []}
    assets = _vlabench_assets(ctx, package)
    request_timeout, timeout_source = vlabench_request_timeout(ctx, openwam)
    observed = ctx.state.checkpoint(block["checkpoint"])
    checkpoint, weights = _vlabench_weights(ctx, observed)
    model = {"model_id": block["checkpoint"]["model_id"], "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    launch_environment = campaign_launch_environment(ctx, CLIENT_SETS)
    budgets = {"max_chunk_steps": 1, "wall_seconds": spec["defaults"]["wall_seconds"],
               "server_ready_seconds": block["server_ready_seconds"]}
    compute = compute_identity(ctx)
    emitted = Emitted({}, case["task_name"], [case["episode"]], {}, pins=pins)
    conditions = {}
    for role in declared:
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct", "dir": str(client), "env": block["policy_env"],
                  "checkpoint_name": block["checkpoint"]["label"], "checkpoint_dir": str(checkpoint),
                  "eval_env": block["sim_env"]}
        if oeh:
            policy["endpoint"] = block["endpoint"]
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": ({**review_model_entry(ctx, model, role), "teacher_inputs": list(TEACHER_INPUTS)}
                           if oeh else dict(model)),
                 "inputs": {**json.loads(json.dumps(block["inputs"])), "embodiment": block["embodiment"]},
                 "budgets": dict(budgets), "compute": dict(compute), "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            frozen = freeze_policy(ctx, case["case_id"], "review", "vlabench",
                                   _vlabench_policy(ctx, case, root, openwam, observed, weights, step_limit,
                                                    step_source, request_timeout, timeout_source))
            emitted.policy_configs[role] = frozen
            # The loader matches configuration_ref against the frozen file's own sha256.
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {"schema": "oeh.eval.campaign.v3", "adapter": "vlabench", "split": spec["defaults"]["split"],
                      "benchmark_root": str(root), "openwam_root": str(openwam), "seeds": [case["episode"]],
                      "benchmark_settings": settings, "assets": assets,
                      "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256,
                                     "case_id": case["case_id"]},
                      "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
                      "launch_environment": launch_environment}
    return emitted
