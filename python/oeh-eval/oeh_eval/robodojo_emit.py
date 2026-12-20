"""RoboDojo's matrix emitter: one frozen panel case -> the campaign.v2 config ``oeh_eval.robodojo`` loads, and the frozen
OEH policy configs its OEH conditions name.

The compile part of RoboDojo's ``bench.adapter`` Provider (``oeh_eval.robodojo_provider``, the row ``bench.robodojo``):
the compiler reaches it through that row (``matrix_emit.emitter_for`` / ``freezer_for``), never by importing it, and it
imports from ``oeh_eval.matrix_emit`` only names of ``EMIT_KIT``. Moved out of the compiler (B8), where it was the
"RoboDojo (final)" section with four table entries (``EMITTERS``, ``FREEZERS`` as the ``openwam`` schema, ``REQUIRED``,
``OPTIONAL``) and a module-level import of ``oeh_eval.robodojo``: ``emit_robodojo`` and its readers
(``_openwam_reference``, ``robodojo_openwam_launch``, ``_openwam_block``, ``_backend_model``,
``_backend_launch_environment``, ``_robodojo_policy``, ``robodojo_request_timeout``, ``_step_limit``,
``step_limit_override``) with their constants (``BACKEND_KEYS``, ``STEP_LIMIT_LABEL``, ``DEFAULT_OBSERVATION_EVIDENCE``),
and the compiler's private helpers only this section used (``_fmt``, ``_existing``, ``_official_sources``,
``check_providers``). The three names of the section other emitters use (``CLIENT_MARGIN_SECONDS``,
``check_first_decision``, ``model_call_seconds``) stay in the compiler's kit. The policy freezer is ``freeze_robodojo``,
formerly the compiler's ``_freeze_openwam``, with the hash check ``freeze_policy`` made for that freezer alone; the
block's required and optional keys are the row module's ``REQUIRED`` and ``block_keys``. Every line but the freezer and
the schema name the freeze is asked for (``BENCHMARK``, formerly ``"openwam"``) is the section's, unchanged.

As every emitter, it types nothing by hand: the pinned RoboDojo and XPolicyLab checkouts, the task file's step limit,
the official client's request bound, the asset manifest, the observed checkpoint download and every other identity come
from the pod state; every file read is hashed into the lock.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

from .direct_bridge import RETENTION_READ, parse_retention
from .install import REQUEST_TIMEOUT_S
from .matrix_emit import (CLIENT_MARGIN_SECONDS, ESCALATION_FIELDS, FROZEN_NAMES, MODES, TEACHER_ROLES, CompileError,
                          EmitContext, Emitted, campaign_launch_environment, case_settings, check_first_decision,
                          checked_pins, compute_identity, condition_comparisons, declared_roles, freeze_policy,
                          freeze_subprocess, hybrid_model_entry, knob_source, model_call_seconds, review_model_entry,
                          spec_decision_seconds)
from .record import sha_file, validate_record
from .robodojo import LAYOUT_SELECTION_METHOD, LAYOUT_SELECTION_SOURCES, env_config_name, official_layout_files
from .runtime_config import SCHEMA as RUNTIME_SCHEMA, TRANSPORT_KEYS

# The policy schema RoboDojo's OEH configs are frozen as: the row's own name, so matrix_emit.freezer_for asks the row.
BENCHMARK = "robodojo"


def _fmt(template: str, values: Mapping[str, Any]) -> str:
    try:
        return template.format(**values)
    except KeyError as exc:
        raise CompileError(f"unknown field {exc} in {template!r}") from None


def _existing(path: Path | str, what: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise CompileError(f"{what} not found: {path}")
    return path


def _official_sources(ctx: EmitContext, paths: list[Path], adapter_dirs: list[Path]) -> None:
    """Hash the official runner files and every file of the adapter directories into the lock's sources."""
    for path in paths:
        ctx.state.read(_existing(path, "official source"))
    for directory in adapter_dirs:
        files = sorted(item for item in _existing(directory, "adapter directory").iterdir()
                       if item.is_file() and not item.is_symlink())
        if not files:
            raise CompileError(f"adapter directory {directory} holds no files")
        for item in files:
            ctx.state.read(item)


def check_providers(ctx: EmitContext) -> str:
    """The provider declaration the hybrid config hashes must freeze the spec's reasoning effort."""
    brain = ctx.spec["brain"]
    try:
        import yaml
    except ImportError as exc:
        raise CompileError("PyYAML is required to check the provider declaration: pip install "
                           "'oeh-eval[matrix]'") from exc
    declared = (yaml.safe_load(ctx.state.read(brain["providers"])) or {}).get("providers") or {}
    entry = declared.get(brain["provider"])
    if not isinstance(entry, Mapping) or entry.get("api_mode") != "codex_exec":
        raise CompileError(f"{brain['providers']} declares no codex_exec provider {brain['provider']!r}")
    if entry.get("reasoning_effort") != brain["reasoning_effort"]:
        raise CompileError(f"{brain['providers']} freezes reasoning_effort {entry.get('reasoning_effort')!r}, "
                           f"the spec {brain['reasoning_effort']!r}")
    return str(Path(brain["providers"]).expanduser().resolve())


def freeze_robodojo(template: Path, output: Path, python: Path) -> dict[str, Any]:
    """The freezer of RoboDojo's OEH policy configs, oeh-policy's own schema: `oeh_policy.cli freeze` in this process,
    else through the policy env's interpreter (the compiler's `_freeze_openwam`, its "openwam" freezer, until B8). The
    frozen file must be the file the freeze reports: the check matrix_emit.freeze_policy made for that freezer alone,
    with the same refusal. A missing frozen file is left to freeze_policy, which reads it next, as before."""
    try:
        from oeh_policy.cli import freeze
    except ImportError:
        result = freeze_subprocess([str(python), "-m", "oeh_policy.cli", "freeze", str(template), str(output)])
    else:
        result = freeze(template, output)
    if result.get("configuration_sha256") is not None and Path(output).is_file() and \
            result["configuration_sha256"] != sha_file(output):
        raise CompileError(f"{output}: frozen file hash differs from the reported configuration hash")
    return result


def _openwam_reference(ctx: EmitContext) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optional: the constructor arguments a direct attempt on this pod reported to the official OpenWAM Model,
    used as the frozen defaults instead of the template's (the launcher's own model_cfg still wins at run time)."""
    source = ctx.reference or (Path(ctx.block["openwam_reference"]) if ctx.block.get("openwam_reference") else None)
    if source is None:
        raise CompileError("no OpenWAM reference given (openwam_reference or --openwam-reference robodojo=<dir>)")
    source = _existing(Path(source).expanduser().resolve(), "OpenWAM reference")
    note: dict[str, Any] = {"path": str(source)}
    if source.is_dir():
        try:
            record = validate_record(source)
        except (OSError, ValueError, KeyError) as exc:
            raise CompileError(f"{source}: not an intact sealed attempt ({type(exc).__name__}: {exc})") from exc
        if record["manifest"]["condition"]["policy"]["kind"] == "oeh":
            raise CompileError(f"{source}: the OpenWAM reference must come from a direct (official loop) attempt")
        if "runtime_config_policy" not in record["seal"]["attachments"]:
            raise CompileError(f"{source}: the sealed attempt has no reported OpenWAM arguments")
        note.update(attempt_id=record["manifest"]["attempt_id"], sealed_status=record["seal"]["status"])
        source = source / "evidence/runtime_config_policy"
    data = ctx.state.json(source)
    if data.get("schema") != RUNTIME_SCHEMA or data.get("entry") != "openwam_model" or \
            not isinstance(data.get("constructor_args"), dict):
        raise CompileError(f"{source}: not an effective OpenWAM runtime-config report")
    note["sha256"] = ctx.state.sources[str(source.resolve())]
    return data["constructor_args"], note


def robodojo_openwam_launch(block: Mapping[str, Any]) -> dict[str, str]:
    """What RoboDojoConfig.openwam_launch hands every condition's launcher (compile re-checks the loaded config)."""
    root = Path(block["xpolicylab_root"]).expanduser().resolve() / "policy/OpenWAM/OpenWAM"
    return {"OPENWAM_ROOT": str(root), "OPENWAM_DEPLOY_CONFIG": str(root / "configs/deploy.yaml")}


def _openwam_block(ctx: EmitContext, case: Mapping[str, Any], template: Mapping[str, Any],
                   reference: Mapping[str, Any] | None, checkpoint_dir: Path, warnings: list[str]) -> dict[str, Any]:
    """The frozen `openwam` defaults. At run time the OEH Model hands OpenWAM the launcher's own model_cfg with
    these as defaults (oeh_policy.model.official_arguments), and both entry points report what OpenWAM got."""
    if reference is None:
        block = dict(template)
    else:
        block = {key: value for key, value in reference.items() if key not in TRANSPORT_KEYS}
        if Path(str(block.get("ckpt_dir"))).expanduser().resolve() != checkpoint_dir:
            raise CompileError(f"OpenWAM reference ckpt_dir {block.get('ckpt_dir')} is not {checkpoint_dir}")
    # Per-case keys the official launcher sets from the task and seed (its own values win at run time).
    block["task_name"] = case["runtime_task"]
    block["seed"] = str(case["eval_seed"]) if isinstance(block.get("seed"), str) else case["eval_seed"]
    for key, expected in (("env_cfg_type", ctx.block["env_cfg"]), ("action_type", ctx.block["action_type"])):
        if block.get(key) != expected:
            raise CompileError(f"OpenWAM {'reference' if reference else 'template'} {key} {block.get(key)!r} "
                               f"differs from the spec {expected!r}")
    block["ckpt_dir"] = str(checkpoint_dir)
    launch = robodojo_openwam_launch(ctx.block)
    for key, variable in (("openwam_root", "OPENWAM_ROOT"), ("openwam_deploy_config", "OPENWAM_DEPLOY_CONFIG")):
        if reference is not None and block.get(key) != launch[variable]:
            warnings.append(f"openwam.{key}: the reference attempt reported {block.get(key)!r}; the adapter "
                            f"launches every condition with {launch[variable]!r}, which the OEH config uses")
        block[key] = launch[variable]
    return block


BACKEND_KEYS = frozenset({"plugin", "url", "ckpt_dir", "replan", "model_id", "lossless", "task_id"})


def _backend_model(backend: Mapping[str, Any]) -> dict[str, Any]:
    """A model backend plugin's model entry: its checkpoint identity by oeh_policy.contracts' rule (the freeze and the
    plugin check the same two hashes)."""
    from oeh_policy.contracts import backend_checkpoint_identity
    if not isinstance(backend, Mapping) or not {"plugin", "url", "ckpt_dir"} <= set(backend) <= BACKEND_KEYS:
        raise CompileError(f"benchmarks.robodojo.backend needs plugin, url, ckpt_dir (optional replan, model_id), "
                           f"got {sorted(backend) if isinstance(backend, Mapping) else backend!r}")
    try:
        checkpoint, normalization = backend_checkpoint_identity(backend["ckpt_dir"])
    except (OSError, ValueError) as exc:
        raise CompileError(f"backend checkpoint: {exc}") from exc
    return {"model_id": backend.get("model_id") or f"{backend['plugin']} backend plugin",
            "checkpoint_sha256": checkpoint, "normalization_sha256": normalization,
            "backend_plugin": backend["plugin"], "backend_url": backend["url"],
            "backend_ckpt_dir": str(Path(backend["ckpt_dir"]).expanduser().resolve()),
            **({"backend_lossless": True} if backend.get("lossless") else {})}


def _backend_launch_environment(ctx: EmitContext, backend: Mapping[str, Any],
                                values: Mapping[str, str]) -> dict[str, str]:
    """The plugin package on the policy server's path, and each native step's head image forwarded to it."""
    values = dict(values)
    package = str(ctx.state.root("oeh") / "python" / f"oeh-backend-{backend['plugin']}")
    values["PYTHONPATH"] = package + (os.pathsep + values["PYTHONPATH"] if values.get("PYTHONPATH") else "")
    values["OEH_ACK_HEAD_FRAME"] = "1"
    return values


def _robodojo_policy(ctx: EmitContext, case: Mapping[str, Any], mode: str, reference: Mapping[str, Any] | None,
                     checkpoint_dir: Path, step_limit: int, step_source: str, knobs: Mapping[str, Any],
                     warnings: list[str], role: str | None = None) -> dict[str, Any]:
    template = ctx.state.json(ctx.block["templates"][mode])
    openwam = _openwam_block(ctx, case, template.get("openwam") or {}, reference, checkpoint_dir, warnings)
    xpl = Path(ctx.block["xpolicylab_root"])
    source = xpl / "policy/OpenWAM/OpenWAM"
    cfg = dict(template)
    cfg.update(repository=str(ctx.state.root("oeh")), kernel=str(ctx.state.kernel()),
               output=str(ctx.out / "policy-runtime" / ctx.benchmark / case["case_id"]),
               model_id=ctx.block["checkpoint"]["model_id"],
               identity_paths=[str(xpl / "policy/OpenWAM/model.py"), str(xpl / "policy/OpenWAM/deploy.py"),
                               str(source / "configs/deploy.yaml")],
               max_chunk_steps=ctx.block["max_chunk_steps"], native_step_limit=step_limit,
               native_step_limit_source=step_source, wall_seconds=ctx.spec["defaults"]["wall_seconds"],
               decision_seconds=spec_decision_seconds(ctx), openwam=openwam,
               openwam_source="template defaults; the launcher's own model_cfg is authoritative at run time" if
               reference is None else "constructor_args a direct attempt reported (runtime-config-policy.json), "
                                      "transport keys removed, task_name and seed set to this case")
    cfg["embodiment"] = ctx.block["embodiment"]  # required by oeh_policy.contracts.validate_config
    if ctx.block.get("backend"):
        # A model backend plugin instead of OpenWAM (oeh_policy.model.load_backend); the freeze takes its checkpoint.
        cfg["backend"] = {k: v for k, v in ctx.block["backend"].items() if k != "model_id"}
        cfg["model_id"] = _backend_model(ctx.block["backend"])["model_id"]
    if "first_decision_seconds" in knobs:
        cfg["first_decision_seconds"] = knobs["first_decision_seconds"]
        cfg["first_decision_seconds_source"] = knob_source(ctx, case, "first_decision_seconds")
    if mode == "review":
        cfg.pop("brain", None)
        cfg.pop("escalation", None)
        # A review call is bounded by review.call_seconds (+ first_call_extra_seconds on the first call); the
        # first-decision knob of the fast path does not apply, and decision_seconds bounds only the harness's own
        # hold and fallback proposals.
        cfg.pop("first_decision_seconds", None)
        cfg.pop("first_decision_seconds_source", None)
        # The spec's review block, the case's task (public task semantics for the teacher's task context) and the
        # benchmark's control rate. The teacher's key stays in the file the block names; never in a config.
        review = json.loads(json.dumps(ctx.spec["review"]))
        if review.get("profile") is not None:
            # review.profile general (oeh_policy.general.profile): the policy configuration carries no task name. The
            # case's task decides one thing, here on the evaluation side: which official detailed description
            # review.task_text holds when the simulator tree does not emit it itself (oeh_eval.general_shim).
            from .general_shim import resolve_task_text
            try:
                review["task_text"] = resolve_task_text(review.get("task_text"), case.get("task", case["runtime_task"]))
            except (KeyError, ValueError) as exc:
                raise CompileError(f"review.task_text for {case['case_id']}: {exc}") from None
            cfg["review"] = {**review, "control_hz": ctx.block["control_hz"]}
            # ... and no step limit: the task file's limit stays with the evaluation side (the condition's budgets, the
            # official loop), and the policy configuration gets the profile's one ceiling for every task.
            from oeh_policy.general.profile import policy_overrides
            cfg.update(policy_overrides())
        else:
            cfg["review"] = {**review, "task": case.get("task", case["runtime_task"]),
                             "control_hz": ctx.block["control_hz"]}
            cfg["review"]["task_source"] = f"task panel case {case['case_id']}"
        if role == "oeh_hybrid_v4":
            # The same teacher block, consulted only when OpenWAM stalls (the spec's hybrid_v4.on_stall).
            cfg["review"]["schedule"] = "on_stall"
            cfg["review"]["on_stall"] = json.loads(json.dumps(ctx.spec["hybrid_v4"]["on_stall"]))
    elif mode == "hybrid":
        brain = ctx.spec["brain"]
        cfg["brain"] = {"provider": brain["provider"], "model": brain["model"], "providers": brain["providers"],
                        "max_calls": brain["max_calls"], "max_tokens": brain["max_tokens"]}
        cfg["decision_seconds"] = brain["decision_seconds"]
        # The escalation block holds exactly the frozen fields; its provenance sits beside it.
        cfg["escalation"] = {"control_hz": ctx.block["control_hz"],
                             **{key: ctx.spec["escalation"][key] for key in ESCALATION_FIELDS}}
        cfg["escalation_source"] = {"control_hz": ctx.block.get("control_hz_source"),
                                    "thresholds": "matrix spec escalation block (plan section 1)"}
    else:
        cfg.pop("brain", None)
        cfg.pop("escalation", None)
        cfg.pop("review", None)
    longest = model_call_seconds(cfg)
    limit, limit_source = robodojo_request_timeout(ctx)
    if longest > limit - CLIENT_MARGIN_SECONDS:
        raise CompileError(f"{mode}: the OEH Model's first call may take {longest:g} s (decision_seconds "
                           f"{cfg['decision_seconds']:g}, first_decision_seconds "
                           f"{cfg.get('first_decision_seconds', cfg['decision_seconds']):g}), more than the "
                           f"{limit:g} s the official RoboDojo client allows one call ({limit_source}) minus "
                           f"{CLIENT_MARGIN_SECONDS:g} s (the client's timer starts first); the client would cut it "
                           f"and the attempt would end unjudged")
    check_first_decision(mode, cfg)
    return cfg


def robodojo_request_timeout(ctx: EmitContext) -> tuple[float, str]:
    """The time RoboDojo's official eval client gives one policy call, read from the pinned sources.

    RoboDojo builds XPolicyLab's WsModelClient itself (src/eval_client/eval_env.py). At ee67a14 that call passes no
    request_timeout_s, so XPolicyLab's PolicyEvalClientConfig default (120 s at fa431ec) applies whatever the
    policy's deploy.yml says: the 900 s the adapters write never took effect, and the slow-brain line lost 4 of 29
    hybrid attempts to the cut while this check compared against 900 s (ledger item CLIENT-TO).
    """
    root, xpl = Path(ctx.block["root"]), Path(ctx.block["xpolicylab_root"])
    env_path = root / "src/eval_client/eval_env.py"
    client_path = xpl / "client_server/ws/protocol/client.py"
    try:
        env_tree = ast.parse(ctx.state.read(env_path))
        client_tree = ast.parse(ctx.state.read(client_path))
    except SyntaxError as exc:
        raise CompileError(f"cannot read the official RoboDojo client's request timeout: {exc}") from exc
    calls = [node for node in ast.walk(env_tree) if isinstance(node, ast.Call)
             and getattr(node.func, "id", getattr(node.func, "attr", None)) == "WsModelClient"]
    if len(calls) != 1:
        raise CompileError(f"{env_path}: expected one WsModelClient(...) call, found {len(calls)}; the request "
                           "timeout of the official client is unknown")
    passed = {keyword.arg for keyword in calls[0].keywords}
    if None in passed:
        raise CompileError(f"{env_path}: WsModelClient(...) takes **kwargs; the request timeout of the official "
                           "client is unknown")
    if "request_timeout_s" in passed:
        return REQUEST_TIMEOUT_S, (f"{env_path.name} passes request_timeout_s; every adapter's deploy.yml sets "
                                   f"{REQUEST_TIMEOUT_S:g}")
    defaults = [node.value.value for node in ast.walk(client_tree) if isinstance(node, ast.AnnAssign)
                and getattr(node.target, "id", None) == "request_timeout_s" and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, (int, float))]
    if len(defaults) != 1:
        raise CompileError(f"{client_path}: expected one request_timeout_s default, found {len(defaults)}")
    return float(defaults[0]), (f"XPolicyLab client_server/ws/protocol/client.py default; RoboDojo "
                                f"src/eval_client/eval_env.py passes no request_timeout_s")


def _step_limit(ctx: EmitContext, values: Mapping[str, Any], override: int | None) -> tuple[int, str]:
    """The case's native step limit: the pinned task file's value, or the spec's case knob (they must agree)."""
    rule, found = ctx.block.get("step_limit"), None
    if rule:
        path = Path(_fmt(rule["file"], values))
        matches = re.findall(rule["pattern"], ctx.state.read(path).decode())
        try:
            relative = path.resolve().relative_to(Path(ctx.block["root"]).resolve())
        except ValueError:
            relative = path
        if len(matches) == 1:
            found = int(matches[0]), f"{ctx.benchmark} {ctx.state.head(ctx.benchmark)[:7]} {relative}: {matches[0]}"
        elif override is None:
            raise CompileError(f"{path}: expected one native step limit matching {rule['pattern']!r}, found "
                               f"{len(matches)}; set case_overrides.<case>.native_step_limit from the pinned source")
    if override is not None:
        if found and found[0] != override:
            raise CompileError(f"case_overrides native_step_limit {override} differs from {found[1]}")
        return override, "matrix spec case_overrides" + (f" (agrees with {found[1]})" if found else "")
    if found is None:
        raise CompileError("no native step limit: declare a step_limit rule or case_overrides.<case>.native_step_limit")
    return found


STEP_LIMIT_LABEL = "无行数上限"


def step_limit_override(block: Mapping[str, Any]) -> dict[str, int] | None:
    """The block's opt-in `step_limit_override` ({"steps": N, "safety_cap": C}), checked; None when absent.

    With it the official loop runs N native steps instead of the pinned task file's limit (user 2026-11-05: rows need
    no cap; N is a safety cap the spec gives). Success judging is unchanged: the same is_episode_end, thresholds and
    16-step cadence. Absent, nothing about the compiled case changes."""
    rule = block.get("step_limit_override")
    if rule is None:
        return None
    if not isinstance(rule, Mapping) or set(rule) != {"steps", "safety_cap"}:
        raise CompileError('step_limit_override must be {"steps": N, "safety_cap": C}')
    steps, cap = rule["steps"], rule["safety_cap"]
    if type(steps) is not int or type(cap) is not int or not 0 < steps <= cap:
        raise CompileError(f"step_limit_override steps {steps!r} must be a positive integer within safety_cap {cap!r}")
    return {"steps": steps, "safety_cap": cap}


def emit_robodojo(ctx: EmitContext, case: Mapping[str, Any]) -> Emitted:
    block, spec = ctx.block, ctx.spec
    pins = checked_pins(ctx)
    root, xpl = Path(block["root"]), Path(block["xpolicylab_root"])
    task, seed = case["runtime_task"], case["eval_seed"]
    values = {"root": str(root), "xpolicylab_root": str(xpl), "task": task, "env_cfg": block["env_cfg"]}
    manifest = Path(block["asset_manifest"])
    if not manifest.is_file():
        raise CompileError(f"RoboDojo asset manifest {manifest} not found; on the pod `python3 ops/pod/fill_pilot.py "
                           "prepare` writes it from the asset repo's LFS object list")
    assets = ctx.state.json(manifest)
    if assets.get("schema") != "oeh.eval.robodojo_assets.v1" or not assets.get("objects_sha256"):
        raise CompileError(f"{manifest}: not an oeh.eval.robodojo_assets.v1 manifest with objects")
    if block.get("assets_revision") and assets.get("revision") != block["assets_revision"]:
        raise CompileError(f"asset manifest revision {assets.get('revision')} is not {block['assets_revision']}")
    identity_files = [_fmt(item, values) for item in block["identity_files"]] + [str(manifest)]
    for path in identity_files:
        ctx.state.read(path)
    layout = root / case["layout"]["path"]
    if ctx.state.file_sha(layout) != case["layout"]["sha256"]:
        raise CompileError(f"panel layout {case['layout']['path']} differs from its frozen hash")
    roles = declared_roles(spec)
    oeh_roles = [role for role in roles if role != "direct"]
    adapters = [Path(block["policy_dirs"]["direct"])]
    if oeh_roles:  # a direct-only campaign depends on no OEH adapter
        adapters.append(Path(block["policy_dirs"]["oeh"]))
        source_policy = adapters[1].name.removeprefix("OEHEval")
        if source_policy != adapters[1].name:
            adapters.append(adapters[1].parent / source_policy)
    official = [root / "scripts/robodojo.sh", root / "src/eval_client/main.py",
                xpl / "policy/OpenWAM/deploy.py", xpl / "policy/OpenWAM/model.py"]
    selection = None
    if block.get("layout_selection") is None and case["layout_id"] != 0:
        # Without selection the official loop runs layout 0 of the seed directory; every arm would seal unjudged
        # ("native layout 0 differs from frozen panel layout N"; review 2026-09-28, P2-C).
        raise CompileError(f"{case['case_id']} is layout {case['layout_id']}: RoboDojo runs layout 0 unless the spec's "
                           "robodojo block sets layout_selection: robodojo_resume_manifest")
    if block.get("layout_selection") is not None:
        if block["layout_selection"] != LAYOUT_SELECTION_METHOD:
            raise CompileError(f"layout_selection must be {LAYOUT_SELECTION_METHOD!r}")
        config_name = env_config_name(Path(_existing(root / "env_cfg" / f"{block['env_cfg']}.yml", "env_cfg file")))
        files = official_layout_files(root, config_name, seed, task)
        if not 0 <= case["layout_id"] < len(files) or files[case["layout_id"]].resolve() != layout.resolve():
            raise CompileError(f"official layout id {case['layout_id']} of {task} in seed directory {seed} is not the "
                               f"panel's {case['layout']['path']}")
        official += [root / relative for relative in LAYOUT_SELECTION_SOURCES] + files
        selection = {"method": LAYOUT_SELECTION_METHOD, "layout_count": len(files)}
    _official_sources(ctx, official, adapters)
    # Which observation bytes each attempt keeps (direct_bridge.parse_retention). Default: the frames the model read,
    # the first and last observation, the head camera every 5th observation, every state array (measured on round
    # 2: ~87 % of the bytes were frames nobody read). `observation_evidence: {retention: all}` keeps every frame.
    try:
        retention = parse_retention(block.get("observation_evidence", DEFAULT_OBSERVATION_EVIDENCE))
    except ValueError as exc:
        raise CompileError(f"benchmarks.robodojo.observation_evidence: {exc}") from None
    knobs = case_settings(ctx, case)
    step_limit, step_source = _step_limit(ctx, values, knobs.get("native_step_limit"))
    override = step_limit_override(block)
    if override is not None:
        step_source = (f"step_limit_override {override['steps']} ({STEP_LIMIT_LABEL}, safety cap "
                       f"{override['safety_cap']}); task file: {step_source}")
        step_limit = override["steps"]
    observed = ctx.state.checkpoint(block["checkpoint"])
    checkpoint_dir = Path(block["checkpoint"]["dir"]).expanduser().resolve()
    compute = compute_identity(ctx)
    budgets = {"max_chunk_steps": block["max_chunk_steps"], "native_step_limit": step_limit, "eval_num": 1,
               "wall_seconds": spec["defaults"]["wall_seconds"]}
    if override is not None:
        budgets["step_limit_override"] = override["steps"]
    inputs = {"permitted_observations": list(block["inputs"]["permitted_observations"]),
              "action_type": block["action_type"], "action_limits": dict(block["inputs"]["action_limits"]),
              "embodiment": block["embodiment"]}
    model = {"model_id": block["checkpoint"]["model_id"], "checkpoint_sha256": observed["checkpoint_sha256"],
             "normalization_sha256": observed["normalization_sha256"]}
    backend = block.get("backend")
    if backend:
        model = _backend_model(backend)
    emitted = Emitted({}, task, [seed], {}, pins=pins)
    reference = None
    if ctx.reference or block.get("openwam_reference"):  # optional: compile never needs a prior attempt
        reference, note = _openwam_reference(ctx)
        emitted.warnings.append(f"OpenWAM defaults copied from {note.get('attempt_id') or note['path']}"
                                + (f" (sealed {note['sealed_status']})" if note.get("sealed_status") else ""))
        if note.get("sealed_status") not in (None, "completed"):
            emitted.warnings.append(f"the OpenWAM reference attempt sealed as {note['sealed_status']}")
    launch_environment = campaign_launch_environment(ctx, robodojo_openwam_launch(block))  # plugin host included
    if backend:
        launch_environment = _backend_launch_environment(ctx, backend, launch_environment)
    if "oeh_hybrid" in roles:
        check_providers(ctx)
    conditions = {}
    for role in roles:
        condition = ctx.condition(role)
        oeh = role != "direct"
        policy = {"kind": "oeh" if oeh else "openwam_direct",
                  "dir": block["policy_dirs"]["oeh" if oeh else "direct"], "env": block["policy_env"],
                  "checkpoint_name": block["checkpoint"]["label"], "checkpoint_dir": str(checkpoint_dir),
                  "eval_env": block["sim_env"]}
        if oeh:
            policy["endpoint"] = block["oeh_endpoint"]
        entry = {"display_name": condition["display_name"], "policy": policy,
                 "model": (hybrid_model_entry(ctx, model) if role == "oeh_hybrid" else
                           review_model_entry(ctx, model, role) if role in TEACHER_ROLES else dict(model)),
                 "inputs": json.loads(json.dumps(inputs)), "budgets": dict(budgets), "compute": dict(compute),
                 "configuration": {},
                 "evidence_requirements": list(spec["defaults"]["evidence"]["oeh" if oeh else "direct"])}
        if oeh:
            mode = MODES[role]
            cfg = _robodojo_policy(ctx, case, mode, reference, checkpoint_dir, step_limit, step_source, knobs,
                                   emitted.warnings, role)
            if cfg.get("mode") in {"review-stmem", "planner"}:
                # Memory consumes the validated public physics clock. Declare it
                # on new locks; historical locks/seals remain untouched.
                if "simulation_clock" not in entry["inputs"]["permitted_observations"]:
                    entry["inputs"]["permitted_observations"].append("simulation_clock")
                entry["model"]["perception_memory"] = cfg['mode']
                entry["model"]["teacher_inputs"] += ["estimated_3d_entities", "spatial_history_queries"]
                entry["model"]["model_id"] += f" ({cfg['mode']}: DA3 + SAM3)"
                if cfg['mode'] == 'planner':
                    entry['model']['decision_owner'] = 'primary_llm'
                    entry['model']['wam_schedule'] = 'explicit_query_only'
                if "image_downsample_k" in cfg["review"]["teacher"]:
                    entry["model"]["teacher_image_downsample_k"] = cfg["review"]["teacher"]["image_downsample_k"]
                if cfg.get("stmem", {}).get("task_protocol"):
                    entry["model"]["teacher_inputs"] += ["public_task_spec"]
                if cfg.get("semmem"):
                    from oeh_policy.task_tree import policy_name
                    sem_policy = policy_name(cfg["semmem"])
                    entry["model"]["semantic_memory"] = sem_policy
                    entry["model"]["model_id"] += " + SemMem " + sem_policy
                    entry["model"]["teacher_inputs"] += ["semantic_context"]
                    if sem_policy == "hierarchical-policy":
                        entry["model"]["teacher_inputs"] += ["task_tree_queries"]
            openwam = cfg["openwam"]
            frozen = freeze_policy(ctx, case["case_id"], FROZEN_NAMES.get(role, mode), BENCHMARK, cfg)
            emitted.policy_configs[role] = frozen
            entry["configuration"] = {"policy_config": frozen["path"], "configuration_ref": frozen["sha256"]}
            entry["identity_files"] = [frozen["path"]]
            resolved = json.loads(Path(frozen["path"]).read_text(encoding="utf-8"))["openwam"]
            for key in sorted(set(resolved) | set(openwam)):
                if resolved.get(key) != openwam.get(key):
                    emitted.warnings.append(
                        f"{mode}: oeh-policy freeze resolved openwam.{key} {openwam.get(key)!r} -> "
                        f"{resolved.get(key)!r}; the direct launcher must pass the resolved value or the "
                        "1-2 pair reports runtime_config_mismatch")
        conditions[condition["id"]] = entry
    ids = {item["role"]: item["id"] for item in spec["conditions"]}
    emitted.condition_roles = {item["id"]: item["role"] for item in spec["conditions"]}
    emitted.config = {
        "schema": "oeh.eval.campaign.v2", "benchmark": "robodojo", "split": spec["defaults"]["split"],
        "robodojo_root": str(root), "xpolicylab_root": str(xpl), "identity_files": identity_files,
        "task": task, "seeds": [seed], "env_cfg": block["env_cfg"],
        "assets": {str(manifest): ctx.state.sources[str(manifest.resolve())]},
        "conditions": conditions, "comparisons": condition_comparisons(ctx, ids),
        "task_panel": {"path": str(ctx.panel_path), "sha256": ctx.panel_sha256, "case_id": case["case_id"]},
        "launch_environment": launch_environment, "observation_evidence": retention,
        **({"layout_selection": selection} if selection is not None else {})}
    return emitted


# The block's default `observation_evidence` (emit_robodojo; formerly beside the compiler's tables).
DEFAULT_OBSERVATION_EVIDENCE = {"retention": RETENTION_READ, "head_every": 5}
