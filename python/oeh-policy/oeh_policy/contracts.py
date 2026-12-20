"""Frozen runtime configuration and policy-only observation contracts."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .profiles import REVIEW_BENCHMARKS, check_embodiment, normalize_benchmark
from .context import budget_service as budget
from .decision import transport_service as transport
from .decision.transport_service import ANTHROPIC_EFFORTS, EFFORTS  # noqa: F401 (public names, the definition's)

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATE = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")
PHASES = ("grasp", "verify_grasp", "carry", "place", "verify_place", "retreat", "home")
CAPABILITY = "oeh_manipulate"


def plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("expected finite JSON data")


def encoded(value: Any) -> bytes:
    return (json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value: Any) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def project_state(state: Mapping) -> dict:
    result = {}
    for key in STATE:
        array = np.asarray(state[key])
        size = 7 if key.endswith("_pose") else 1
        if array.shape != (size,) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"invalid robot state {key}")
        result[key] = array.copy()
    return result


def project_observation(obs: Mapping) -> dict:
    """Copy only the pinned OpenWAM RGB/EEF contract, including nested fields.

    No simulator object, evaluator state, depth, calibration or additional robot
    state passes this boundary. The policy cannot retain aliases into caller data.
    """
    result = {"state": project_state(obs["state"]), "vision": {}}
    for camera in CAMERAS:
        image = np.asarray(obs["vision"][camera]["color"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
            raise ValueError(f"invalid RGB image {camera}")
        result["vision"][camera] = {"color": image.copy()}
    for key in ("instruction", "task_instruction"):
        if key in obs:
            if not isinstance(obs[key], str) or not obs[key].strip():
                raise ValueError(f"invalid {key}")
            result[key] = obs[key]
    if not ("instruction" in result or "task_instruction" in result):
        raise ValueError("task instruction required")
    if "env_idx" in obs:
        if isinstance(obs["env_idx"], bool) or not isinstance(obs["env_idx"], (int, np.integer)):
            raise ValueError("invalid environment index")
        result["env_idx"] = int(obs["env_idx"])
    return result


def observation_digest(obs: Mapping) -> str:
    # Hash raw arrays with shape and dtype; do not serialize megapixels as JSON.
    def walk(value):
        if isinstance(value, np.ndarray):
            return {"sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                    "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        return plain(value)
    return digest(walk(obs))


def backend_checkpoint_identity(ckpt_dir) -> tuple[str, str]:
    """(checkpoint_sha256, normalization_sha256) of a model backend plugin's checkpoint directory (cfg["backend"]):
    the digest of {relative path: file_digest} over every file except a download tool's .cache, and the file digest of
    normalizer_action.pth. One rule for the freeze, the matrix compile and the plugin's own check."""
    root = Path(ckpt_dir).expanduser().resolve()
    files = {str(p.relative_to(root)): file_digest(p) for p in sorted(root.rglob("*"))
             if p.is_file() and ".cache" not in p.relative_to(root).parts}
    normalizers = sorted(p for p in root.rglob("normalizer_action.pth") if ".cache" not in p.relative_to(root).parts)
    if not files or not normalizers:
        raise ValueError(f"{root}: no checkpoint files or no normalizer_action.pth")
    return digest(files), file_digest(normalizers[0])


def validate_config(value: Mapping) -> dict:
    cfg = copy.deepcopy(dict(value))
    required = {"schema", "mode", "kernel", "repository", "output", "model_id",
                "checkpoint_sha256", "normalization_sha256", "identity_files",
                "max_chunk_steps", "native_step_limit", "wall_seconds", "decision_seconds",
                "action_limits", "gripper_state_semantics", "embodiment"}
    if required - cfg.keys():
        raise ValueError(f"missing configuration fields: {sorted(required - cfg.keys())}")
    # plugins: {profile, bundles, rows} lowers onto the flat keys below before any validator runs (oeh_policy.plugins.bundles);
    # a configuration without the key is untouched.
    from . import plugins
    plugins.compose(cfg)
    from .active_view import validate_config as validate_active_view
    validate_active_view(cfg)
    if cfg["schema"] != "oeh.policy.v1" or cfg["mode"] not in {"fast", "slow", "hybrid", "review", "review-stmem", "planner"}:
        raise ValueError("unsupported policy configuration")
    check_embodiment(cfg["embodiment"], cfg.get("benchmark", "robodojo"))
    if cfg.get("data_kind", "simulation") not in {"simulation", "synthetic"}:
        raise ValueError("this implementation supports simulation and synthetic fixtures only")
    if cfg["mode"] == "fast" and cfg.get("brain"):
        raise ValueError("fast mode cannot configure an additional model")
    if cfg["gripper_state_semantics"] != "previous_command":
        raise ValueError("initial gripper ledger requires declared previous-command state")
    # The policy backend (oeh_policy.backends): absent, backend.openwam and nothing else changes; present, a known plugin
    # row whose own validator checks its block.
    from .backends import validate_block as validate_backend_block
    validate_backend_block(cfg)
    plugins.validate(cfg, phase="backend")
    for key in ("max_chunk_steps", "native_step_limit"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"positive integer {key} required")
    # first_decision_seconds (optional, default decision_seconds) bounds the episode's first decision, which
    # pays the model's warm-up; absent, frozen configurations keep their hash and behaviour.
    for key in ("wall_seconds", "decision_seconds", "first_decision_seconds"):
        if key not in cfg and key == "first_decision_seconds":
            continue
        if key == "wall_seconds" and cfg[key] is None:
            if normalize_benchmark(cfg.get("benchmark", "robodojo")) != "robodojo":
                raise ValueError("null wall_seconds is supported only for RoboDojo")
            continue
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not 0 < cfg[key] < math.inf:
            raise ValueError(f"finite positive {key} required")
    for key in ("checkpoint_sha256", "normalization_sha256"):
        if not isinstance(cfg[key], str) or len(cfg[key]) != 64 or any(c not in "0123456789abcdef" for c in cfg[key]):
            raise ValueError(f"frozen {key} required")
    if not cfg["identity_files"]:
        raise ValueError("source, checkpoint and normalization identity files required")
    for path, expected in cfg["identity_files"].items():
        if not Path(path).is_absolute() or file_digest(Path(path)) != expected:
            raise ValueError(f"runtime identity mismatch: {path}")
    limits = cfg["action_limits"]
    if limits.get("frame") != "env_relative_world" or limits.get("quaternion") != "wxyz":
        raise ValueError("OpenWAM native EE frame and quaternion contract required")
    for arm in ("left", "right"):
        bounds = np.asarray(limits[arm + "_xyz_bounds"], dtype=float)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("finite robot-derived workspace bounds required")
    if cfg["mode"] in {"slow", "hybrid"}:
        brain = cfg.get("brain", {})
        if not all(brain.get(k) for k in ("provider", "model", "providers")):
            raise ValueError("slow mode requires a configured internal model")
        if type(brain.get("max_calls")) is not int or brain["max_calls"] < 1:
            raise ValueError("slow mode requires a model call budget")
    if cfg["mode"] == "hybrid":
        from .escalation import validate_escalation
        cfg["escalation"] = validate_escalation(cfg.get("escalation"))
    elif "escalation" in cfg:
        raise ValueError("only hybrid mode configures escalation")
    if cfg["mode"] in {"review", "review-stmem", "planner"}:
        if cfg.get("brain"):
            raise ValueError("review mode configures its teacher under review.teacher, not brain")
        check_review_benchmark(cfg.get("benchmark", "robodojo"), cfg.get("review"))
        cfg["review"] = validate_review(cfg.get("review"))
        from .planner_wait import validate_config as validate_planner_wait
        validate_planner_wait(cfg)
        from .endpoint_feedback import validate_config as validate_endpoint_feedback
        validate_endpoint_feedback(cfg)
        from .perception.public_geometry_query import validate_config as validate_geometry_query
        validate_geometry_query(cfg)
        from .planner_code import validate_config as validate_planner_code
        validate_planner_code(cfg)
        from .planner_python_cells import validate_config as validate_python_cells
        validate_python_cells(cfg)
        from .flywheel_refs import validate_config as validate_decision_refs
        validate_decision_refs(cfg)
        from .review_judgement import validate_config as validate_judgement
        validate_judgement(cfg)
        from .review_rescue_cell import validate_config as validate_rescue_cell
        validate_rescue_cell(cfg)
        from .review_progress import validate_config as validate_rescue_progress
        validate_rescue_progress(cfg)
        from .perception.public_locate import validate_config as validate_cell_locate
        validate_cell_locate(cfg)
        from .context.provider_reconstruction import validate_config as validate_provider_reconstruction
        validate_provider_reconstruction(cfg)
        if cfg["review"].get("llm_token_budget") is not None:
            # The cutoff scaled to the configured native-step allowance (context.budget.llm): validate_review has no
            # native_step_limit, and the definition has no hook for it.
            from .llm_budget import resolve as resolve_llm_budget
            cfg["review"]["llm_token_budget"]=resolve_llm_budget(
                cfg["review"]["llm_token_budget"],cfg["native_step_limit"])
    elif "review" in cfg:
        raise ValueError("only review mode configures review")
    if cfg["mode"] in {"review-stmem", "planner"}:
        from .configuration import validate_stmem
        from .context.config import base_teacher_settings
        cfg["stmem"] = validate_stmem(cfg)
        cfg["review"]["teacher"] = base_teacher_settings(cfg["review"]["teacher"])
    elif "stmem" in cfg:
        raise ValueError("stmem requires review-stmem mode")
    if cfg["mode"] in {"review-stmem", "planner"}:
        cfg["experiment_variant"]="review-stmem-semmem" if "semmem" in cfg else "review-stmem"
    if "semmem" in cfg:
        if cfg["mode"] not in {"review-stmem", "planner"}:
            raise ValueError("semmem requires review-stmem mode; zero-policy has no memory configuration")
        from .memory.task_tree import validate_config as validate_semmem
        cfg["semmem"] = validate_semmem(cfg)
    if cfg['mode'] == 'planner':
        from .planner import validate_config as validate_planner
        validate_planner(cfg)
        cfg['experiment_variant'] = 'planner-stmem-semmem' if 'semmem' in cfg else 'planner-stmem'
    # Last: what an active plugin injects is provided, and an evaluation profile runs no truth plugin (by row or by key).
    plugins.check(cfg)
    plugins.check_profile(cfg)
    return cfg


REVIEW_DEFAULTS = {"call_seconds": 90, "hold_reserve_s": 12, "first_call_extra_seconds": 0,
                   "teacher_max_wait_s": 900, "turn_seconds": 1800, "empty_candidate_holds": 3,
                   "max_decisions": 0, "control_hz": 25, "task": None, "limits": {}}
TEACHER_DEFAULTS = {"api": transport.DEFAULT, "base_url": "https://api.openai.com/v1", "request_timeout_s": 150,
                    "image_max_edge": 480, "max_attempts": 4, "retry_delays_s": [5, 15, 30], "max_invalid": 6,
                    "prune_above_tokens": 180000, "context_images": 6, "max_output_tokens": None,
                    "prices_usd_per_million": None}
# The teacher's transports are the decision.transport registry (oeh_policy.decision.transport_service): each transport
# declares its capabilities (where its credentials live, whether it is billed per token, its effort scale, its default
# base_url, whether the brain channel, a token budget or bounded input run it ...), and validate_review reads those, never
# a transport's name. The tables this module used to spell out keep their names (TEACHER_APIS, PAID_TEACHER_APIS,
# TEACHER_CREDENTIALS, CLAUDE_APIS, BRAIN_CHANNEL_APIS, TEACHER_BASE_URLS): __getattr__ below computes each from the
# registry, with the value it had here. EFFORTS and ANTHROPIC_EFFORTS are the definition's effort scales.
# Where the teacher's model loop runs: in this process (`python`, oeh_policy.teacher.TeacherBrain) or in the kernel's
# slow-brain module (`brain`, oeh-brain's `brain-teacher` lane, which asks this process for state and validation).
# Absent, the channel is python and the configuration (and its hash) is the one the formal passes froze.
TEACHER_CHANNELS = ("python", "brain")


def _transports():
    """The decision.transport registry's host (the registry functions take it)."""
    from . import plugins
    return plugins.HOST


def __getattr__(name: str):
    """The transport tables by their old names, computed from the decision.transport registry on access."""
    if name in transport.CONTRACTS_TABLES:
        return transport.table(_transports(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def check_review_benchmark(benchmark: Any, review: Mapping | None = None) -> str:
    """The benchmark a review-mode configuration runs on: one whose contract implements review mode
    (profiles.REVIEW_BENCHMARKS, the registry's ``review``), normalized. Every contract's validate_config calls this
    before validate_review. Off RoboDojo it also refuses the review settings only RoboDojo's review implements: the
    review guard (its rules and thresholds are calibrated on RoboDojo's arm-return check, OpenWAM-RoboDojo's grip band
    and its workspace bounds), the on_stall schedule (oeh_policy.takeover measures RoboDojo's two arms) and the brain
    channel (the Rust lane's first-packet text and tool are RoboDojo's)."""
    name = normalize_benchmark(benchmark)
    if name not in REVIEW_BENCHMARKS:
        raise ValueError(f"review mode is implemented for {', '.join(REVIEW_BENCHMARKS)} only, not {name}")
    if name != "robodojo" and isinstance(review, Mapping):
        if "guard" in review:
            raise ValueError(f"review.guard is calibrated on RoboDojo and not ported to {name}")
        if review.get("schedule", "every_chunk") != "every_chunk" or "on_stall" in review:
            raise ValueError(f"review.schedule on_stall runs on RoboDojo only, not {name}")
        if (review.get("teacher") or {}).get("channel", "python") != "python":
            raise ValueError(f"review.teacher.channel brain runs on RoboDojo only; {name} uses the python channel")
    return name


def _secret_like(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith(("sk-", "sk_")) or "Bearer " in value
    if isinstance(value, Mapping):
        return any(_secret_like(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_secret_like(v) for v in value)
    return False


# The teacher packet's oracle boundary (exp/ruoshui-agent-icl declared-factor-mode.md §4): words no public note text
# may carry; oeh_policy.notes_store refuses a v2 note that names one (ported with the G7 read path from exp/gen-experience
# 9d994f45).
PACKET_FORBIDDEN_KEYS = frozenset({"layout", "layout_id", "seed", "seed_id", "score", "reward", "success",
                                   "native_success", "object", "pose_truth", "env_idx", "depth", "segmentation"})
NOTES_STORE_KEYS = {"mode", "path", "sha256", "scope"}
NOTES_STORE_SCOPES = ("global", "task")  # layout scope needs the case's layout, an oracle key: refused


def validate_notes_store(value) -> dict:
    if not isinstance(value, Mapping) or set(value) != NOTES_STORE_KEYS:
        raise ValueError(f"review.notes_store takes exactly {sorted(NOTES_STORE_KEYS)}")
    if value["mode"] != "read_only":
        raise ValueError("review.notes_store.mode must be read_only (no writes during an episode)")
    if not isinstance(value["path"], str) or not value["path"]:
        raise ValueError("review.notes_store.path must be the store directory")
    digest = value["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("review.notes_store.sha256 must be the store's sha256 (64 hex digits)")
    if value["scope"] not in NOTES_STORE_SCOPES:
        raise ValueError(f"review.notes_store.scope must be one of {list(NOTES_STORE_SCOPES)}")
    return dict(value)


def validate_review(value: Mapping | None) -> dict:
    """Review-mode timing, budget and teacher settings. The teacher's key never appears in a configuration: only the
    path of a private file holding it (read at run time by the teacher)."""
    if not isinstance(value, Mapping):
        raise ValueError("review mode requires a review block")
    review = {**copy.deepcopy(REVIEW_DEFAULTS), **copy.deepcopy(dict(value))}
    unknown = (set(review) - set(REVIEW_DEFAULTS)
               - {"teacher", "task_source", "limit_sources", "schedule", "on_stall", "guard", "llm_token_budget", "task_protocol", "finish_reserve", "student_subgoal", "judgement", "rescue_cell", "rescue_cell_rows", "rescue_progress", "idle_wait", "executed_endpoint_feedback", "query_geometry", "planner_code", "planner_python_cells", "planner_python_cell_rows", "provider_reconstruction", "notes_store", "decision_refs", "planner_python_cell_locate", "planner_wam_default", "replay_prefix", "sim_truth", "rescue_auto", "rescue_skills", "takeover_program", "profile", "task_text"})
    if unknown:
        raise ValueError(f"unknown review settings: {sorted(unknown)}")
    # review.profile (oeh_policy.general.profile): the one task-agnostic configuration. It checks its own guard, skills,
    # takeover and task text and refuses every per-task, truth or replay key, so the checks below that belong to those
    # keys do not run for it. Absent, nothing is added: the review block and its hash stay as they were.
    general = "profile" in review
    if general:
        from .general.profile import validate_review as validate_general
        review = validate_general(review, REVIEW_DEFAULTS)
    elif "task_text" in review:
        raise ValueError("review.task_text belongs to review.profile general")
    if "student_subgoal" in review and type(review["student_subgoal"]) is not bool:
        raise ValueError("review.student_subgoal must be boolean")
    if "executed_endpoint_feedback" in review and type(review["executed_endpoint_feedback"]) is not bool:
        raise ValueError("review.executed_endpoint_feedback must be boolean")
    if "finish_reserve" in review:
        reserve = review["finish_reserve"]
        if not isinstance(reserve, Mapping) or set(reserve) - {"tracking_margin_steps", "verification_steps"}:
            raise ValueError("invalid review.finish_reserve")
        if any(type(v) is not int or not 0 <= v <= 1000 for v in reserve.values()):
            raise ValueError("finish_reserve allowances must be integer steps in [0, 1000]")
    # The review guard (oeh_policy.review_guard), under either schedule. Absent, nothing is added: the review block and
    # its hash stay as they were.
    if "guard" in review and not general:
        from .review_guard import validate_guard
        review["guard"] = validate_guard(review["guard"])
    # G7 (review.notes_store; the read path of exp/ruoshui-agent-icl via exp/gen-experience 9d994f45): a sealed
    # read-only experience store at its sha256. Absent, nothing is added: the review block and its hash stay as they were.
    if "notes_store" in review:
        review["notes_store"] = validate_notes_store(review["notes_store"])
    # The same-state retry test bed (oeh_policy.review_replay): the first native_steps rows of a finished attempt
    # replayed as harness actions before the teacher sees its first packet. Absent, nothing is added: the review block
    # and its hash stay as they were.
    if "replay_prefix" in review:
        from .review_replay import validate_replay_prefix
        review["replay_prefix"] = validate_replay_prefix(review["replay_prefix"])
        if review.get("schedule") == "on_stall":
            raise ValueError("review.replay_prefix replays the every_chunk schedule only")
    # The simulator truth channel (oeh_policy.sim_truth): object poses and the task's own judgements, read on the
    # simulator side and recorded per packet. Absent, nothing is added.
    if "sim_truth" in review:
        from . import plugins
        review["sim_truth"] = plugins.HOST.attr(plugins.HOST.manifest("truth.sim_probe"), "validate_sim_truth")(review["sim_truth"])
    # Truth-triggered program rescue cells (oeh_policy.rescue_auto). Absent, nothing is added.
    if "rescue_auto" in review:
        from .rescue_auto import validate_rescue_auto
        review["rescue_auto"] = validate_rescue_auto(review["rescue_auto"], review)
    # The skill surface's primitives on the rescue cell's api (oeh_policy.rescue_skills). Absent, nothing is added.
    if "rescue_skills" in review and not general:
        from .rescue_skills import validate_rescue_skills
        review["rescue_skills"] = validate_rescue_skills(review["rescue_skills"], review)
    # The takeover program (oeh_policy.takeover_program): triggers, budget and recipes around a skills rescue cell.
    if "takeover_program" in review and not general:
        from .takeover_program import validate_takeover_program
        review["takeover_program"] = validate_takeover_program(review["takeover_program"], review)
    # OEH hybrid v4 (oeh_policy.takeover): `schedule: on_stall` and its `on_stall` block. Absent, the schedule is
    # every_chunk and the configuration (and its hash) is the review mode's as the 9c5bbac pass froze it.
    from .takeover import SCHEDULES, validate_on_stall
    if "schedule" in review:
        if review["schedule"] not in SCHEDULES:
            raise ValueError(f"review.schedule must be one of {list(SCHEDULES)}")
        if (review["schedule"] == "on_stall") != ("on_stall" in review):
            raise ValueError("review.on_stall is set exactly when review.schedule is on_stall")
        if "on_stall" in review:
            review["on_stall"] = validate_on_stall(review["on_stall"])
    elif "on_stall" in review:
        raise ValueError("review.on_stall needs review.schedule: on_stall")
    if review.get("llm_token_budget") is not None:
        # The LLM cutoff's block (context.budget.llm) is normalized here, before the teacher block exists; its transport check
        # is the Provider's validate_block below. Moving this into that hook would change which of two faults is reported.
        from .llm_budget import validate as validate_llm_budget
        review["llm_token_budget"]=validate_llm_budget(review["llm_token_budget"])
    if review.get("task_protocol") is not None and (review["task_protocol"]!="press_by_number-public-v1" or review.get("task")!="press_by_number"):
        raise ValueError("unknown or mismatched review.task_protocol")
    given = dict(review.get("teacher") or {})
    teacher = {**copy.deepcopy(TEACHER_DEFAULTS), **copy.deepcopy(given)}
    # The transport's capabilities (decision.transport); a name the registry does not have reads as allowing nothing
    # until the name itself is refused below.
    host = _transports()
    capable = transport.capabilities(host, teacher["api"])
    if "base_url" not in given and capable["default_base_url"] is not None:
        teacher["base_url"] = capable["default_base_url"]
    unknown = set(teacher) - set(TEACHER_DEFAULTS) - {"model", "reasoning_effort", "api_key_file",
                                                      "codex_accounts_file", "codex_program",
                                                      "claude_accounts_file", "claude_program", "dsh_program", "dsh_home", "dsh_cwd", "channel",
                                                      "image_downsample_k", "max_input_chars", "context_reset_every", "input_context",
                                                      "context_policy", "reset_policy", "pending_image_packets"}
    if unknown:
        raise ValueError(f"unknown teacher settings: {sorted(unknown)}")
    if review.get("llm_token_budget") is not None:
        # The block configures the episode's LLM cutoff (context.budget): its Provider checks the transport, here as before.
        # Its normalization (above) and its native-step scaling (validate_config) stay where they ran, so a configuration
        # with two faults reports the same one first.
        budget.owner(host, "review.llm_token_budget").validate_block(review, teacher, capable)
    if "input_context" in teacher:
        # The block configures the episode's input ledger (context.budget): its Provider validates it, here as before.
        budget.owner(host, "review.teacher.input_context").validate_block(review, teacher, capable)
    if _secret_like(review) or _secret_like(teacher):
        raise ValueError("a configuration must name the key file, never contain a key")
    apis = set(transport.names(host))
    if teacher["api"] not in apis:
        raise ValueError(f"review.teacher.api must be one of {sorted(apis)}")
    if "channel" in teacher:
        if teacher["channel"] not in TEACHER_CHANNELS:
            raise ValueError(f"review.teacher.channel must be one of {list(TEACHER_CHANNELS)}")
        if teacher["channel"] == "brain" and not capable["brain_channel"]:
            raise ValueError(f"review.teacher.channel brain runs only the {sorted(transport.having(host, 'brain_channel'))} "
                             f"teacher so far, not {teacher['api']}")
    if not isinstance(teacher.get("model"), str) or not teacher["model"]:
        raise ValueError("review.teacher.model required")
    efforts = transport.EFFORT_SCALES[capable["effort_scale"]]
    if teacher.get("reasoning_effort") not in efforts:
        raise ValueError(f"review.teacher.reasoning_effort must be one of {sorted(efforts)}")
    # Each transport names where its credentials live, never the credentials: a key file for an API, a file listing
    # Codex login directories for the app-server (the logins stay in those directories).
    source = capable["credential"]
    path = teacher.get(source)
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError(f"review.teacher.{source} must be an absolute path")
    for key, default in (("codex_program", "codex"), ("claude_program", "claude")):
        program = teacher.get(key, default)
        if not isinstance(program, str) or not program:
            raise ValueError(f"review.teacher.{key} must name the {default} program")
    if capable["requires_base_url"] and "base_url" not in given:
        raise ValueError(f"review.teacher.base_url required for {teacher['api']} (the provider's OpenAI-compatible endpoint)")
    for key in ("image_max_edge", "max_attempts", "max_invalid", "prune_above_tokens", "context_images"):
        if type(teacher[key]) is not int or teacher[key] < 1:
            raise ValueError(f"positive integer review.teacher.{key} required")
    if "context_reset_every" in teacher and (type(teacher["context_reset_every"]) is not int or teacher["context_reset_every"]<0):
        raise ValueError("context_reset_every must be nonnegative; zero preserves the conversation")
    if "pending_image_packets" in teacher and (not capable["pending_image_packets"] or type(teacher["pending_image_packets"]) is not int
                                               or teacher["pending_image_packets"] < 1):
        raise ValueError("review.teacher.pending_image_packets is a positive integer, for "
                         + ", ".join(transport.having(host, "pending_image_packets")))
    for key in ("image_downsample_k",):
        if key in teacher and (type(teacher[key]) is not int or teacher[key] < 1):
            raise ValueError(f"positive integer review.teacher.{key} required")
    max_chars = teacher.get("max_input_chars", 750000)
    if max_chars is None:
        if (teacher.get("input_context", {}).get("enforce_budget") is not False
                or teacher.get("channel", "python") != "python"):
            raise ValueError("null max_input_chars requires projection-only input_context and Python channel")
    elif type(max_chars) is not int or not 10000 <= max_chars <= 800000:
        raise ValueError("teacher max_input_chars must be an integer leaving transport headroom")
    if (teacher.get("max_input_chars") or teacher.get("context_reset_every")) and teacher.get("channel", "python") != "python":
        raise ValueError("bounded teacher context requires Python channel")
    timeout = teacher["request_timeout_s"]
    if timeout is None:
        if not capable["unbounded_timeout"] or teacher.get("channel", "python") != "python":
            raise ValueError("null review.teacher.request_timeout_s requires Python Codex transport")
        if review.get("llm_token_budget") is not None:
            raise ValueError("null review.teacher.request_timeout_s does not support an episode llm_token_budget")
    elif isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < math.inf:
        raise ValueError("finite positive review.teacher.request_timeout_s or explicit Codex null required")
    delays = teacher["retry_delays_s"]
    if (not isinstance(delays, list) or not delays or
            any(isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 <= d < math.inf for d in delays)):
        raise ValueError("review.teacher.retry_delays_s must list non-negative seconds")
    prices = teacher.get("prices_usd_per_million")
    if prices is not None and (not isinstance(prices, Mapping) or
                               not {"input", "cached_input", "output"} <= set(prices) <= {"input", "cached_input",
                                                                                          "output", "cache_write"}):
        raise ValueError("review.teacher.prices_usd_per_million needs input, cached_input and output "
                         "(and optionally cache_write)")
    if prices is None and capable["billed_per_token"]:
        raise ValueError(f"review.teacher.prices_usd_per_million is required for {teacher['api']}: it is billed per "
                         "token, and the API caps read the usage rows' estimates")
    review["teacher"] = teacher
    for key in ("call_seconds", "hold_reserve_s", "teacher_max_wait_s", "turn_seconds", "control_hz"):
        if isinstance(review[key], bool) or not isinstance(review[key], (int, float)) or not 0 < review[key] < math.inf:
            raise ValueError(f"finite positive review.{key} required")
    if not review["hold_reserve_s"] < review["call_seconds"] <= review["teacher_max_wait_s"] < review["turn_seconds"]:
        raise ValueError("review timing needs hold_reserve_s < call_seconds <= teacher_max_wait_s < turn_seconds")
    extra = review["first_call_extra_seconds"]
    if isinstance(extra, bool) or not isinstance(extra, (int, float)) or not 0 <= extra < math.inf:
        raise ValueError("non-negative review.first_call_extra_seconds required")
    if type(review["max_decisions"]) is not int or review["max_decisions"] < 0:
        raise ValueError("non-negative integer review.max_decisions required (0: the native step limit only)")
    if type(review["empty_candidate_holds"]) is not int or review["empty_candidate_holds"] < 1:
        raise ValueError("positive integer review.empty_candidate_holds required")
    # A teacher turn spans the wait, its last model call with every retry, and the execution of its rows.
    # No finite upper bound can be derived for an explicitly unbounded Codex turn.
    if timeout is not None:
        needed = (review["teacher_max_wait_s"] + teacher["max_attempts"] * timeout
                  + sum(delays[min(i, len(delays) - 1)] for i in range(teacher["max_attempts"] - 1)) + 120)
        if review["turn_seconds"] < needed:
            raise ValueError(f"review.turn_seconds {review['turn_seconds']} is below the {needed:g} s a teacher turn may take")
    from .review import validate_limits
    review["limits"] = validate_limits(review.get("limits"))
    if general:
        # no open threshold under the profile: home asks nothing of the grippers (oeh_policy.general.profile)
        review["limits"].pop("home_open_threshold")
    return review
