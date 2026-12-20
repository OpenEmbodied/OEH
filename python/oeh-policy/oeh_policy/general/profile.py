"""``review.profile: general``: one frozen, task-agnostic Review configuration (docs/general-trunk/README.md).

The profile is what is left of review mode when everything chosen by task is taken out. Under it:

- the only task text the reviewing model gets is the task's official detailed description
  (``obs["extra_info"]["detailed_instruction"]``, oeh_policy.general.task_text); the base policy still gets the
  environment's own short instruction;
- the prompt is the files in ``teacher/general`` for every task, with no task context file and no task protocol;
- a program may call the primitives of oeh_policy.general.skills and nothing else; no recipe, evidence text or
  per-task skill exists, and none of the per-task modules is imported (``FORBIDDEN_MODULES``; a test checks);
- nothing reads the simulator: no ``review.sim_truth``, no truth trigger, no truth in a cell;
- ``home`` goes back to the poses recorded at the episode's first observation and asks nothing of the grippers; a
  gripper is open at command ``OPEN`` and closed at command ``CLOSED``, the two ends of the command range. No
  tolerance or threshold of the benchmark's own checks is written anywhere.

Every number in this package is a named constant registered in docs/general-trunk/provenance-ledger.md with one of
four sources: the robot's public description, a calibration scene, this episode's observation, control design.

Absent the key nothing here is imported and every other configuration validates, hashes and runs as before.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json

NAME = "general"
VERSION = "v0.1"
BASE = "the base policy"

# The two ends of the gripper command range (the official action interface: opening in [0, 1], 1 open, 0 closed).
OPEN, CLOSED = 1.0, 0.0
# The middle of the command range: only the label "closed" that a kept command gets in a record (control design).
COMMAND_MIDPOINT = 0.5

# The harness holds no task's step limit under the profile: the environment ends the episode through the official
# interface, and the policy configuration carries this one ceiling for every task instead (a guard against a loop
# that never ends; control design). The model is never told how many steps remain; the count of steps already
# executed is the harness's own and may be shown.
EPISODE_STEP_CEILING = 1_000_000
STEP_LIMIT_NOTE = ("general profile: the policy configuration holds no task step limit; the evaluation side ends the "
                   "episode, and this ceiling is the same for every task")
# What the environment object may be asked under the profile: the official interface's calls and nothing read off
# its attributes (step limit, executed count, task configuration, layout, seed).
OFFICIAL_ENV_CALLS = ("get_obs", "take_action", "is_episode_end")

# The program's api: the base sandbox methods and this profile's primitives (oeh_policy.general.skills).
SANDBOX_METHODS = ("state", "eef_target", "hold")
PRIMITIVES = ("move_to", "move_both", "set_opening", "locate")

# review keys the profile takes. Timing keys are contracts.REVIEW_DEFAULTS'; everything else in review mode is refused.
TIMING_KEYS = ("call_seconds", "hold_reserve_s", "first_call_extra_seconds", "teacher_max_wait_s", "turn_seconds",
               "empty_candidate_holds", "max_decisions", "control_hz", "limits")
OWN_KEYS = ("profile", "teacher", "guard", "judgement", "rescue_cell", "rescue_cell_rows", "rescue_skills",
            "takeover_program", "task_text")
# The task's name may not reach the policy configuration: the evaluation side resolves it to the description.
REFUSED_VALUES = {"task": None}

# review.guard under the profile: the switches that state no benchmark check and no base-model statistic.
GUARD_ALLOWED = ("enforce", "handback_failed", "handback_still", "handback_after", "wrist_turn_deg", "show_bounds",
                 "even_eef", "home_lift", "full_chunk", "min_student_steps", "gripper_delta")
# handback_home and final_home_steps rest on the benchmark's return check, after_home on what ends an episode,
# release_check, grip_note and hold_grip on one base model's measured grip band, reason_note on earlier rounds.
GUARD_REFUSED = ("handback_home", "after_home", "release_check", "final_home_steps", "grip_note", "reason_note",
                 "hold_grip")

# Modules written for one task, for the simulator's truth, or around a shape or asset library. The profile imports
# none of them (tests/test_general_profile.py runs the profile in a fresh interpreter and checks sys.modules).
FORBIDDEN_MODULES = (
    "oeh_policy.rescue_arrange", "oeh_policy.rescue_fasten", "oeh_policy.rescue_fold", "oeh_policy.rescue_hang",
    "oeh_policy.rescue_pour", "oeh_policy.rescue_stack", "oeh_policy.rescue_store", "oeh_policy.rescue_toast",
    "oeh_policy.rescue_ttt", "oeh_policy.rescue_skills", "oeh_policy.rescue_auto", "oeh_policy.rescue_locate",
    "oeh_policy.sim_truth", "oeh_policy.task_specs", "oeh_policy.takeover_program",
    "oeh_policy.perception.arrange_locate", "oeh_policy.perception.arrange_locate_service",
    "oeh_policy.perception.block_locate", "oeh_policy.perception.block_locate_service",
    "oeh_policy.perception.digit_locate", "oeh_policy.perception.digit_read",
    "oeh_policy.perception.fasten_locate", "oeh_policy.perception.fasten_locate_service",
    "oeh_policy.perception.fasten_wrist", "oeh_policy.perception.front_judge",
    "oeh_policy.perception.garment_locate", "oeh_policy.perception.garment_locate_service",
    "oeh_policy.perception.hang_locate", "oeh_policy.perception.hang_locate_service",
    "oeh_policy.perception.locate_service", "oeh_policy.perception.pose_compare",
    "oeh_policy.perception.pose_geometry", "oeh_policy.perception.pose_library",
    "oeh_policy.perception.pose_locate", "oeh_policy.perception.pose_provider",
    "oeh_policy.perception.pose_shape_fit", "oeh_policy.perception.pose_still",
    "oeh_policy.perception.pour_locate", "oeh_policy.perception.store_locate",
    "oeh_policy.perception.store_locate_service", "oeh_policy.perception.toast_geometry",
    "oeh_policy.perception.toast_locate", "oeh_policy.perception.toast_locate_service",
    "oeh_policy.perception.ttt_locate", "oeh_policy.perception.ttt_locate_service")
# Data files made from task assets or from the simulator's truth; no general module opens one.
FORBIDDEN_FILES = ("rescue_reach_arms.json", "rescue_reach_table.json", "rescue_skill_templates.json",
                   "rescue_skill_templates_v2.json", "perception/arrange_glyphs.json", "perception/hang_assets.json",
                   "perception/store_assets.json", "perception/toast_assets.json")


def neutral(value):
    """``value`` with the earlier base model's name replaced by ``BASE`` in every string: the shared tool and packet
    texts were written with that name, and under the profile the base is whatever one model the configuration names."""
    if isinstance(value, str):
        return value.replace("OpenWAM's", BASE + "'s").replace("OpenWAM", BASE)
    if isinstance(value, Mapping):
        return {key: neutral(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [neutral(item) for item in value]
    return value


def limits() -> dict:
    """The review limits under the profile: the mode's defaults (control design, oeh_policy.review) without the open
    threshold, which is the benchmark's own check and has no place here."""
    from ..review import DEFAULT_LIMITS
    return {key: value for key, value in DEFAULT_LIMITS.items() if key != "home_open_threshold"}


def review_enabled(review) -> bool:
    return isinstance(review, Mapping) and review.get("profile") == NAME


def enabled(cfg) -> bool:
    return review_enabled((cfg or {}).get("review"))


def validate_review(review: Mapping, defaults: Mapping) -> dict:
    """The profile's review block, checked whole: every key it takes, and a refusal for every key that would bring a
    task, the truth or an earlier round in. ``review`` already holds contracts.REVIEW_DEFAULTS; the teacher block is
    checked by contracts.validate_review afterwards, as for every review."""
    if review.get("profile") != NAME:
        raise ValueError(f"review.profile must be {NAME!r} (the only profile)")
    extra = set(review) - set(defaults) - set(OWN_KEYS)
    if extra:
        raise ValueError(f"review.profile {NAME} takes no {sorted(extra)}: the profile has no per-task, truth, replay "
                         "or notes key (docs/general-trunk/README.md)")
    for key, value in REFUSED_VALUES.items():
        if review.get(key) is not value:
            raise ValueError(f"review.profile {NAME}: review.{key} must be left out; the task's identity reaches the "
                             "policy only as its official detailed description (review.task_text or the observation)")
    out = copy.deepcopy(dict(review))
    if out.get("limits") and out["limits"] != limits():
        raise ValueError(f"review.profile {NAME} runs the default review limits: leave review.limits out")
    from ..review_guard import validate_guard
    guard = validate_guard(out.get("guard"))
    if any(guard[key] for key in GUARD_REFUSED) or guard["enforce"] is not True:
        raise ValueError(f"review.profile {NAME}: review.guard takes {list(GUARD_ALLOWED)} with enforce true; "
                         f"{list(GUARD_REFUSED)} state a benchmark check or one base model's statistics")
    out["guard"] = guard
    if out.get("judgement") is not True or out.get("rescue_cell") is not True:
        raise ValueError(f"review.profile {NAME} needs review.judgement and review.rescue_cell: the program sandbox")
    from . import skills, takeover, task_text
    out["rescue_skills"] = skills.validate(out.get("rescue_skills"))
    rows = out.get("rescue_cell_rows")
    if type(rows) is not int or not 1 <= rows <= skills.MAX_CELL_ROWS:
        raise ValueError(f"review.rescue_cell_rows must be 1..{skills.MAX_CELL_ROWS}")
    out["takeover_program"] = takeover.validate(out.get("takeover_program"), out)
    out["task_text"] = task_text.validate(out.get("task_text"))
    return out


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


# The policy configuration keys that belong to the evaluation facility, not to the submitted system: where this
# attempt writes, which checkout and kernel run it, and the launcher's own defaults. They differ by case or by node
# and are excluded from the agent configuration and its hash; everything else must be equal for every task. The
# task's step limit is not among them because it is not in the policy configuration at all (policy_overrides).
FACILITY_KEYS = ("repository", "kernel", "output", "identity_paths", "identity_files", "openwam", "openwam_source")
DESCRIPTION_FIELD = ("review", "task_text", "detailed_instruction")


def policy_overrides() -> dict:
    """What a compile writes into every case's policy configuration under the profile in place of the task file's
    step limit (oeh_eval.matrix_emit)."""
    return {"native_step_limit": EPISODE_STEP_CEILING, "native_step_limit_source": STEP_LIMIT_NOTE}


def agent_config(cfg: Mapping) -> dict:
    """The configuration the submitted system runs under: the policy configuration without the evaluation facility's
    own keys (``FACILITY_KEYS``). For any two tasks it is byte for byte the same except ``DESCRIPTION_FIELD``."""
    out = {key: copy.deepcopy(value) for key, value in cfg.items() if key not in FACILITY_KEYS}
    backend = out.get("backend")
    if isinstance(backend, Mapping):  # where the base model is served is the facility's too; which model is not
        out["backend"] = {k: v for k, v in backend.items() if k not in ("url", "ckpt_dir")}
    teacher = (out.get("review") or {}).get("teacher")
    if isinstance(teacher, Mapping):  # the file that lists this node's logins or key: a path, never the system
        out["review"]["teacher"] = {k: v for k, v in teacher.items()
                                    if k not in ("codex_accounts_file", "api_key_file", "claude_accounts_file")}
    skills_block = (out.get("review") or {}).get("rescue_skills")
    if isinstance(skills_block, Mapping) and isinstance(skills_block.get("locate"), Mapping):
        out["review"]["rescue_skills"] = {**skills_block, "locate": {k: v for k, v in skills_block["locate"].items()
                                                                     if k != "socket"}}
    return out


def without_description(agent: Mapping) -> dict:
    out = copy.deepcopy(dict(agent))
    node = out
    for key in DESCRIPTION_FIELD[:-1]:
        node = node.get(key) if isinstance(node, Mapping) else None
    if isinstance(node, dict):
        node.pop(DESCRIPTION_FIELD[-1], None)
    return out


def config_sha256(cfg: Mapping) -> str:
    """The frozen system's configuration hash: the agent configuration without the description, so one value for
    every task of a version."""
    return hashlib.sha256(canonical(without_description(agent_config(cfg)))).hexdigest()
