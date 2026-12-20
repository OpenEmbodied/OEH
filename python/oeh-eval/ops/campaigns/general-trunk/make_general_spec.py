#!/usr/bin/env python3
"""The general route's one evaluation configuration, as a matrix spec (docs/general-trunk/README.md).

    make_general_spec.py --reference python/oeh-eval/examples/matrix/robodojo-r2-generalization-5090.yaml \
        --arm system --panel generalization --out <file> [--task-text shim|observation] [...]

One frozen system for every task: nothing in the output depends on a task. The two arms run the same cases:

``system``   the base policy (WALL-OSS-1.0-lite through the WallX backend) reviewed under ``review.profile: general``;
``base``     the same base policy alone through OEH's fast mode, with the same fixed backend task id: the baseline.

``--panel`` only names which frozen case list the run draws from (the benchmark's categories live in three panel
files); the review block, the backend block and therefore the system's configuration hash are the same for all three
(tests/test_general_spec.py). This script is independent of the review ladder's make_spec.py and changes none of its
levels.

What the spec leaves out, on purpose: every recipe and evidence text, every per-task skill and locate service,
``review.sim_truth``, the score diagnostics record and its launch environment, the simulator-side hook directory,
``step_limit_override`` (the task file's limit stands) and any per-task budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

VERSION = "v0.1"
ROOT = "/root/wrs/general"
PANELS = {"generalization": "${oeh}/python/oeh-eval/examples/task-panel-robodojo-generalization.json",
          "precision": "${oeh}/python/oeh-eval/examples/task-panel-robodojo-precision.json",
          "nongen": "${oeh}/python/oeh-eval/examples/task-panel-robodojo-nongen.json"}
# The base policy: one checkpoint for every task. task_id is one fixed string for every task (oeh_backend_wallx):
# the reference server keys two memory settings on the task's name, and a fixed string selects neither.
BACKEND = {"plugin": "wallx", "url": "ws://127.0.0.1:22400", "ckpt_dir": "/root/wrs/wallx/ckpt", "replan": 16,
           "model_id": "WALL-OSS-1.0-lite-robodojo (WallX)", "lossless": True, "task_id": "general"}
CONDITIONS = {"system": {"id": "general_system", "role": "oeh_review",
                         "display_name": "WALL-OSS-1.0-lite (WallX) reviewed under the general profile through OEH"},
              "base": {"id": "general_base", "role": "oeh_fast",
                       "display_name": "WALL-OSS-1.0-lite (WallX) alone through OEH (fast mode), fixed task id"}}
DECISION_SECONDS = 95          # per base-policy call, under the official client's 120 s call (control design)
PROGRAM_ROWS = 400             # rows one program may use; the same for every task (control design)
MAX_PROGRAMS = 6               # programs an episode may run; the same for every task (control design)
COOLDOWN = 1                   # decisions between two programs; the same for every task (control design)
# review.guard: the switches that state no benchmark check and no base-model statistic (oeh_policy.general.profile).
GUARD = {"enforce": True, "handback_failed": 3, "handback_still": 2, "wrist_turn_deg": 120, "show_bounds": True,
         "even_eef": True, "home_lift": True}
PERMITTED = ["vision", "state", "instruction", "task_instruction", "env_idx", "extra_info", "camera_parameters",
             "joint_state"]
EXTRAS = ("extra_info", "camera_parameters", "joint_state")  # the system arm's alone (oeh_policy.general.observation)


def review_block(reference: dict, task_text: str, locate_socket: str, accounts: str,
                 cameras: str = "observation") -> dict:
    """The system's review block: the reference's timing and teacher, and the profile's own keys. No key is per task."""
    timing = {key: reference[key] for key in ("call_seconds", "hold_reserve_s", "first_call_extra_seconds",
                                              "teacher_max_wait_s", "turn_seconds", "empty_candidate_holds",
                                              "max_decisions")}
    teacher = {**reference["teacher"], "codex_accounts_file": "${campaign}/" + accounts}
    return {"profile": "general", **timing, "guard": dict(GUARD), "judgement": True, "rescue_cell": True,
            "rescue_cell_rows": PROGRAM_ROWS,
            "rescue_skills": {"enabled": True, "primitives": ["move_to", "move_both", "set_opening", "locate"],
                              "truth_in_cell": False, "model_cells": True,
                              # cameras "robot": locate may use the robot's own camera constants where the
                              # observation carries no camera parameters (oeh_policy.general.robot_cameras). Off
                              # until those constants are verified once in a calibration scene; the key is absent
                              # when off, so the block and its hash are as before.
                              "locate": {"provider": "general", "socket": locate_socket,
                                         **({"cameras": "robot"} if cameras == "robot" else {})}},
            "takeover_program": {"budget_steps": PROGRAM_ROWS, "max_programs": MAX_PROGRAMS, "cooldown": COOLDOWN,
                                 "advisory": True, "lock_mode": "advise", "observed_only": True,
                                 "triggers": {"truth": [], "start": False, "model": True}},
            "task_text": {"source": task_text}, "teacher": teacher}


def build(reference: dict, *, arm: str, panel: str, task_text: str = "shim", suffix: str = "",
          accounts: str = "codex-accounts-general.txt", backend_url: str | None = None, lossless: bool = True,
          native: str = f"{ROOT}/native", locate_socket: str = f"{ROOT}/locate/service.sock",
          robodojo_pin: str | None = None, xpolicylab_pin: str | None = None, cameras: str = "observation",
          published_task_id: bool = False) -> dict:
    if published_task_id and arm != "base":
        raise SystemExit("--published-task-id is a reference run of the base alone; the system always sends the fixed id")
    if [c["role"] for c in reference["conditions"]] != ["oeh_review"]:
        raise SystemExit("the reference spec is not the review-only gen72 spec")
    spec = json.loads(json.dumps(reference))
    name = f"{VERSION}-{arm}-{Path(panel).stem if panel not in PANELS else panel}"
    spec["campaign_id"] = f"general-{name}{suffix}-5090"
    spec["panel"] = PANELS.get(panel, panel)
    spec["roots"]["oeh"] = f"{ROOT}/oeh-{VERSION}"
    spec["state"] = f"${{campaign}}/state-general-{VERSION}"
    backend = {**BACKEND, **({"url": backend_url} if backend_url else {})}
    if published_task_id:
        # NOT the general profile and not part of any panel: the base alone as its publisher runs it, with the task's
        # name as task_id, so that the server's two task-name branches are on. Only to measure what the fixed id costs.
        backend.pop("task_id")
        spec["campaign_id"] = f"general-{name}-published-task-id{suffix}-5090"
        spec["state"] = f"${{campaign}}/state-general-{VERSION}-published-task-id"
    if not lossless:
        backend.pop("lossless")
    spec["defaults"]["compute"]["serving"] = {"mode": "external", "url": backend["url"]}
    spec["defaults"]["decision_seconds"] = DECISION_SECONDS
    spec["conditions"] = [dict(CONDITIONS[arm])]
    if published_task_id:
        spec["conditions"] = [{"id": "base_published_task_id", "role": "oeh_fast",
                               "display_name": "WALL-OSS-1.0-lite (WallX) alone through OEH (fast mode), the task's "
                                               "name as task id: a reference outside the general profile"}]
    if arm == "system":
        spec["review"] = review_block(reference["review"], task_text, locate_socket, accounts, cameras)
    else:
        del spec["review"]  # the base alone has no reviewer
    rd = spec["benchmarks"]["robodojo"]
    rd["root"], rd["xpolicylab_root"] = native, f"{native}/XPolicyLab"
    rd["policy_dirs"] = {k: f"{native}/XPolicyLab/policy/{Path(v).name}" for k, v in rd["policy_dirs"].items()}
    if robodojo_pin or xpolicylab_pin:
        rd["pins"] = {"robodojo": robodojo_pin or rd["pins"]["robodojo"],
                      "xpolicylab": xpolicylab_pin or rd["pins"]["xpolicylab"]}
    rd["backend"] = backend
    rd["first_decision_seconds"] = DECISION_SECONDS
    rd["inputs"]["permitted_observations"] = list(PERMITTED) if arm == "system" else \
        [name for name in PERMITTED if name not in EXTRAS]
    for forbidden in ("step_limit_override",):
        rd.pop(forbidden, None)
    if "score_diagnostics" in spec["defaults"]["evidence"]["oeh"] or "OEH_SCORE_DIAGNOSTICS" in rd["launch_environment"]:
        raise SystemExit("the reference spec turns the score diagnostics record on; the general route runs without it")
    return spec


def system_sha256(spec: dict) -> str:
    """One hash over what makes the system: the review block and the backend, without this node's own addresses."""
    review = json.loads(json.dumps(spec.get("review") or {}))
    review.get("teacher", {}).pop("codex_accounts_file", None)
    review.get("rescue_skills", {}).get("locate", {}).pop("socket", None)
    backend = {k: v for k, v in spec["benchmarks"]["robodojo"]["backend"].items() if k not in ("url", "ckpt_dir")}
    return hashlib.sha256(json.dumps({"review": review, "backend": backend}, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--arm", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--panel", required=True, help=f"one of {sorted(PANELS)} or a panel file path")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task-text", default="shim", choices=("shim", "observation"),
                   help="shim: the official description is written into each case at compile time (a simulator tree "
                        "older than the field); observation: the environment's own extra_info.detailed_instruction")
    p.add_argument("--suffix", default="")
    p.add_argument("--accounts", default="codex-accounts-general.txt")
    p.add_argument("--backend-url")
    p.add_argument("--no-lossless", action="store_true")
    p.add_argument("--native", default=f"{ROOT}/native", help="the simulator tree (RoboDojo with XPolicyLab)")
    p.add_argument("--locate-socket", default=f"{ROOT}/locate/service.sock")
    p.add_argument("--cameras", default="observation", choices=("observation", "robot"),
                   help="robot: locate may use the robot's own camera constants where the observation carries no "
                        "camera parameters; only after their verification in a calibration scene is on record")
    p.add_argument("--published-task-id", action="store_true",
                   help="with --arm base only: a reference run outside the general profile, the task's name as task_id "
                        "as the base model's publisher sends it; never part of a panel")
    p.add_argument("--robodojo-pin")
    p.add_argument("--xpolicylab-pin")
    a = p.parse_args()
    spec = build(yaml.safe_load(a.reference.read_text()), arm=a.arm, panel=a.panel, task_text=a.task_text,
                 suffix=a.suffix, accounts=a.accounts, backend_url=a.backend_url, lossless=not a.no_lossless,
                 native=a.native, locate_socket=a.locate_socket, robodojo_pin=a.robodojo_pin,
                 xpolicylab_pin=a.xpolicylab_pin, cameras=a.cameras, published_task_id=a.published_task_id)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(f"# General route {VERSION}, arm {a.arm}, generated by ops/campaigns/general-trunk/"
                     f"make_general_spec.py from {a.reference.name}.\n# system_sha256: {system_sha256(spec)}\n"
                     + yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
