"""A fake of RoboDojo ee67a14's official single-environment eval loop, for the layout-selection tests.

It re-implements (does not copy) what the official code does with layouts and the resume manifest:
- the manifest path and loading of src/eval_client/main.py:139-181 (relative to the working directory, the
  RoboDojo root; an unparsable manifest is ignored);
- SeedManager.init_eval / get_seeds of env/seed_manager/seed_manager.py:26-97 (layout id = index in the list of
  <task>_<N>.json sorted by N; completed and abandoned ids excluded; ids handed out in order);
- the loop of main.py:339-437 (an UnStableError at reset is skipped uncounted; stop at eval_num judged rollouts or
  when the ids run out) and the _result.json of eval_env.py:776-832.
Its log lines are the official ones the campaign checks. Environment knobs: FAKE_UNSTABLE_LAYOUTS (comma-separated
ids unstable at reset), FAKE_IGNORE_MANIFEST=1 (behave as if the manifest were absent), FAKE_SUCCESS_LAYOUTS.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

OFFICIAL_LOOP = r'''#!/bin/bash
# Fixture for RoboDojo's scripts/robodojo.sh eval: the policy side is faked, the layout handling mirrors ee67a14.
set -euo pipefail
policy=""; task=""; seed="0"; env_cfg="arx_x5"; ckpt=""; action_type="ee"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy-dir) policy="$2"; shift 2 ;; --task) task="$2"; shift 2 ;; --seed) seed="$2"; shift 2 ;;
    --env-cfg) env_cfg="$2"; shift 2 ;; --ckpt) ckpt="$2"; shift 2 ;; --action-type) action_type="$2"; shift 2 ;;
    *) shift ;;
  esac
done
exec "PYTHON" "FAKE_MODULE" "$policy" "$task" "$seed" "$env_cfg" "$ckpt" "$action_type"
'''


def script(python: str | None = None) -> str:
    return OFFICIAL_LOOP.replace("PYTHON", python or sys.executable).replace("FAKE_MODULE", str(Path(__file__)))


def init_eval(layout_dir: Path, task: str, completed=(), abandoned=()) -> list[int]:
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    files = sorted((p for p in layout_dir.iterdir() if pattern.fullmatch(p.name)),
                   key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    ids = list(range(len(files)))
    excluded = {int(s) for s in completed} | {int(s) for s in abandoned}
    if excluded:
        remaining = [s for s in ids if s not in excluded]
        print(f"[SeedManager] init_eval resume filter: excluded={len(excluded)} remaining={len(remaining)}/{len(ids)}")
        return remaining
    return ids


def main(policy: str, task: str, seed: str, env_cfg: str, ckpt: str, action_type: str) -> int:
    root = Path.cwd()
    run_id = os.environ["ROBODOJO_RUN_ID"]
    eval_num = min(int(os.environ.get("EVAL_NUM", "50")), 50)
    config_name = re.search(r"(?m)^config_name:\s*(\S+)", (root / "env_cfg" / f"{env_cfg}.yml").read_text()).group(1)
    policy_name = Path(policy).name
    additional_info = f"ckpt_name={ckpt},action_type={action_type}"
    relative = Path("eval_result", "RoboDojo", task, policy_name, config_name, f"{seed}_{additional_info}")
    manifest_path = relative / f"_resume_{run_id}.json"
    resume = None
    if (root / manifest_path).exists() and os.environ.get("FAKE_IGNORE_MANIFEST") != "1":
        try:
            resume = json.loads((root / manifest_path).read_text())
            print(f"[main] resuming from manifest {manifest_path} (success={resume.get('success_nums')} "
                  f"fail={resume.get('fail_nums')} completed={len(resume.get('completed_layout_ids') or [])} "
                  f"abandoned={len(resume.get('abandoned_layout_ids') or [])} restart_count=0)")
        except ValueError:
            resume = None
    completed = [int(v["layout_id"]) for v in (resume or {}).get("details", {}).values()]
    queue = init_eval(root / "Assets/Eval_Layout/RoboDojo" / config_name / seed, task,
                      completed, (resume or {}).get("abandoned_layout_ids", []))
    unstable = {int(x) for x in os.environ.get("FAKE_UNSTABLE_LAYOUTS", "").split(",") if x}
    succeed = {int(x) for x in os.environ.get("FAKE_SUCCESS_LAYOUTS", "").split(",") if x}
    save_dir = root / relative / run_id
    result = {"success_rate": 0.0, "eval_time": 0, "score": 0.0, "details": {}}
    success = fail = unstable_nums = 0
    for layout in queue:
        if success + fail >= eval_num:
            break
        if layout in unstable:  # UnStableError at reset: skipped, not counted
            unstable_nums += 1
            print(f"Success nums: {success}, Fail nums: {fail}, Unstable nums: {unstable_nums}")
            continue
        ok = layout in succeed
        result["details"][str(success + fail)] = {"layout_id": layout, "success": ok, "score": 1.0 if ok else 0.0}
        success, fail = success + ok, fail + (not ok)
        result.update(success_rate=success / (success + fail), eval_time=success + fail,
                      score=100.0 * success / (success + fail))
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "_result.json").write_text(json.dumps(result))
        print(f"Success nums: {success}, Fail nums: {fail}, Unstable nums: {unstable_nums}")
    else:
        if success + fail < eval_num:
            print("No more seeds to run, exiting.")
    if (root / manifest_path).exists():
        (root / manifest_path).unlink()
        print(f"[main] removed resume manifest {manifest_path} (eval completed)")
    # The policy side. The server reports OpenWAM's arguments when it starts; the evidence bridge reports the eval
    # client's settings and records the episode only once an episode runs (oeh_eval.direct_bridge after reset), so a
    # layout unstable at reset leaves neither.
    events = os.environ.get("OEH_EVAL_EVENTS")
    if events:
        write_policy_report(Path(events).parent)
        if result["eval_time"]:
            write_sidecar(Path(events))
    return 0


def write_policy_report(reports: Path) -> None:
    (reports / "runtime-config-policy.json").write_text(json.dumps({
        "schema": "oeh.eval.runtime_config.v1", "entry": "openwam_model", "environment": {},
        "constructor_args": {"ckpt_name": sys.argv[5], "env_cfg_type": sys.argv[4], "seed": int(sys.argv[3]),
                             "task_name": sys.argv[2]}}))


def write_sidecar(path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from oeh_eval.record import encoded, sha_bytes
    observation, action = {"vision": {}, "state": {}}, {"joint": [0.1, 0.2]}
    if os.environ.get("FAKE_STATE_VARIANT"):  # another initial state (a pair that must not match)
        observation["instruction"] = os.environ["FAKE_STATE_VARIANT"]
    digest = sha_bytes(encoded(action))
    rows = [{"kind": "observation", "payload": {"sha256": sha_bytes(encoded(observation)), "descriptor": observation,
                                                "fields": sorted(observation), "files": []}},
            {"kind": "action_proposed", "payload": {"index": 0, "sha256": digest, "action": action}}]
    if not os.environ.get("OEH_EVAL_CONDITION", "").endswith("direct"):  # an OEH condition's gateway evidence
        rows += [{"kind": "oeh_admission", "payload": {"verdict": "allow", "trace_id": "t", "action_index": 0,
                                                       "proposed_action_sha256": digest}},
                 {"kind": "oeh_receipt", "payload": {"trace_id": "t", "executed_action_sha256": digest}},
                 {"kind": "action_executed", "payload": {"sha256": digest, "action": action, "trace_id": "t"}}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reports = path.parent
    task, seed = sys.argv[2], sys.argv[3]
    step_lim = os.environ.get("FAKE_STEP_LIM", "400")
    (reports / "runtime-config-env.json").write_text(json.dumps({
        "schema": "oeh.eval.runtime_config.v1", "entry": "eval_client",
        "argv": ["src/eval_client/main.py", "--task_name", task, "--env_cfg_type", sys.argv[4], "--num_envs", "1",
                 "--seed", seed], "effective": {"step_lim": int(step_lim)}}))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:7]))
