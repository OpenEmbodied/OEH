"""RoboTwin kept seeds (L14): the official expert-check search, run once per case before any condition runs.

RoboTwin's pinned ``eval_policy()`` (0aeea2d ``script/eval_policy.py`` 218-256) plays the scripted expert on each
native seed from ``100000*(seed+1)`` upward and runs the policy on the first seed the expert solves. The expert's
verdict is not reproducible, because the simulator step is not: on 2026-09-25 the three conditions of
``place_bread_skillet__demo_clean__s0`` kept 100001, 100000 and 100004, and such a case has no valid pair.

The fix keeps the official search but runs it once per case, on the pod, before the matrix is compiled: ``find``
starts one probe per case in the RoboTwin env, in the checkout, through OpenWAM's wrapper and RoboTwin's own ``main``
exactly as an attempt's client starts them, with this module as the policy. The policy loads nothing and stops the
loop at the policy episode's reset, after the search kept a seed and set it up for the episode; no action is taken.
The record (``oeh.eval.robotwin_kept_seeds.v1``) names the panel by sha256 and, per case, the seed kept and the
setup trail that chose it. The spec's ``benchmarks.robotwin.kept_seeds`` hands it to the compile, which writes each
case's seed into its campaign config (the lock hashes both); every condition then starts the official loop at that
seed (``oeh_eval.robotwin_client``): the expert check runs on it again, as the protocol requires, and the policy
episode runs on it. A run-time rejection ends the attempt as infrastructure, never on another seed.

    python -m oeh_eval.robotwin_kept_seed find --panel <task panel> --cases-from <case list> [--cases-from ...] \\
        --robotwin-root <RoboTwin@0aeea2d> --openwam-root <XPolicyLab@fa431ec>/policy/OpenWAM/OpenWAM \\
        --robotwin-python <envs/robotwin>/bin/python --out <state>/robotwin-kept-seeds-<panel>.json
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from .record import atomic_json, sha_file

SCHEMA = "oeh.eval.robotwin_kept_seeds.v1"
POLICY = "oeh_eval.robotwin_kept_seed"  # the policy_name the probe's loop imports: this module
RESULT_ENV = "OEH_EVAL_KEPT_SEED_RESULT"
BLOCK = 100000  # main(): st_seed = 100000 * (1 + seed); a panel seed's search stays in its block
# What the search reads, as the client's effective report keys them (oeh_eval.robotwin.RoboTwinConfig.source_files).
SOURCES = ("script/eval_policy.py", "task_config/_eval_step_limit.yml", "task_config/_camera_config.yml",
           "task_config/_embodiment_config.yml", "envs/_base_task.py")


class Kept(BaseException):
    """The search kept a seed and set it up for the policy episode: stop there. A BaseException, so that
    ``eval_policy()``'s ``except Exception`` around the expert check cannot swallow it."""


# ---------------------------------------------------------------- the policy the probe's loop imports

def get_model(usr_args):
    """No model: the probe never reaches a policy call."""
    return {"policy": POLICY}


def reset_model(model):
    raise Kept()


def eval(TASK_ENV, model, observation):  # noqa: A001 (the official callback name)
    raise RuntimeError("the kept-seed probe never runs a policy step")


# ---------------------------------------------------------------- one probe (in the RoboTwin env)

def kept_from_trail(trail: Sequence[Mapping[str, Any]], start: int) -> int:
    """The seed the search kept, from its setup trail: each rejected seed set up once (its setup raised, or the
    expert failed), the kept seed twice (the expert check, then the policy episode), all from ``start`` and within
    its block. The same rule the judge applies to an attempt's trail (RoboTwinJudge._check_expert_check)."""
    seeds = [item.get("seed") for item in trail]
    if len(seeds) < 2 or type(seeds[-1]) is not int:
        raise ValueError(f"setup trail {seeds} ends in no kept seed")
    kept = seeds[-1]
    if not start <= kept < start - start % BLOCK + BLOCK or seeds != [*range(start, kept), kept, kept]:
        raise ValueError(f"setup trail {seeds} is not the expert check's search from {start}")
    outcomes = [item.get("outcome") for item in trail]
    if outcomes[-2:] != ["completed", "completed"] or not set(outcomes[:-2]) <= {"completed", "failed"}:
        raise ValueError(f"setup outcomes {outcomes} are not the expert check's")
    return kept


def probe() -> int:
    """The pinned loop up to the policy episode's reset, run as an attempt's client runs it; writes the trail."""
    from .robotwin_client import WRAPPER_ENV, load_wrapper
    # The loop imports the policy by name; under `python -m` this file is __main__, a second module object, so the
    # Kept its reset_model raises is that module's class.
    stop = importlib.import_module(POLICY).Kept
    result = Path(os.environ[RESULT_ENV])
    wrapper = load_wrapper(Path(os.environ[WRAPPER_ENV]))
    module = wrapper.bootstrap_robotwin_module()
    trail: list[dict[str, Any]] = []
    decorate, run = module.class_decorator, module.eval_policy
    starts: list[int] = []
    envs: list[Any] = []

    def class_decorator(task_name):
        env = decorate(task_name)
        setup = env.setup_demo

        def setup_demo(*args, **kwargs):
            seed = kwargs.get("seed")
            try:
                value = setup(*args, **kwargs)
            except BaseException as exc:
                trail.append({"seed": seed, "outcome": "failed", "error": type(exc).__name__})
                raise
            trail.append({"seed": seed, "outcome": "completed"})
            return value

        env.setup_demo = setup_demo
        return env

    def eval_policy(task_name, TASK_ENV, args, model, st_seed, *rest, **kwargs):
        starts.append(st_seed)
        envs.append(TASK_ENV)
        return run(task_name, TASK_ENV, args, model, st_seed, *rest, **kwargs)

    module.class_decorator, module.eval_policy = class_decorator, eval_policy
    wrapper._install_test_num_override(module)
    usr_args = module.parse_args_and_config()
    if usr_args.get("policy_name") != POLICY:
        raise SystemExit(f"the probe runs policy_name {POLICY}, not {usr_args.get('policy_name')!r}")
    try:
        module.main(usr_args)
    except stop:
        for env in envs:  # the loop opened the episode's video writer before reset_model: close it, no frame written
            if getattr(env, "eval_video_ffmpeg", None) is not None:
                env._del_eval_video_ffmpeg()
        atomic_json(result, {"st_seed": starts[0] if len(starts) == 1 else None, "trail": trail})
        return 0
    raise SystemExit("the pinned loop ended without reaching a policy episode")


# ---------------------------------------------------------------- find (the operator's command, on the pod)

def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def probe_case(case: Mapping[str, Any], *, robotwin_root: Path, openwam_root: Path, python: Path, work: Path,
               gpu: str | None = None, timeout: float = 3600, prefix: Sequence[str] = ()) -> dict[str, Any]:
    """One case's search in a fresh RoboTwin process: the attempt client's environment, cwd and argv
    (oeh_eval.robotwin_launch, single_eval.sh), this module as the policy. Returns the case's record."""
    from .robotwin_client import WRAPPER_ENV
    from .robotwin_launch import client_environment
    client_dir = openwam_root / "benchmarks/robotwin"
    work.mkdir(parents=True, exist_ok=True)
    config = work / "robotwin-policy-config.yml"
    shutil.copyfile(client_dir / "policy_config.yml", config)
    result = work / "kept-seed.json"
    ckpt_setting = f"oeh-kept-seed-{case['case_id']}"
    environment = {"ROBOTWIN_PATH": str(robotwin_root), "ROBOTWIN_TEST_NUM": "1", "PYTHONUNBUFFERED": "1",
                   "PYTHONWARNINGS": "ignore::UserWarning", WRAPPER_ENV: str(client_dir / "eval_policy_wrapper.py"),
                   RESULT_ENV: str(result)}
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    package = str(Path(__file__).resolve().parents[1])  # this oeh_eval, on the RoboTwin env's path
    spec = {"client": {"python": str(python), "pythonpath": [str(robotwin_root), str(client_dir), package],
                       "environment": environment,
                       "unset": ["ROBOTWIN_RUNTIME_ROOT", "ROBOTWIN_ENABLE_PLANNER_FALLBACK", "OEH_POLICY_CONFIG",
                                 "OEH_EVAL_INTERNAL_CONFIG", "ROBOTWIN_RUN_ID", "OEH_EVAL_EVENTS",
                                 "OEH_EVAL_ROBOTWIN_KEPT_SEED", "OEH_CODEX_HOME"]}}
    argv = [*prefix, str(python), "-m", POLICY, "probe", "--config", str(config), "--overrides"]
    for key, value in (("task_name", case["task_name"]), ("task_config", case["task_config"]),
                       ("ckpt_setting", ckpt_setting), ("seed", case["seed"]), ("policy_name", POLICY),
                       ("instruction_type", case["instruction_type"])):
        argv += [f"--{key}", str(value)]
    with (work / "probe.log").open("wb") as log:
        process = subprocess.run(argv, cwd=robotwin_root, env=client_environment(spec, dict(os.environ)),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                 check=False)
    if process.returncode != 0 or not result.is_file():
        tail = (work / "probe.log").read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"{case['case_id']}: the probe exited {process.returncode}:\n{tail}")
    found = json.loads(result.read_text(encoding="utf-8"))
    start = BLOCK * (case["seed"] + 1)
    if found.get("st_seed") != start or case.get("native_seed_start") != start:
        raise RuntimeError(f"{case['case_id']}: the search started at {found.get('st_seed')}, not the panel's {start}")
    kept = kept_from_trail(found["trail"], start)
    # main() made eval_result/<task>/<this module>/<config>/<ckpt_setting>/<time>/ before the search (and the loop
    # its empty episode video): no result is in it. Remove it, and the parents it leaves empty.
    leftover = robotwin_root / "eval_result" / case["task_name"] / POLICY / case["task_config"] / ckpt_setting
    shutil.rmtree(leftover, ignore_errors=True)
    for parent in (leftover.parent, leftover.parent.parent):
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    return {"task_name": case["task_name"], "task_config": case["task_config"], "seed": case["seed"],
            "native_seed_start": start, "kept_seed": kept, "trail": found["trail"],
            "probed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def find(panel_path: Path, case_ids: Sequence[str] | None, *, robotwin_root: Path, openwam_root: Path,
         python: Path, out: Path, gpu: str | None = None, timeout: float = 3600,
         prefix: Sequence[str] = ()) -> dict[str, Any]:
    """Every selected case's kept seed, one probe each, written once to ``out`` (never overwritten)."""
    from .robotwin import PINNED_ROBOTWIN_COMMIT
    panel_path, out = Path(panel_path).resolve(), Path(out).resolve()
    robotwin_root, openwam_root = Path(robotwin_root).resolve(), Path(openwam_root).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; a kept-seed record is written once (write a new file to search again)")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    entry = (panel.get("benchmarks") or {}).get("robotwin") or {}
    if entry.get("status") != "frozen":
        raise SystemExit(f"{panel_path}: the RoboTwin panel is not frozen")
    cases = [case for case in entry.get("cases") or [] if case_ids is None or case["case_id"] in set(case_ids)]
    missing = sorted(set(case_ids or ()) - {case["case_id"] for case in cases})
    if missing or not cases:
        raise SystemExit(f"{panel_path} holds no RoboTwin case {missing or ''}".rstrip())
    head = _git(robotwin_root, "rev-parse", "HEAD")
    if head != PINNED_ROBOTWIN_COMMIT or _git(robotwin_root, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{robotwin_root} must be the unmodified RoboTwin pin {PINNED_ROBOTWIN_COMMIT}")
    files = {name: sha_file(robotwin_root / name) for name in SOURCES}
    for case in cases:
        for name in (f"task_config/{case['task_config']}.yml", f"envs/{case['task_name']}.py"):
            files[name] = sha_file(robotwin_root / name)
    client_dir = openwam_root / "benchmarks/robotwin"
    openwam = {name: sha_file(client_dir / name) for name in ("eval_policy_wrapper.py", "policy_config.yml")}
    record = {"schema": SCHEMA,
              "source": "python -m oeh_eval.robotwin_kept_seed find: the pinned expert-check search of each case, run "
                        "once on the pod through the attempt client's loop, stopped at the policy episode's reset",
              "panel": {"path": str(panel_path), "sha256": sha_file(panel_path)},
              "robotwin": {"root": str(robotwin_root), "head": head, "files_sha256": dict(sorted(files.items()))},
              "openwam": {"root": str(openwam_root), "files_sha256": openwam},
              "python": str(python), "cases": {}}
    with tempfile.TemporaryDirectory(prefix="oeh-kept-seed-") as scratch:
        for case in cases:
            record["cases"][case["case_id"]] = probe_case(
                case, robotwin_root=robotwin_root, openwam_root=openwam_root, python=Path(python),
                work=Path(scratch) / case["case_id"], gpu=gpu, timeout=timeout, prefix=prefix)
            print(f"{case['case_id']}: kept {record['cases'][case['case_id']]['kept_seed']}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    return record


def read_cases(paths: Sequence[Path]) -> list[str] | None:
    """Case ids from case lists (one per line, `#` comments), or None for every panel case."""
    if not paths:
        return None
    ids = []
    for path in paths:
        ids += [line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.split("#", 1)[0].strip()]
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["probe"]:
        del sys.argv[1]  # the pinned parse_args_and_config() reads --config and --overrides from sys.argv
        return probe()
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("find", help="run the official expert-check search once per case")
    search.add_argument("--panel", type=Path, required=True)
    search.add_argument("--cases-from", type=Path, action="append", default=[],
                        help="case list (repeatable); every RoboTwin case of the panel when absent")
    search.add_argument("--robotwin-root", type=Path, required=True)
    search.add_argument("--openwam-root", type=Path, required=True)
    search.add_argument("--robotwin-python", type=Path, required=True, help="the RoboTwin env's bin/python")
    search.add_argument("--out", type=Path, required=True)
    search.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES for the probes (the attempts' env_gpu)")
    search.add_argument("--timeout", type=float, default=3600, help="seconds per case")
    args = parser.parse_args(argv)
    find(args.panel, read_cases(args.cases_from), robotwin_root=args.robotwin_root, openwam_root=args.openwam_root,
         python=args.robotwin_python, out=args.out, gpu=args.gpu, timeout=args.timeout)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
