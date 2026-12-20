"""GenManip's local evaluation server for one EBench case: the released ``ray_eval_server.py``, one seed of one task.

    python -m oeh_eval.ebench_sim --root GENMANIP --report REPORT --config-path C --task-name T --seed S --run-id RUN \
        -- <ray_eval_server.py flags>

Runs in the GenManip (Isaac Sim 4.1) environment with the GenManip checkout as its working directory. It runs the
pinned ``ray_eval_server.py`` unchanged as ``__main__`` (``runpy``) after wrapping three methods of the loaded GenManip
modules, so the job the client submits evaluates exactly the case and nothing else. No pinned file is edited.

- ``IsaacWorkerPool.start_new_job``: accepts exactly one job, the case's config file under the case's run id
  (``gmp submit <config> --run_id <run>``), and writes ``REPORT`` once it is loaded (task, seed, the task's own
  ``num_test``, ``num_steps`` and ``physics_dt``, where GenManip writes the episode's result, the layout file);
- ``IsaacWorkerPool._parse_task_config``: GenManip queues every seed ``000`` .. ``num_test - 1`` of every task in the
  file; the case's config must hold exactly the case's task, and the queue keeps only the case's seed, counted as a
  task of one test (``num_test`` 1), so the job ends after that episode;
- ``IsaacWorkerPool._create_progress_manager``: the released ``ProgressManager`` with the seed scans pointed at the
  case's seed (``load_progress``, ``get_status`` and the filesystem reconcile enumerate seeds ``000`` ..
  ``num_test - 1``).

Everything else (the HTTP routes, the Ray workers, the episode, its success and score, ``result_info.json`` and the
job's ``result.json``) is GenManip's own. The seed's scene comes from the task's ``meta_info.pkl`` for that seed, as in
a full run of the task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from typing import Any

SCHEMA = "oeh.eval.ebench_sim.v1"
SERVER = "ray_eval_server.py"


def _sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_once(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"schema": SCHEMA, **data}, stream, sort_keys=True, indent=1)
        stream.flush()
        os.fsync(stream.fileno())


def restrict(pool_class: type, manager_class: type, case: dict[str, str], report: Path) -> None:
    """Wrap the pool's job parsing so the job is the case's one seed (see the module docstring)."""
    task, seed = case["task_name"], case["seed"]
    parse, start, create = pool_class._parse_task_config, pool_class.start_new_job, pool_class._create_progress_manager
    seen: dict[str, Any] = {}

    class CaseProgress(manager_class):
        """The released ProgressManager; its seed scans see the case's seed only."""

        def scan_completed_episodes(self, task_seed_list):
            return super().scan_completed_episodes({task: [seed]} if task in task_seed_list else {})

        def reconcile_task_state_from_filesystem(self):
            # The released rebuild for one task with one seed (it enumerates seeds 000 .. num_test - 1).
            scanned = self.scan_completed_episodes({task: [seed]})
            with self.lock:
                assigned = any(name == task and value == seed for name, value, _ in self.worker_to_task_map.values())
                completed = seed in scanned.get(task, {})
                pending = [] if completed or assigned else [seed]
                self.result_list = {task: dict(scanned.get(task, {}))}
                self.task_seed_list = {task: pending}
                self.config_list = [self.task_config_map[task]] if pending and task in self.task_config_map else []
                self.done = completed
            return self.done

    def parse_case(self, config):
        configs, seeds, counts = parse(self, config)
        names = [item.get("task_name") for item in configs]
        if names != [task]:
            raise ValueError(f"the case's config evaluates {names}, not exactly [{task!r}]")
        if seed not in seeds.get(task, []):
            raise ValueError(f"seed {seed!r} is not one of {task}'s {counts.get(task)} GenManip seeds")
        seen.update(num_test=counts[task], config=dict(configs[0]))
        return configs, {task: [seed]}, {task: 1}

    def create_case(self, benchmark_id, run_id):
        released = create(self, benchmark_id, run_id)
        manager = CaseProgress(result_base_dir=released.result_base_dir, benchmark_id=released.benchmark_id,
                               run_id=released.run_id)
        seen["result_base_dir"] = str(released.result_base_dir)
        return manager

    def start_case(self, run_id, evaluation_config_path_list):
        if seen.get("started"):
            raise ValueError("this GenManip server runs one case's job; it already has one")
        if evaluation_config_path_list != [case["config_path"]] or run_id != case["run_id"]:
            raise ValueError(f"job {evaluation_config_path_list} under run {run_id!r} is not the case's "
                             f"[{case['config_path']!r}] under {case['run_id']!r}")
        seen["started"] = True
        start(self, run_id, evaluation_config_path_list)
        config = seen.get("config", {})
        tasks_dir = Path(str(self.default_config.get("TASKS_DIR", "")))
        meta_info = tasks_dir / task / seed / "meta_info.pkl"
        result_dir = Path(str(self.default_config.get("EVAL_RESULT_DIR", ""))) / str(self.benchmark_id) / \
            str(self.args.run_id) / task / seed
        _write_once(report, {
            "config_path": case["config_path"], "task_name": task, "seed": seed, "run_id": self.args.run_id,
            "benchmark_id": self.benchmark_id, "num_test": seen.get("num_test"),
            "num_steps": config.get("num_steps"), "physics_dt": config.get("physics_dt"),
            "args_num_steps": getattr(self.args, "num_steps", None),
            "save_process": getattr(self.args, "save_process", None),
            "result_base_dir": seen.get("result_base_dir"), "result_info_dir": str(result_dir),
            "meta_info": str(meta_info), "meta_info_sha256": _sha(meta_info), "cwd": str(Path.cwd().resolve()),
            "queued": {name: list(values) for name, values in self.progress_manager.task_seed_list.items()},
            "num_test_counted": dict(self.progress_manager.task_num_test_list)})

    pool_class._parse_task_config = parse_case
    pool_class._create_progress_manager = create_case
    pool_class.start_new_job = start_case


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" in argv:
        index = argv.index("--")
        own, server = argv[:index], argv[index + 1:]
    else:
        own, server = argv, []
    parser = argparse.ArgumentParser(prog="python -m oeh_eval.ebench_sim", description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config-path", required=True, help="the case's task file, relative to configs/tasks")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args(own), server


def main(argv: list[str] | None = None) -> None:
    args, server = parse_args(sys.argv[1:] if argv is None else argv)
    root = args.root.resolve()
    script = root / SERVER
    if not script.is_file():
        raise SystemExit(f"no {SERVER} in {root}")
    if Path.cwd().resolve() != root:
        raise SystemExit(f"run from the GenManip checkout {root}, as the released flow runs {SERVER}")
    # As `python ray_eval_server.py` from the checkout: the checkout first on sys.path (the script appends it too).
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from genmanip.core.evaluator import isaac_worker_pool, progress_manager
    restrict(isaac_worker_pool.IsaacWorkerPool, progress_manager.ProgressManager,
             {"config_path": args.config_path, "task_name": args.task_name, "seed": args.seed,
              "run_id": args.run_id}, args.report.resolve())
    sys.argv = [str(script), *server]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
