"""An EBench campaign host in a temporary directory: OpenWAM's pinned bridge, fakes for everything else.

The pinned OpenWAM EBench bridge (`benchmarks/ebench/openwam2ebench_interface.py`), its helpers, its config and the
OpenWAM serving scripts are the vendored upstream copies in `fixtures/ebench` (see its README). GenManip and
genmanip-client publish no license, so nothing of theirs is vendored: this module writes stand-ins that speak their
wire as the pinned sources define it (GenManip 1958e37 `ray_eval_server.py`, `eval_server.py`,
`isaac_worker_pool.py`, `progress_manager.py`; genmanip-client 7a4b7aa `eval_client.py`, `submit.py`):

- a GenManip checkout whose `ray_eval_server.py` serves the released routes (GET /docs and /status, POST
  /start_new_job, /kill, /create_workers, /reset, /reset_result, /step, /step_chunk; pickled bodies where GenManip
  pickles, JSON where it uses JSON) from a worker pool with the released job, reset and step protocol (a background
  reset answered through /reset_result, a finished episode's pending reset resolving to the next seed or to the job's
  end with result.json) and an episode with GenManip's observation keys and encodings (JPEG views, numpy arrays as
  numpy_array dicts) on a robot that reaches each commanded pose exactly;
- a genmanip-client checkout with the released EvalClient and `gmp submit` wire over the standard library;
- OpenWAM's `openwam.deploy.server` with the real entry points and WebSocket protocol and a sync executor (a chunk
  is generated when the buffer is empty, one row popped per request, RESET empties the buffer), a deterministic
  stand-in for the model;
- env prefixes, a checkpoint directory of fixture bytes, a one-case task panel and an asset fingerprint.

With `client_root` the host uses a real genmanip-client checkout instead (the test's optional upstream mode). Nothing
here is a benchmark result.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import threading
import time

FIXTURES = Path(__file__).resolve().parent / "fixtures/ebench"
REPOSITORY = Path(__file__).resolve().parents[3]
FAMILY = "apple_to_fruit_bowl"
CONFIG_PATH = f"ebench/mobile_manip/val_train/{FAMILY}"
TASK_NAME = f"ebench/mobile_manip/{FAMILY}_val_train"
SEED = "000"
CASE_ID = f"{FAMILY}__val_train__{SEED}"
INSTRUCTION = "Put the apple into the fruit bowl."
CHECKPOINT = "OpenWAM-Alpha-Sim-EBench"
WEIGHTS = "checkpoint_step_20000.safetensors"
# The other task files of the fixture's generalist splits (listing tests): a table-top file with GenManip's 1/60 s
# physics step and a long-horizon family.
TABLE_TOP = ("ebench/table_top_manip/test_mini/install_gear", "ebench/table_top_manip/install_gear_test_mini")
LONG_HORIZON = ("ebench/mobile_manip/val_unseen/bottle", "ebench/mobile_manip/bottle_val_unseen")
KEY = "sk-test-EBENCHFIXTUREKEY-0123456789"

PLACEHOLDER = '''"""Fixture placeholder for GenManip 1958e37 {path}: GenManip publishes no license, so its file is not vendored.
The campaign hashes this path among the pinned sources; the fixture's behaviour lives in ray_eval_server.py and
genmanip/core/evaluator/{{eval_server,isaac_worker_pool,isaac_worker,progress_manager}}.py."""
'''

# Only the statements oeh_policy.ebench_bounds reads (its LIFT2_STATEMENTS), arranged as lift2.py arranges them.
LIFT2 = '''"""Fixture stand-in for GenManip 1958e37 genmanip/extensions/robots/default/r5a/lift2.py: the planner statements
oeh_policy.ebench_bounds reads, nothing else of the robot."""
import os

from genmanip.utils.planner.curobo import CuroboPlanner
from genmanip.utils.standalone.file_utils import load_yaml

current_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))


class Lift2:
    def set_planner(self):
        lift2_cfg = load_yaml(os.path.join(current_dir, "saved/assets/miscs/curobo/R5a/r5a_left_arm.yml"))
        lift2_cfg["robot_cfg"]["kinematics"]["urdf_path"] = lift2_cfg["robot_cfg"]["kinematics"]["urdf_path"].replace("${ASSETS_DIR}", current_dir + "/saved/assets")
        left_planner = CuroboPlanner(lift2_cfg, self.robot.prim_path)
        right_planner = CuroboPlanner(lift2_cfg, self.robot.prim_path)
        return left_planner, right_planner
'''

CUROBO = '''robot_cfg:
  kinematics:
    base_link: base_link
    ee_link: link6
    urdf_path: "${ASSETS_DIR}/robots/r5a/r5a_fixture.urdf"
'''

# A six-joint chain: joint-origin offsets 0.1, 0.2, 0.2, 0.05, 0.05, 0.05 m (reach 0.65 m).
URDF = '''<?xml version="1.0"?>
<robot name="r5a_fixture">
  <link name="base_link"/>
  <link name="link1"/><link name="link2"/><link name="link3"/><link name="link4"/><link name="link5"/>
  <link name="link6"/>
  <joint name="joint1" type="revolute"><parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.1"/><limit lower="-3" upper="3"/></joint>
  <joint name="joint2" type="revolute"><parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.2"/><limit lower="-3" upper="3"/></joint>
  <joint name="joint3" type="revolute"><parent link="link2"/><child link="link3"/>
    <origin xyz="0.2 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="joint4" type="revolute"><parent link="link3"/><child link="link4"/>
    <origin xyz="0.05 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="joint5" type="revolute"><parent link="link4"/><child link="link5"/>
    <origin xyz="0.03 0.04 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="joint6" type="fixed"><parent link="link5"/><child link="link6"/>
    <origin xyz="0 0 0.05"/></joint>
</robot>
'''

RAY_SERVER = '''"""Fixture stand-in for GenManip 1958e37 ray_eval_server.py: the released flags (same names, destinations and
defaults) and start-up order (EvalServer, the worker pool, register, run), without Ray or Isaac Sim."""
import os
import sys
import argparse

current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(current_dir)

from genmanip.core.evaluator.eval_server import EvalServer
from genmanip.core.evaluator.isaac_worker_pool import IsaacWorkerPool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--run_id", default=None, type=str)
    parser.add_argument("-l", "--local", action="store_true")
    parser.add_argument("-n", "--num_steps", type=int, default=None)
    parser.add_argument("-ira", "--is_relative_action", action="store_true")
    parser.add_argument("-wor", "--without_render", action="store_true")
    parser.add_argument("-rr", "--random_randomization", action="store_true")
    parser.add_argument("--episode_recorder_save_every", type=int, default=0)
    parser.add_argument("--save_process", dest="save_process", action="store_true", default=True)
    parser.add_argument("--no_save_process", dest="save_process", action="store_false")
    parser.add_argument("--step_timeout", type=float, default=600.0)
    parser.add_argument("--reset_timeout", type=float, default=600.0)
    parser.add_argument("--create_timeout", type=float, default=600.0)
    parser.add_argument("--kill_timeout", type=float, default=120.0)
    parser.add_argument("--load_config_timeout", type=float, default=60.0)
    parser.add_argument("--worker_restart_memory_gib", type=float, default=15.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Starting Ray Eval Server...", flush=True)
    server = EvalServer(
        args.host,
        args.port,
        workers=1,
        step_timeout=args.step_timeout,
        reset_timeout=args.reset_timeout,
        create_timeout=args.create_timeout,
        kill_timeout=args.kill_timeout,
        load_config_timeout=args.load_config_timeout,
    )
    print("Creating Worker Pool...", flush=True)
    pool = IsaacWorkerPool(args, current_dir, world_size=1)
    server.register_worker_pool(pool)
    server.run()
'''

EVAL_SERVER = '''"""Fixture stand-in for GenManip 1958e37 genmanip/core/evaluator/eval_server.py: the released routes, request and
response bodies and status codes (FastAPI's {"detail": ...} errors) over the standard library's HTTP server. GET
/docs answers 200, as FastAPI's generated page does for the client's health check. Every request is appended to
saved/fixture-wire.jsonl (route, content type, whether it carried an Authorization header)."""
import json
import os
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROUTES = (("/step", "POST"), ("/step_chunk", "POST"), ("/reset_result", "POST"), ("/kill", "POST"),
          ("/reset", "POST"), ("/create_workers", "POST"), ("/start_new_job", "POST"), ("/status", "GET"))


class HTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


def _worker_ids(raw):
    if not raw:
        return None
    try:
        data = pickle.loads(raw)
    except Exception as exc:
        raise HTTPException(400, f"Invalid pickle in request body: {exc}")
    if not isinstance(data, dict):
        raise HTTPException(400, "body must decode to a dict")
    return data.get("worker_ids", None)


def _json_worker_ids(raw):
    body = json.loads(raw or b"null")
    if not isinstance(body, dict):
        raise HTTPException(400, "Request body must be a JSON object")
    data = body.get("data")
    if not isinstance(data, dict) or "worker_ids" not in data:
        raise HTTPException(400, "Request body must contain data.worker_ids")
    return data["worker_ids"]


class EvalServer:
    def __init__(self, host, port, workers, step_timeout=600.0, reset_timeout=600.0, kill_timeout=120.0,
                 create_timeout=600.0, load_config_timeout=60.0):
        self.host, self.port, self.workers = host, port, workers
        self.pool = None
        self.wire_lock = threading.Lock()

    def register_worker_pool(self, pool):
        self.pool = pool

    def _wire(self, method, route, headers):
        path = os.path.join(self.pool.current_dir, "saved", "fixture-wire.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"method": method, "route": route, "content_type": headers.get("Content-Type"),
               "authorization": "Authorization" in headers, "run_id_header": headers.get("run_id")}
        with self.wire_lock, open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\\n")

    def handle(self, method, route, query, raw):
        pool = self.pool
        if method == "GET" and route == "/docs":
            return 200, "text/html", b"<html><title>Eval Service - Swagger UI</title></html>"
        if method == "GET" and route == "/status":
            refresh = query.get("refresh", ["0"])[0].lower() in ("1", "true", "yes")
            return 200, "application/json", json.dumps({"data": pool.get_status(refresh)}).encode()
        if (route, method) not in ROUTES:
            raise HTTPException(404, "Not Found")
        if route == "/step":
            try:
                action_dict = pickle.loads(raw)
            except Exception as exc:
                raise HTTPException(400, f"Invalid pickle in request body: {exc}")
            return 200, "application/octet-stream", pickle.dumps(pool.step(action_dict),
                                                                 protocol=pickle.HIGHEST_PROTOCOL)
        if route == "/step_chunk":
            try:
                chunk = pickle.loads(raw)
            except Exception as exc:
                raise HTTPException(400, f"Invalid pickle in request body: {exc}")
            if not isinstance(chunk, list) or not chunk:
                raise HTTPException(400, "Action chunk must be a non-empty list")
            return 200, "application/octet-stream", pickle.dumps(pool.step_chunk(chunk),
                                                                 protocol=pickle.HIGHEST_PROTOCOL)
        if route == "/reset":
            return 200, "application/octet-stream", pickle.dumps(pool.reset(_worker_ids(raw)),
                                                                 protocol=pickle.HIGHEST_PROTOCOL)
        if route == "/reset_result":
            return 200, "application/octet-stream", pickle.dumps(
                pool.get_pending_reset_results(_worker_ids(raw)), protocol=pickle.HIGHEST_PROTOCOL)
        if route in ("/kill", "/create_workers"):
            ids = _json_worker_ids(raw)
            (pool.kill_workers if route == "/kill" else pool.create_workers)(ids)
            return 200, "application/json", json.dumps({"data": {"success": True}}).encode()
        body = json.loads(raw or b"null")
        if not isinstance(body, dict):
            raise HTTPException(400, "Request body must be a JSON object")
        data = body.get("data")
        if not isinstance(data, dict) or "config_path" not in data:
            raise HTTPException(400, "Request body must contain data.config_path")
        config_path, run_id = data["config_path"], data.get("run_id", None)
        if not isinstance(config_path, list) or not config_path:
            raise HTTPException(400, "config_path must be a non-empty list of strings")
        if any((not isinstance(item, str)) or (item.strip() == "") for item in config_path):
            raise HTTPException(400, "config_path must contain non-empty strings only")
        if run_id is not None and not isinstance(run_id, str):
            raise HTTPException(400, "run_id must be a string when provided")
        pool.start_new_job(run_id, config_path)
        return 200, "application/json", json.dumps({"data": {"success": True}}).encode()

    def run(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def _serve(self, method):
                parts = urlsplit(self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                server._wire(method, parts.path, self.headers)
                try:
                    status, kind, body = server.handle(method, parts.path, parse_qs(parts.query), raw)
                except HTTPException as exc:
                    status, kind, body = exc.status_code, "application/json", json.dumps(
                        {"detail": exc.detail}).encode()
                except Exception as exc:  # FastAPI's unhandled-exception answer in the released routes
                    status, kind, body = 500, "application/json", json.dumps(
                        {"detail": f"{type(exc).__name__}: {exc}"}).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        httpd.daemon_threads = True
        print(f"INFO:     Uvicorn running on http://{self.host}:{self.port} (fixture)", flush=True)
        httpd.serve_forever()
'''

POOL = '''from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import threading
from typing import Any, Dict, List

import yaml

from genmanip.core.evaluator.isaac_worker import IsaacWorker
from genmanip.core.evaluator.progress_manager import ProgressManager


def _is_relative_to(path, base):
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def load_default_config(current_dir):
    config = {"ASSETS_DIR": os.path.join(current_dir, "saved/assets"),
              "EVAL_RESULT_DIR": os.path.join(current_dir, "saved/eval_results"),
              "TASKS_DIR": os.path.join(current_dir, "saved/tasks"), "current_dir": current_dir}
    os.makedirs(config["EVAL_RESULT_DIR"], exist_ok=True)
    return config


def parse_configs_and_benchmark_id(config_or_benchmark_id, current_dir):
    """genmanip/core/evaluator/utils.py for a task file (the only form an EBench case submits)."""
    name = str(config_or_benchmark_id).strip()
    tasks_root = (Path(current_dir) / "configs" / "tasks").resolve()
    yml_path = (tasks_root / (name if name.endswith(".yml") else f"{name}.yml")).resolve()
    if not _is_relative_to(yml_path, tasks_root):
        raise ValueError(f"path escapes the tasks root: {name}")
    if name.endswith(".yml") or yml_path.exists():
        if not yml_path.exists():
            raise ValueError(f"Config file {yml_path} not found")
        config = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        return [config], yml_path.relative_to(tasks_root).parts[0], False
    raise ValueError(f"fixture GenManip resolves task files only, not {name!r}")


class IsaacWorkerPool:
    def __init__(self, args, current_dir, world_size=None):
        self.lock = threading.Lock()
        self.workers: Dict[str, Any] = {}
        self._reset_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="episode-reset")
        self._pending_reset_futures = {}
        self.args = args
        self.current_dir = current_dir
        self.workspace_root = Path(self.current_dir).resolve()
        self.default_config = load_default_config(self.current_dir)
        self.benchmark_id = None
        self.progress_manager = None
        self.steps: Dict[str, int] = {}

    def configure_logging(self, run_id):
        pass

    def _create_progress_manager(self, benchmark_id, run_id):
        return ProgressManager(result_base_dir=os.path.join(self.current_dir, "saved/eval_results"),
                               benchmark_id=benchmark_id, run_id=run_id)

    def _validate_run_id(self, run_id):
        if not isinstance(run_id, str) or run_id.strip() == "":
            raise ValueError("run_id must be a non-empty string")
        run_id_path = Path(run_id)
        if run_id_path.is_absolute():
            raise ValueError("run_id must not be an absolute path")
        if any(part in ("", ".", "..") for part in run_id_path.parts):
            raise ValueError("run_id contains invalid path segments")
        return run_id

    def _validate_run_output_dir(self, benchmark_id, run_id):
        result_base_dir = (self.workspace_root / "saved" / "eval_results").resolve()
        run_dir = (result_base_dir / benchmark_id / run_id).resolve()
        if not _is_relative_to(run_dir, result_base_dir):
            raise ValueError(f"run output path escapes workspace: benchmark_id={benchmark_id}, run_id={run_id}")

    def _parse_task_config(self, config):
        task_config_list = config["evaluation_configs"]
        task_seed_list, task_num_test_list = {}, {}
        for cfg in task_config_list:
            task_seed_list[cfg["task_name"]] = [str(i).zfill(3) for i in range(cfg["num_test"])]
            task_num_test_list[cfg["task_name"]] = cfg["num_test"]
        return task_config_list, task_seed_list, task_num_test_list

    def start_new_job(self, run_id, evaluation_config_path_list):
        if not isinstance(evaluation_config_path_list, list) or not evaluation_config_path_list:
            raise ValueError("evaluation_config_path_list must be a non-empty list of strings")
        if any((not isinstance(p, str)) or (p.strip() == "") for p in evaluation_config_path_list):
            raise ValueError("evaluation_config_path_list must contain non-empty strings only")
        self.kill_workers(list(self.workers.keys()))
        effective_run_id = (run_id if (run_id != "") and (run_id is not None) else (
            self.args.run_id if getattr(self.args, "run_id", None) is not None
            else datetime.now().strftime("%Y-%m-%d_%H_%M_%S_%f")))
        effective_run_id = self._validate_run_id(effective_run_id)
        self.args.run_id = effective_run_id
        self.configure_logging(effective_run_id)
        self.benchmark_id = None
        all_configs = []
        for item in evaluation_config_path_list:
            evaluation_config_list, benchmark_id, _ = parse_configs_and_benchmark_id(item, self.current_dir)
            if self.benchmark_id is None:
                self.benchmark_id = benchmark_id
            else:
                assert self.benchmark_id == benchmark_id, "Only one benchmark is allowed at a time"
            for evaluation_config in evaluation_config_list:
                all_configs.append(self._parse_task_config(evaluation_config))
        if self.benchmark_id is None:
            raise ValueError("Benchmark ID is not set")
        self._validate_run_output_dir(self.benchmark_id, effective_run_id)
        self.progress_manager = self._create_progress_manager(self.benchmark_id, effective_run_id)
        for task_config_list, task_seed_list, task_num_test_list in all_configs:
            self.progress_manager.add_evaluation_config(task_config_list, task_seed_list, task_num_test_list)
        self.progress_manager.load_progress()
        self.progress_manager.print_progress()

    def create_workers(self, worker_ids: List[str]):
        with self.lock:
            for w_id in worker_ids:
                if w_id not in self.workers:
                    self.workers[w_id] = IsaacWorker(self)

    def kill_workers(self, worker_ids: List[str]):
        with self.lock:
            for w_id in worker_ids:
                future = self._pending_reset_futures.pop(str(w_id), None)
                if future is not None:
                    future.cancel()
                worker = self.workers.pop(w_id, None)
                if worker is not None:
                    worker.close()
                if self.progress_manager is not None:
                    self.progress_manager.cleanup_worker(str(w_id))
        if self.progress_manager is not None:
            self.progress_manager.print_progress()

    def get_active_workers(self):
        with self.lock:
            return list(self.workers.keys())

    def reset(self, worker_ids):
        if self.progress_manager is None:
            raise ValueError("No job started. Call start_new_job first.")
        if worker_ids is None:
            worker_ids = self.get_active_workers()
            if not worker_ids:
                raise ValueError("worker_ids not provided and no active workers exist; create workers first")
        if not isinstance(worker_ids, list) or not worker_ids:
            raise ValueError("worker_ids must be a non-empty list")
        worker_ids = [str(w_id) for w_id in worker_ids]
        self.create_workers(worker_ids)
        response = {}
        for w_id in worker_ids:
            pending_resp = self._consume_pending_reset_if_ready(w_id)
            if pending_resp is not None:
                response[w_id] = pending_resp
                continue
            if self._has_pending_reset(w_id):
                response[w_id] = self._make_reset_pending_response()
                continue
            config, task_seed = self.progress_manager.get_next_task(str(w_id))
            if config is None and not self.progress_manager.check_finished():
                if not self.progress_manager.reconcile_task_state_from_filesystem():
                    config, task_seed = self.progress_manager.get_next_task(str(w_id))
            if config is None:
                response[w_id] = {"obs": None, "metric": self.progress_manager.calculate_result(),
                                  "episode_result": None}
            else:
                response[w_id] = self._start_background_reset(w_id, task_seed, config)
        return response

    def _make_reset_pending_response(self):
        metric = self.progress_manager.calculate_result() if self.progress_manager is not None else None
        return {"obs": {"reset": True, "reset_pending": True}, "metric": metric, "episode_result": None,
                "reset_pending": True}

    def _run_reset_task(self, w_id, task_seed, config):
        obs = self.workers[w_id].reset(task_seed, config, self.default_config)
        self.steps[w_id] = 0
        return {"obs": obs, "metric": self.progress_manager.calculate_result(), "episode_result": None}

    def _start_background_reset(self, w_id, task_seed, config):
        with self.lock:
            future = self._pending_reset_futures.get(str(w_id))
            if future is None or future.done():
                self._pending_reset_futures[str(w_id)] = self._reset_executor.submit(
                    self._run_reset_task, w_id, task_seed, config)
        return self._make_reset_pending_response()

    def _start_pending_reset(self, w_id, info):
        with self.lock:
            future = self._pending_reset_futures.get(str(w_id))
            if future is None or future.done():
                self._pending_reset_futures[str(w_id)] = self._reset_executor.submit(self._handle_done, w_id, info)
        return self._make_reset_pending_response()

    def _has_pending_reset(self, w_id):
        with self.lock:
            future = self._pending_reset_futures.get(str(w_id))
        return future is not None and not future.done()

    def _consume_pending_reset_if_ready(self, w_id):
        with self.lock:
            future = self._pending_reset_futures.get(str(w_id))
            if future is None or not future.done():
                return None
            del self._pending_reset_futures[str(w_id)]
        try:
            return future.result()
        except Exception:
            if self.progress_manager is not None:
                self.progress_manager.release_worker_task(str(w_id))
            raise

    def get_pending_reset_results(self, worker_ids):
        if worker_ids is None:
            with self.lock:
                worker_ids = list(self._pending_reset_futures.keys())
        if not isinstance(worker_ids, list) or not worker_ids:
            raise ValueError("worker_ids must be a non-empty list")
        response = {}
        for w_id in [str(w_id) for w_id in worker_ids]:
            pending_resp = self._consume_pending_reset_if_ready(w_id)
            if pending_resp is not None:
                response[w_id] = pending_resp
            elif self._has_pending_reset(w_id):
                response[w_id] = self._make_reset_pending_response()
            else:
                raise ValueError(f"worker {w_id} has no pending reset result")
        return response

    def step(self, action_dict):
        if self.progress_manager is None:
            raise ValueError("No job started. Call start_new_job first.")
        response, actionable_dict = {}, {}
        for w_id, action in action_dict.items():
            pending_resp = self._consume_pending_reset_if_ready(w_id)
            if pending_resp is not None:
                response[str(w_id)] = pending_resp
                continue
            if self._has_pending_reset(w_id):
                response[str(w_id)] = self._make_reset_pending_response()
                continue
            actionable_dict[str(w_id)] = action
        if not actionable_dict:
            return response
        for w_id, action in actionable_dict.items():
            obs, done, info = self.workers[w_id].step(action)
            self.steps[w_id] = self.steps.get(w_id, 0) + 1
            resp = {"obs": obs, "metric": self.progress_manager.calculate_result(), "episode_result": None}
            if LOSE_LOCK_AT is not None and self.steps[w_id] == LOSE_LOCK_AT:
                # The released lock-lost path: abort, requeue the seed, start the next task (the same seed again).
                self.workers[w_id].abort_episode()
                self.progress_manager.release_worker_task(str(w_id))
                resp = self._handle_done(w_id, {"error": "lock_lost", "info": "Done"})
                resp["lock_lost"] = True
                response[w_id] = resp
                continue
            if done:
                resp = self._start_pending_reset(w_id, info)
            response[w_id] = resp
        return response

    def step_chunk(self, action_chunk, render_mode="lite"):
        executed, response = 0, {}
        for action_dict in action_chunk:
            response = self.step(action_dict)
            executed += 1
            if any(isinstance(item, dict) and (item.get("reset_pending") or item.get("obs") is None)
                   for item in response.values()):
                break
        return {"obs": response, "executed_steps": executed}

    def _handle_done(self, w_id, info):
        result = None
        if "error" not in info and "info" in info and info["info"] != "Done":
            result = self.workers[w_id].post_episode_process()
        if isinstance(result, dict):
            result = result.get("score")
        episode_result = self.progress_manager.record_result(str(w_id), result)
        config, task_seed = self.progress_manager.get_next_task(str(w_id))
        if config is None:
            if not self.progress_manager.reconcile_task_state_from_filesystem():
                config, task_seed = self.progress_manager.get_next_task(str(w_id))
            if config is None:
                metric = self.progress_manager.calculate_result()
                self._save_final_result()
                return {"obs": None, "metric": metric, "episode_result": episode_result}
        obs = self.workers[w_id].reset(task_seed, config, self.default_config)
        self.steps[w_id] = 0
        return {"obs": obs, "metric": self.progress_manager.calculate_result(), "episode_result": episode_result}

    def _save_final_result(self):
        if self.progress_manager is None or self.benchmark_id is None:
            return
        result_dir = os.path.join(self.current_dir, "saved/eval_results", self.benchmark_id, self.args.run_id)
        os.makedirs(result_dir, exist_ok=True)
        self.progress_manager.save_final_result(result_dir)

    def get_status(self, refresh=False):
        active_workers = self.get_active_workers()
        if self.progress_manager is not None:
            return self.progress_manager.get_status(active_workers, refresh_filesystem=refresh)
        return {"status": "idle", "benchmark_id": None, "run_id": None, "total_episodes": 0,
                "completed_episodes": 0, "in_progress_episodes": 0, "active_workers": active_workers,
                "results": {}}

    def close(self):
        self._reset_executor.shutdown(wait=False, cancel_futures=True)
'''

PROGRESS = '''"""Fixture stand-in for GenManip 1958e37 genmanip/core/evaluator/progress_manager.py: the released task, seed and
result bookkeeping (seeds 000 .. num_test - 1 per task; an episode is complete when <run>/<task>/<seed>/
result_info.json exists; result.json once every seed has a result, progress.json before) without the multi-server
file locks."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
from typing import Any


@dataclass
class ProgressManager:
    result_base_dir: str
    benchmark_id: str
    run_id: str
    _pid: int = field(default_factory=os.getpid, repr=False)

    def __post_init__(self):
        self.lock = threading.Lock()
        self.config_list: list[dict] = []
        self.task_config_map: dict[str, dict] = {}
        self.task_seed_list: dict[str, list[str]] = {}
        self.task_num_test_list: dict[str, int] = {}
        self.result_list: dict[str, dict[str, float]] = {}
        self.worker_to_task_map: dict[str, tuple[str, str, dict]] = {}
        self.done = False

    @property
    def run_dir(self) -> Path:
        return Path(self.result_base_dir) / self.benchmark_id / self.run_id

    def _get_result_info_path(self, task_name, seed):
        return self.run_dir / task_name / seed / "result_info.json"

    def add_evaluation_config(self, task_config_list, task_seed_list, task_num_test_list):
        with self.lock:
            self.config_list.extend(task_config_list)
            for task_name, seed_list in task_seed_list.items():
                self.task_seed_list.setdefault(task_name, []).extend(seed_list)
            for task_name, num_test in task_num_test_list.items():
                self.task_num_test_list[task_name] = num_test
            for task_config in task_config_list:
                self.task_config_map[task_config["task_name"]] = task_config
                self.result_list.setdefault(task_config["task_name"], {})
            self.done = False

    def load_progress(self):
        all_seeds = {task_name: [str(i).zfill(3) for i in range(num_test)]
                     for task_name, num_test in self.task_num_test_list.items()}
        scanned_results = self.scan_completed_episodes(all_seeds)
        with self.lock:
            if scanned_results:
                for task_name in self.result_list:
                    if task_name in scanned_results:
                        self.result_list[task_name] = scanned_results[task_name]
                for task_name, seed_list in self.task_seed_list.items():
                    completed_seeds = set(self.result_list.get(task_name, {}).keys())
                    self.task_seed_list[task_name] = [seed for seed in seed_list if seed not in completed_seeds]

    def _cleanup_empty_configs(self):
        self.config_list = [c for c in self.config_list if len(self.task_seed_list.get(c["task_name"], [])) > 0]

    def reconcile_task_state_from_filesystem(self) -> bool:
        with self.lock:
            task_num_test_list = dict(self.task_num_test_list)
            task_config_map = dict(self.task_config_map)
            worker_to_task_map = dict(self.worker_to_task_map)
        all_seeds = {task_name: [str(i).zfill(3) for i in range(num_test)]
                     for task_name, num_test in task_num_test_list.items()}
        scanned_results = self.scan_completed_episodes(all_seeds)
        with self.lock:
            rebuilt_task_seed_list, rebuilt_config_list = {}, []
            for task_name, all_task_seeds in all_seeds.items():
                completed = set(scanned_results.get(task_name, {}).keys())
                assigned = {seed for name, seed, _ in worker_to_task_map.values() if name == task_name}
                pending = [seed for seed in all_task_seeds if seed not in completed and seed not in assigned]
                rebuilt_task_seed_list[task_name] = pending
                if pending and task_name in task_config_map:
                    rebuilt_config_list.append(task_config_map[task_name])
            self.result_list = {name: dict(scanned_results.get(name, {})) for name in task_num_test_list}
            self.task_seed_list = rebuilt_task_seed_list
            self.config_list = rebuilt_config_list
            self.done = all(len(self.result_list.get(name, {})) >= task_num_test_list[name]
                            for name in task_num_test_list)
        return self.done

    def get_next_task(self, worker_id):
        with self.lock:
            self._cleanup_empty_configs()
            if len(self.config_list) == 0:
                self.done = True
                return None, None
            found_config = found_seed = None
            for config in self.config_list:
                task_name = config["task_name"]
                seeds = self.task_seed_list[task_name]
                while seeds:
                    seed = seeds.pop(0)
                    if self.is_episode_completed(task_name, seed):
                        score = self.get_episode_score(task_name, seed)
                        if score is not None:
                            self.result_list[task_name][seed] = score
                        continue
                    found_config, found_seed = config, seed
                    break
                if found_config is not None:
                    break
            self._cleanup_empty_configs()
            if found_config is None:
                if len(self.config_list) == 0:
                    self.done = True
                return None, None
            self.worker_to_task_map[worker_id] = (found_config["task_name"], found_seed, found_config)
        self.print_progress()
        return found_config, found_seed

    def record_result(self, worker_id, score, release_lock=True):
        with self.lock:
            if worker_id not in self.worker_to_task_map:
                return None
            task_name, task_seed, config = self.worker_to_task_map[worker_id]
        episode_result = None
        if score is not None:
            episode_result = {"episode_id": os.path.join(self.benchmark_id, self.run_id, task_name, task_seed),
                              "task_name": task_name, "seed": task_seed, "score": score,
                              "sr": 1.0 if abs(score - 1) < 1e-6 else 0.0}
        with self.lock:
            if score is not None:
                self.result_list[task_name][task_seed] = score
            else:
                self._restore_unfinished_episode_locked(task_name, task_seed, config)
            self.worker_to_task_map.pop(worker_id, None)
        return episode_result

    def _restore_unfinished_episode_locked(self, task_name, task_seed, config):
        if task_seed in self.result_list.get(task_name, {}):
            return
        if task_seed not in self.task_seed_list.get(task_name, []):
            self.task_seed_list.setdefault(task_name, []).insert(0, task_seed)
        if not any(c["task_name"] == task_name for c in self.config_list):
            self.config_list.insert(0, config)
        self.done = False

    def get_worker_task(self, worker_id):
        with self.lock:
            return self.worker_to_task_map.get(worker_id)

    def release_worker_task(self, worker_id):
        with self.lock:
            if worker_id not in self.worker_to_task_map:
                return None
            task_name, task_seed, config = self.worker_to_task_map.pop(worker_id)
            if task_seed not in self.result_list.get(task_name, {}):
                self._restore_unfinished_episode_locked(task_name, task_seed, config)
            return task_name, task_seed, config

    def cleanup_worker(self, worker_id):
        self.release_worker_task(worker_id)

    def calculate_result(self):
        with self.lock:
            result_per_task = {}
            for task_name, result in self.result_list.items():
                total = self.task_num_test_list[task_name]
                if len(result) == 0:
                    result_per_task["*" + task_name] = {"score": 0.0, "sr": 0.0}
                    continue
                scores = list(result.values())
                srs = [1.0 if abs(score - 1) < 1e-6 else 0.0 for score in scores]
                prefix = f"*({len(result)}/{total})" if len(result) < total else f"({len(result)}/{total})"
                result_per_task[prefix + task_name] = {"score": sum(scores) / len(result),
                                                       "sr": sum(srs) / len(result)}
            return result_per_task

    def check_finished(self):
        with self.lock:
            return all(len(result) >= self.task_num_test_list[name] for name, result in self.result_list.items())

    def save_final_result(self, result_dir):
        metric = self.calculate_result()
        name = "result.json" if self.check_finished() else "progress.json"
        self._atomic_json_write(os.path.join(result_dir, name), metric)

    def print_progress(self):
        with self.lock:
            print("=" * 10 + " Current ToDO-Task List " + "=" * 10)
            for task_name, task_seed_list in self.task_seed_list.items():
                print(f"{task_name}: {task_seed_list}")
            print("=" * 10 + " Progress " + "=" * 10)
            for task_name, result in self.result_list.items():
                print(f"{task_name}: {result}")
            print("=" * 20, flush=True)

    def get_status(self, active_workers, refresh_filesystem=False):
        with self.lock:
            task_num_test_list = dict(self.task_num_test_list)
            result_list = {name: dict(scores) for name, scores in self.result_list.items()}
            worker_to_task_map = dict(self.worker_to_task_map)
        if refresh_filesystem:
            completed = self.scan_completed_episodes({name: [str(i).zfill(3) for i in range(num_test)]
                                                      for name, num_test in task_num_test_list.items()})
        else:
            completed = result_list
        locked = {}
        for _, (task_name, task_seed, _) in worker_to_task_map.items():
            locked.setdefault(task_name, []).append(task_seed)
        total_episodes = sum(task_num_test_list.values())
        completed_episodes = sum(len(seeds) for seeds in completed.values())
        in_progress_episodes = sum(len(seeds) for seeds in locked.values())
        results = {name: sum(scores.values()) / len(scores) for name, scores in completed.items() if scores}
        if not task_num_test_list:
            status = "idle"
        elif completed_episodes == total_episodes:
            status = "complete"
        elif active_workers:
            status = "running"
        elif completed_episodes > 0 or in_progress_episodes > 0:
            status = "incomplete"
        else:
            status = "idle"
        return {"status": status, "benchmark_id": self.benchmark_id, "run_id": self.run_id,
                "total_episodes": total_episodes, "completed_episodes": completed_episodes,
                "in_progress_episodes": in_progress_episodes, "active_workers": active_workers,
                "results": results}

    def is_episode_completed(self, task_name, seed):
        return self._get_result_info_path(task_name, seed).exists()

    def get_episode_score(self, task_name, seed):
        path = self._get_result_info_path(task_name, seed)
        if not path.exists():
            return None
        try:
            return float(json.loads(path.read_text(encoding="utf-8")).get("score", 0.0))
        except (ValueError, OSError):
            return None

    def scan_completed_episodes(self, task_seed_list):
        results = {}
        for task_name, seeds in task_seed_list.items():
            results[task_name] = {}
            for seed in seeds:
                value = self.get_episode_score(task_name, seed)
                if value is not None:
                    results[task_name][seed] = value
        return results

    def _atomic_json_write(self, file_path, data):
        tmp = f"{file_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=4)
        os.replace(tmp, file_path)
'''

WORKER = '''import base64
import json
import os
from pathlib import Path
import pickle
import time

import cv2
import numpy as np

CAMERAS = ("overlook_camera", "left_camera", "right_camera")
GRIPPER_GUARD = (-0.01, 0.054)  # GenManip's invalid-state band around 0 .. 0.044 m (as OpenWAM's mock)


def encode_numpy(array):
    array = np.ascontiguousarray(array)
    return {"type": "numpy_array", "dtype": str(array.dtype), "shape": array.shape,
            "data": base64.b64encode(array.tobytes()).decode("utf-8")}


def serialize_data(data):
    if isinstance(data, np.ndarray):
        return encode_numpy(data)
    if isinstance(data, (list, tuple)):
        return [serialize_data(item) for item in data]
    if isinstance(data, dict):
        return {key: serialize_data(value) for key, value in data.items()}
    return data


def check_action(action):
    """What GenManip's step does with the dict (env.py step, utils.py parse_embodiment_action): an error here is the
    server's HTTP 500."""
    if action.get("control_type") != "ee_pose" or action.get("is_rel") is not False:
        raise ValueError("EBench lift2 takes absolute ee_pose actions")
    arms = action.get("action")
    if not isinstance(arms, (list, tuple)) or len(arms) != 2:
        raise ValueError("one (position, orientation, fingers) entry per arm")
    for position, orientation, fingers in arms:
        combined = position + orientation  # GenManip concatenates the two lists before IK
        if len(combined) != 7 or not all(isinstance(v, float) for v in combined) or not np.isfinite(combined).all():
            raise ValueError(f"pose must be 7 finite floats, got {combined!r}")
        if not abs(float(np.linalg.norm(orientation)) - 1.0) <= 0.05:
            raise ValueError("orientation is not a unit quaternion")
        if len(fingers) != 2 or not all(GRIPPER_GUARD[0] <= float(v) <= GRIPPER_GUARD[1] for v in fingers):
            raise ValueError(f"fingers out of range: {fingers!r}")
    base = action.get("base_motion", [0.0, 0.0, 0.0])
    if len(base) != 3 or not np.isfinite(np.asarray(base, dtype=float)).all():
        raise ValueError("base_motion must be 3 finite numbers")
    if action.get("base_is_rel", True) is not True:
        raise ValueError("the fixture robot takes relative base motion only")


class IsaacWorker:
    def __init__(self, pool):
        self.pool = pool
        self.done = True

    def reset(self, task_seed, config, default_config=None):
        if default_config is not None:
            self.default_config = default_config
        self.task, self.seed = config["task_name"], task_seed
        meta_info = Path(self.default_config["TASKS_DIR"]) / self.task / task_seed / "meta_info.pkl"
        self.instruction = pickle.loads(meta_info.read_bytes())["task_data"]["instruction"]
        self.num_steps = int(config["num_steps"])
        offset = 0.01 * int(task_seed)
        self.left = np.array([0.30 + offset, 0.20, 0.25], np.float32)
        self.right = np.array([0.30, -0.20, 0.25], np.float32)
        self.left_q = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        self.right_q = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        self.fingers = np.full(4, 0.044, np.float32)
        self.base = np.zeros(3, np.float32)
        self.t, self.done, self.score = 0, False, 0.0
        self.result_dir = Path(self.default_config["EVAL_RESULT_DIR"]) / self.pool.benchmark_id / \\
            self.pool.args.run_id / self.task / task_seed
        self.result_dir.mkdir(parents=True, exist_ok=True)
        return self.get_obs()

    def image(self, index):
        h, w = 48, 64
        grid = (np.arange(h * w * 3, dtype=np.int64).reshape(h, w, 3) // 7) % 32
        level = int(1000 * float(self.left[0])) + 3 * self.t + 40 * index
        return ((grid + level) % 256).astype(np.uint8)

    def get_obs(self):
        obs = {"instruction": self.instruction, "state.joints": np.zeros(12, np.float32),
               "state.gripper": self.fingers.copy(), "state.base": self.base.copy(),
               "state.ee_pose": [[self.left.copy(), self.left_q.copy()], [self.right.copy(), self.right_q.copy()]],
               "timestep": self.t, "reset": self.t == 0,
               "episode_id": str(os.path.join(self.pool.benchmark_id, self.pool.args.run_id, self.task, self.seed)),
               "robot_id": "lift2"}
        for index, camera in enumerate(CAMERAS):
            rgb = self.image(index)
            ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            obs[f"video.{camera}_view"] = {"type": "jpeg_bytes", "dtype": str(rgb.dtype), "shape": rgb.shape,
                                           "data": data.tobytes()}
        return serialize_data(obs)

    def step(self, action):
        if self.done:
            return None, True, {"info": "Done"}
        check_action(action)
        (left_pos, left_q, left_f), (right_pos, right_q, right_f) = action["action"]
        self.left, self.right = np.asarray(left_pos, np.float32), np.asarray(right_pos, np.float32)
        self.left_q = (np.asarray(left_q, np.float64) / np.linalg.norm(left_q)).astype(np.float32)
        self.right_q = (np.asarray(right_q, np.float64) / np.linalg.norm(right_q)).astype(np.float32)
        self.fingers = np.asarray([*left_f, *right_f], np.float32)
        dx, dy, dyaw = (float(v) for v in action.get("base_motion", [0.0, 0.0, 0.0]))
        self.base = (self.base + np.array([np.clip(dx, -0.015, 0.015), np.clip(dy, -0.015, 0.015),
                                           np.deg2rad(np.clip(dyaw, -1.0, 1.0))])).astype(np.float32)
        self.t += 1
        time.sleep(STEP_SECONDS)
        score = 1.0 if SUCCESS_AFTER is not None and self.t >= SUCCESS_AFTER else 0.0
        done = score == 1.0 or self.t >= self.num_steps
        self.done = done
        self.score = score if score == 1.0 else (PARTIAL_SCORE if done else 0.0)
        return self.get_obs(), done, {"info": score}

    def post_episode_process(self):
        info = {"score": self.score, "success_rate": 1 if abs(self.score - 1) < 1e-6 else 0, "log_info": {}}
        (self.result_dir / "result_info.json").write_text(json.dumps(info), encoding="utf-8")
        return {"score": self.score, "finalize_payload": None}

    def abort_episode(self):
        self.done = True

    def close(self):
        pass
'''

CLIENT_INIT = '''__all__ = ["EvalClient", "deserialize_data", "fake_action", "StreamingEpisodeRecorder"]


def __getattr__(name: str):
    if name in {"EvalClient", "deserialize_data", "fake_action"}:
        from .eval_client import EvalClient, deserialize_data, fake_action

        return {"EvalClient": EvalClient, "deserialize_data": deserialize_data, "fake_action": fake_action}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
'''

EVAL_CLIENT = '''"""Fixture stand-in for genmanip-client 7a4b7aa src/genmanip_client/eval_client.py: the released EvalClient wire
(GET /docs health check; POST /kill JSON before every reset; pickled /reset, /reset_result polling until no worker is
reset_pending, pickled /step; the done rule; each episode result written under GENMANIP_RESULT_DIR) over the standard
library's HTTP client, with OpenCV's JPEG decoder instead of PyTurboJPEG and no background storage process."""
import base64
import json
import os
import pickle
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DEFAULT_STEP_TIMEOUT = 600
DEFAULT_RESET_TIMEOUT = 3000
DEFAULT_HEALTH_CHECK_TIMEOUT = 5.0
DEFAULT_RESET_POLL_INTERVAL = 1


def decode_jpeg(metadata):
    image = cv2.imdecode(np.frombuffer(metadata["data"], np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_numpy(metadata):
    array = np.frombuffer(base64.b64decode(metadata["data"]), dtype=np.dtype(metadata["dtype"]))
    return array.reshape(metadata["shape"])


def deserialize_data(data):
    if isinstance(data, dict) and "type" in data:
        if data["type"] == "numpy_array":
            return decode_numpy(data)
        if data["type"] == "jpeg_bytes":
            return decode_jpeg(data)
        if data["type"] in ("tensor", "image"):
            raise RuntimeError(f"fixture client: {data['type']} payloads are not used by EBench")
    if isinstance(data, (list, tuple)):
        return [deserialize_data(item) for item in data]
    if isinstance(data, dict):
        return {key: deserialize_data(value) for key, value in data.items()}
    return data


def _call(method, url, *, data=None, json_body=None, headers=None, params=None, timeout=None):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    headers = dict(headers or {})
    if json_body is not None:
        data = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(f"HTTP request to server failed: {error}") from error


class EvalClient:
    def __init__(self, base_url, worker_ids=["0"], save_result=True, save_process=True, fps=30, cam_order=None,
                 robot_id=None, step_timeout=DEFAULT_STEP_TIMEOUT, reset_timeout=DEFAULT_RESET_TIMEOUT, run_id="",
                 verbose=True, token=None, frame_save_interval=0, plot_on_episode_end=False):
        self.verbose = verbose
        self.base_url = base_url.rstrip("/")
        self.step_timeout, self.reset_timeout, self.run_id = step_timeout, reset_timeout, run_id
        self.log_dir = str(Path(os.environ.get("GENMANIP_RESULT_DIR", "client_results")).expanduser().resolve())
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        self.worker_ids = worker_ids
        self._auth_headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._health_check()
        self.save_result, self.save_process = save_result, save_process
        self.step_count = 0
        print(f"-> Connected to server: {base_url}; workers {self.worker_ids}", flush=True)

    def _build_headers(self, extra=None):
        headers = dict(self._auth_headers)
        if self.run_id:
            headers["run_id"] = self.run_id
        headers.update(extra or {})
        return headers

    def _build_params(self, extra=None):
        params = {"run_id": self.run_id} if self.run_id else {}
        params.update(extra or {})
        return params

    def _health_check(self, timeout=DEFAULT_HEALTH_CHECK_TIMEOUT):
        status, _ = _call("GET", f"{self.base_url}/docs", headers=self._build_headers(),
                          params=self._build_params(), timeout=timeout)
        if status != 200:
            raise RuntimeError(f"Server health check failed with status {status}")

    def _binary(self, route, payload, timeout):
        status, body = _call("POST", f"{self.base_url}{route}", data=pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL),
                             headers=self._build_headers({"Content-Type": "application/octet-stream"}),
                             params=self._build_params(), timeout=timeout)
        if status != 200:
            raise RuntimeError(f"HTTP error from server on {route}: {status} - {body[:500]!r}")
        result = pickle.loads(body)
        if not isinstance(result, dict):
            raise ValueError(f"{route} response is not a dictionary")
        return result

    def close(self):
        self.kill_workers()
        print("Client closed.", flush=True)

    def kill_workers(self):
        status, body = _call("POST", f"{self.base_url}/kill", json_body={"data": {"worker_ids": self.worker_ids}},
                             headers=self._build_headers(), params=self._build_params(), timeout=60)
        if status != 200:
            raise RuntimeError(f"HTTP error on kill_workers: {status} - {body[:500]!r}")

    def reset(self):
        try:
            self.kill_workers()
        except RuntimeError as exc:
            print(f"! Pre-reset kill failed: {exc}", flush=True)
        obs_dict = self._binary("/reset", {"worker_ids": self.worker_ids}, self.reset_timeout)
        obs_dict = self._resolve_pending_resets(obs_dict)
        return deserialize_data(obs_dict)

    def _resolve_pending_resets(self, obs_dict):
        pending = {str(w) for w, data in obs_dict.items() if isinstance(data, dict) and data.get("reset_pending")}
        deadline = time.time() + self.reset_timeout
        merged = dict(obs_dict)
        while pending:
            if time.time() > deadline:
                raise RuntimeError(f"Timed out waiting for reset result after {self.reset_timeout}s")
            polled = self._binary("/reset_result", {"worker_ids": sorted(pending)}, self.reset_timeout)
            for worker_id, worker_data in polled.items():
                merged[str(worker_id)] = worker_data
                if isinstance(worker_data, dict) and not worker_data.get("reset_pending"):
                    pending.discard(str(worker_id))
            if pending:
                time.sleep(DEFAULT_RESET_POLL_INTERVAL)
        return merged

    def _step_single(self, action_dict):
        obs_dict = self._binary("/step", action_dict, self.step_timeout)
        self.step_count += 1
        obs_dict = self._resolve_pending_resets(obs_dict)
        done = self.handle_done(obs_dict)
        obs = deserialize_data(obs_dict)
        self._record_episode_results(obs)
        return obs, done

    def step(self, action_input):
        if isinstance(action_input, list):
            raise ValueError("fixture client: action chunks are not used by the EBench bridge")
        if not isinstance(action_input, dict):
            raise ValueError("Single-step input must be dict[worker_id -> action]")
        return self._step_single(action_input)

    def handle_done(self, data):
        for worker_id, wobs in data.items():
            if wobs.get("reset_pending") or wobs.get("lock_lost"):
                continue
            if wobs["obs"] is not None and wobs["obs"]["reset"]:
                print(f"Episode Result: {wobs['metric']}", flush=True)
        if all(data[w]["metric"] is not None for w in self.worker_ids) and \\
                all(data[w]["obs"] is None for w in self.worker_ids):
            print(f"Final Evaluation Result: {[data[w]['metric'] for w in self.worker_ids]}", flush=True)
            return True
        return False

    def _record_episode_results(self, obs):
        for worker_id, wdata in obs.items():
            result = wdata.get("episode_result")
            if not self.save_result or not isinstance(result, dict):
                continue
            episode_dir = Path(self.log_dir) / str(result["episode_id"])
            episode_dir.mkdir(parents=True, exist_ok=True)
            (episode_dir / "result.json").write_text(json.dumps({"score": float(result["score"]),
                                                                 "sr": float(result["sr"])}), encoding="utf-8")


def fake_action(arm_type, gripper_type, control_type, chunk_size=1):
    raise NotImplementedError("fixture client")
'''

SUBMIT = '''"""Fixture stand-in for genmanip-client 7a4b7aa src/genmanip_client/submit.py (`gmp submit`): the released
status checks and job request (GET /status, POST /start_new_job {"data": {"config_path": [...], "run_id": ...}}) and
exit codes over the standard library's HTTP client."""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import datetime

DEFAULT_TIMEOUT = 30.0


def _call(method, url, body=None, timeout=DEFAULT_TIMEOUT):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(f"Cannot connect to server at {url}: {error}") from error


def get_server_status(base_url, timeout=DEFAULT_TIMEOUT, headers=None, params=None):
    status, body = _call("GET", f"{base_url}/status", timeout=timeout)
    if status != 200:
        raise RuntimeError(f"Server returned status {status}: {body!r}")
    return json.loads(body).get("data", {})


def start_job(base_url, config_paths, run_id=None, timeout=DEFAULT_TIMEOUT):
    status, body = _call("POST", f"{base_url}/start_new_job",
                         {"data": {"config_path": config_paths, "run_id": run_id}}, timeout)
    if status != 200:
        raise RuntimeError(f"Failed to start job: {status} - {body!r}")


def print_status(status):
    print(f"Status: {status.get('status')} benchmark {status.get('benchmark_id')} run {status.get('run_id')} "
          f"{status.get('completed_episodes')}/{status.get('total_episodes')}", flush=True)


def build_argparser():
    parser = argparse.ArgumentParser(prog="gmp submit", description="Submit evaluation jobs to GenManip eval server")
    parser.add_argument("config_paths", nargs="+")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8087)
    return parser


def run_submit(args):
    base_url = f"http://{args.host}:{args.port}"
    try:
        status = get_server_status(base_url)
    except RuntimeError as e:
        print(f"Error: {e}", flush=True)
        return 1
    current, active, previous = status.get("status", "idle"), status.get("active_workers", []), status.get("run_id")
    if current == "running" and active:
        print(f"Error: Job is running with active workers: {active}", flush=True)
        return 1
    if current == "complete" and args.run_id == previous:
        print_status(status)
        return 0
    run_id = args.run_id if args.run_id is not None else datetime.now().strftime("%Y-%m-%d_%H_%M_%S_%f")
    try:
        start_job(base_url, args.config_paths, run_id)
        print("Job started successfully!", flush=True)
        print_status(get_server_status(base_url))
        return 0
    except RuntimeError as e:
        print(f"Error: {e}", flush=True)
        return 1


def main(argv=None):
    return run_submit(build_argparser().parse_args(argv))
'''

OPENWAM_SERVER = '''"""Fake openwam.deploy.server for EBench: the real module's main / build_server_from_config / PolicyServer.run and
WebSocket protocol, and fa431ec's sync executor (a chunk of num_frames - 1 rows is generated from the observation when
the buffer is empty, one row is popped per request, RESET empties the buffer), with a deterministic stand-in for the
model. It loads no weights. As in the real module, the engine is built once and each PolicyServer(engine, cfg) keeps
its own buffer, so a shared service (oeh_eval.shared_openwam's official flavor) can serve several sessions from it."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import yaml

OBS, RESET, PING = "obs", "reset", "ping"
ACTION, RESET_ACK, PONG, ERROR = "action", "reset_ack", "pong", "error"
ERR_UNKNOWN_TYPE, ERR_OBS_VALIDATION, ERR_INTERNAL = "unknown_message_type", "obs_validation_error", "internal_error"
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class ObsValidationError(ValueError):
    pass


def _load_deploy_yaml(config_path=None):
    project_root = Path(__file__).resolve().parent.parent.parent
    path = Path(config_path) if config_path else project_root / "configs" / "deploy.yaml"
    return yaml.safe_load(path.read_text())


class Engine:
    """The stand-in model: a chunk of `rows` RAW-23 rows from one observation."""

    def __init__(self, rows):
        self.rows = rows

    def generate(self, obs):
        # RAW-23 [L xyz, L rot6d, L grip, R xyz, R rot6d, R grip, base]: from the observed proprio, row k moves the
        # left wrist k * 2 mm in x (plus a trace of the images) and the right wrist k mm in z; the base 4 mm and
        # 0.25 deg per step.
        state = [float(v) for v in obs["state"]]
        image = hashlib.sha256(json.dumps(obs["images"], sort_keys=True).encode()).digest()[0] / 255.0
        chunk = []
        for k in range(1, self.rows + 1):
            action = list(state)
            action[0] += 0.002 * k + image * 1e-4
            action[12] += 0.001 * k
            action[20:23] = [0.004, 0.0, 0.25]
            chunk.append(action)
        return chunk


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg, self.buffer, self.generated = engine, cfg, [], 0
        events = os.environ.get("OEH_EVAL_EVENTS")
        self.wire = Path(events).parent / "fake-server-wire.jsonl" if events else None

    def _log(self, message):
        if self.wire is not None:
            body = json.dumps(message, sort_keys=True).encode()
            with self.wire.open("a") as stream:
                stream.write(json.dumps({"type": message.get("type"), "sha256": hashlib.sha256(body).hexdigest(),
                                         "state": message.get("state")}) + "\\n")

    def predict(self, obs):
        if not self.buffer:
            self.generated += 1
            self.buffer = self.engine.generate(obs)
        return {"action": self.buffer.pop(0), "step": self.generated, "latency_ms": 0.0}

    def reset(self):
        self.buffer.clear()

    def _init_policy(self):
        self.reset()

    def _ckpt_contract(self):
        return {"representation": "eef"}

    def shutdown(self):
        pass

    def run(self, host="0.0.0.0", port=8848):
        import websockets

        async def ws_handler(websocket):
            async for message in websocket:
                data = json.loads(message)
                self._log(data)
                kind = data.get("type", "obs")
                if kind == "reset":
                    self.reset()
                    await websocket.send(json.dumps({"type": "reset_ack"}))
                elif kind == "obs":
                    result = self.predict(data)
                    result["type"] = "action"
                    await websocket.send(json.dumps(result))
                elif kind == "ping":
                    await websocket.send(json.dumps({"type": "pong", **self._ckpt_contract()}))
                else:
                    await websocket.send(json.dumps({"type": "error", "code": "unknown_message_type"}))

        async def serve():
            async with websockets.serve(ws_handler, host, port, max_size=32 * 1024 * 1024, ping_interval=None):
                print(f"fake OpenWAM server on ws://{host}:{port}", flush=True)
                await asyncio.Future()

        asyncio.run(serve())


def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
    directory = Path(ckpt_dir)
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")
    name = ckpt_name or sorted(p.name for p in directory.glob("checkpoint_step_*.safetensors"))[-1]
    checkpoint_cfg = yaml.safe_load((directory / "config.yaml").read_text())
    # merge_deploy_cfg with deploy.yaml's inference_horizon null: the checkpoint's whole chunk.
    rows = int(checkpoint_cfg["dataloader"]["num_frames"]) - 1
    merged = dict(cfg)
    merged["loaded_checkpoint"] = {"dir": str(directory), "name": name, "device": device}
    return PolicyServer(engine=Engine(rows), cfg=merged)


def _build_argparser():
    """The real parser's flags, destinations and defaults (fa431ec)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--denoise-steps", type=int, default=None, dest="denoise_steps")
    parser.add_argument("--denoise-mode", type=str, choices=["sync", "async"], default=None, dest="denoise_mode")
    parser.add_argument("--lead-modality", type=str, choices=["action", "video"], default=None, dest="lead_modality")
    parser.add_argument("--variance-shift-alpha", type=float, default=None, dest="variance_shift_alpha")
    parser.add_argument("--linear-offset", type=float, default=None, dest="linear_offset")
    parser.add_argument("--compile-enabled", type=lambda value: value.lower() == "true", default=None)
    parser.add_argument("--inference-mode", choices=("sync", "async"), default=None, dest="inference_mode")
    parser.add_argument("--inference-horizon", type=int, default=None, dest="inference_horizon")
    parser.add_argument("--inference-delay-steps", type=int, default=None, dest="inference_delay_steps")
    parser.add_argument("overrides", nargs="*")
    return parser


def main(argv=None):
    args = _build_argparser().parse_args(argv)
    cfg = _load_deploy_yaml(args.config)
    ckpt_dir = args.ckpt_dir or cfg.get("checkpoint_path")
    device = args.device or str(cfg.get("device", "cuda"))
    server_cfg = cfg.get("server") or {}
    server = build_server_from_config(cfg=cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=args.ckpt_name)
    server.run(host=args.host or server_cfg.get("host", "0.0.0.0"), port=args.port or server_cfg.get("port", 8848))
'''

# OpenCV in PyTurboJPEG's place, for a bridge env whose PyTurboJPEG finds no libturbojpeg >= 3 (only the real-client
# mode on a host without the library; the pod loads conda-forge's, ops/pod/45_ebench.sh).
TURBOJPEG_SHIM = '''"""Test shim for PyTurboJPEG's TurboJPEG decode/encode through OpenCV (no libturbojpeg on this host)."""
import cv2
import numpy as np

TJPF_RGB = 0


class TurboJPEG:
    def __init__(self, lib_path=None):
        pass

    def decode(self, jpeg_buf, pixel_format=TJPF_RGB, **kwargs):
        image = cv2.imdecode(np.frombuffer(jpeg_buf, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def encode(self, img_array, quality=85, pixel_format=TJPF_RGB, **kwargs):
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return data.tobytes()
'''


def task_file(task_name: str, num_test: int, num_steps: int, physics_dt: float | None = None) -> str:
    """A task file in GenManip's shape: one evaluation config (the fields an EBench case reads, and a few others)."""
    lines = ["evaluation_configs:", f"  - task_name: {task_name}", f"    num_test: {num_test}",
             f"    num_steps: {num_steps}", "    robots:", "      - type: lift2", "    scene_usd: fixture.usda"]
    if physics_dt is not None:
        lines.insert(4, f"    physics_dt: {physics_dt}")
    return "\n".join(lines) + "\n"


def git_commit(root: Path) -> str:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def env_prefix(path: Path, python: str, *, pythonpath: tuple[Path, ...] = ()) -> Path:
    """An env prefix whose bin/python is `python`; `pythonpath` is what the env has installed beyond it."""
    (path / "bin").mkdir(parents=True)
    wrapper = path / "bin/python"
    extra = "".join(f'PYTHONPATH="{item}${{PYTHONPATH:+:$PYTHONPATH}}"; ' for item in reversed(pythonpath))
    wrapper.write_text(f'#!/bin/sh\n{extra}{"export PYTHONPATH; " if pythonpath else ""}exec "{python}" "$@"\n')
    wrapper.chmod(0o755)
    return path


def meta_info(instruction: str, seed: str) -> bytes:
    """A recorded layout as GenManip stores one (a pickle whose task_data names the instruction)."""
    return pickle.dumps({"task_data": {"instruction": instruction, "goal": [[f"fixture goal {seed}"]],
                                       "layout": {"apple": [0.6, 0.1 * int(seed), 0.8]}}}, protocol=4)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Host:
    base: Path
    genmanip: Path
    openwam: Path
    client: Path
    checkpoint: Path
    openwam_env: Path
    sim_env: Path
    bridge_env: Path
    commit: str
    client_commit: str
    panel: Path
    assets: Path
    meta_info_sha256: str
    num_steps: int
    turbojpeg_shim: bool = False

    @property
    def client_dir(self) -> Path:
        return self.openwam / "benchmarks/ebench"

    @property
    def bridge(self) -> Path:
        return self.client_dir / "openwam2ebench_interface.py"

    @property
    def wire(self) -> list[dict]:
        path = self.genmanip / "saved/fixture-wire.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def fixture_case(num_steps: int) -> dict:
    return {"case_id": CASE_ID, "role": "pilot", "domain": "PnP", "category": "PnP", "split": "val_train",
            "track": "mobile_manip", "family": FAMILY, "config_path": CONFIG_PATH, "task_name": TASK_NAME,
            "genmanip_seed": SEED, "seed": int(SEED), "native_step_limit": num_steps, "physics_dt": 1 / 30}


def _bridge_python(client_python: str | None) -> tuple[str, bool]:
    """The bridge env's interpreter, and whether its PyTurboJPEG needs the OpenCV shim (no libturbojpeg >= 3)."""
    python = client_python or sys.executable
    if not client_python:
        return python, False
    probe = subprocess.run([python, "-c", "from turbojpeg import TurboJPEG; TurboJPEG()"], capture_output=True)
    return python, probe.returncode != 0


def build(base: Path, *, success_after: int | None = 8, partial_score: float = 0.5, num_steps: int = 40,
          lose_lock_at: int | None = None, step_seconds: float = 0.0, chunk_rows: int = 4,
          client_root: Path | None = None, client_python: str | None = None) -> Host:
    """`client_root`: a real genmanip-client checkout (with `client_python`, an interpreter that has its
    dependencies) instead of the fixture client."""
    base = Path(base).resolve()
    genmanip, openwam = base / "GenManip", base / "OpenWAM"
    knobs = (f"SUCCESS_AFTER = {success_after!r}\nPARTIAL_SCORE = {partial_score!r}\n"
             f"STEP_SECONDS = {step_seconds!r}\n")
    worker_doc = ('"""Fixture stand-in for GenManip\'s IsaacWorker and its episode (env.py): a lift2 robot whose arms '
                  'reach each\ncommanded end-effector pose exactly, fingers at their targets, the base moved by '
                  'GenManip\'s clipped relative\nbase_motion; GenManip\'s observation keys and encodings. Score 1 after '
                  'SUCCESS_AFTER native steps, else PARTIAL_SCORE\nat the task\'s num_steps."""\n')
    pool_doc = ('"""Fixture stand-in for GenManip 1958e37 genmanip/core/evaluator/isaac_worker_pool.py: the released '
                'job, reset and\nstep protocol with in-process workers instead of Ray actors. LOSE_LOCK_AT: the native '
                'step at which the worker\'s\nepisode lock is lost (the released requeue path)."""\n')
    files = {
        ".gitignore": "__pycache__\n/saved\nlogs/\nclient_results/*\n",
        "ray_eval_server.py": RAY_SERVER,
        "genmanip/__init__.py": "", "genmanip/core/__init__.py": "", "genmanip/core/evaluator/__init__.py": "",
        "genmanip/core/evaluator/eval_server.py": EVAL_SERVER,
        "genmanip/core/evaluator/isaac_worker_pool.py": pool_doc + f"LOSE_LOCK_AT = {lose_lock_at!r}\n" + POOL,
        "genmanip/core/evaluator/progress_manager.py": PROGRESS,
        "genmanip/core/evaluator/isaac_worker.py": worker_doc + knobs + WORKER,
        "genmanip/extensions/robots/default/r5a/lift2.py": LIFT2,
        "configs/miscs/anygrasp.yml": "default: {}\nlocal: {}\n",
        f"configs/tasks/{CONFIG_PATH}.yml": task_file(TASK_NAME, 2, num_steps),
        f"configs/tasks/{TABLE_TOP[0]}.yml": task_file(TABLE_TOP[1], 1, 30, 0.0166666667),
        f"configs/tasks/{LONG_HORIZON[0]}.yml": task_file(LONG_HORIZON[1], 3, 50),
    }
    for path in ("genmanip/core/evaluator/env.py", "genmanip/core/evaluator/utils.py",
                 "genmanip/core/robot/dualarm_manip.py", "genmanip/core/scene/scene_config.py"):
        files[path] = PLACEHOLDER.format(path=path)
    # The generalist split lists, nested as GenManip's are (split -> track -> task files).
    for split, items in (("val_train", [CONFIG_PATH]), ("val_unseen", [LONG_HORIZON[0]]),
                         ("test_mini", [TABLE_TOP[0]])):
        tracks = sorted({item.split("/")[1] for item in items})
        files[f"configs/tasks/ebench/generalist/{split}/{split}.json"] = json.dumps(
            [f"ebench/{track}/{split}/{split}.json" for track in tracks], indent=4) + "\n"
        for track in tracks:
            files[f"configs/tasks/ebench/{track}/{split}/{split}.json"] = json.dumps(
                [f"{item}.yml" for item in items if item.split("/")[1] == track], indent=4) + "\n"
    for name, text in files.items():
        (genmanip / name).parent.mkdir(parents=True, exist_ok=True)
        (genmanip / name).write_text(text, encoding="utf-8")
    commit = git_commit(genmanip)
    # EBench-Assets (untracked, as GenManip's /saved is): the cuRobo configuration and URDF the review bounds come from,
    # and each seed's recorded layout.
    saved = {"saved/assets/miscs/curobo/R5a/r5a_left_arm.yml": CUROBO.encode(),
             "saved/assets/robots/r5a/r5a_fixture.urdf": URDF.encode()}
    for task, count, instruction in ((TASK_NAME, 2, INSTRUCTION), (TABLE_TOP[1], 1, "Install the gear."),
                                     (LONG_HORIZON[1], 3, "Put the bottle away.")):
        for index in range(count):
            saved[f"saved/tasks/{task}/{index:03d}/meta_info.pkl"] = meta_info(instruction, f"{index:03d}")
    for name, data in saved.items():
        (genmanip / name).parent.mkdir(parents=True, exist_ok=True)
        (genmanip / name).write_bytes(data)

    shutil.copytree(FIXTURES / "OpenWAM", openwam, ignore=shutil.ignore_patterns("__pycache__"))
    for name, text in {"openwam/__init__.py": "", "openwam/deploy/__init__.py": "",
                       "openwam/deploy/server.py": OPENWAM_SERVER}.items():
        (openwam / name).parent.mkdir(parents=True, exist_ok=True)
        (openwam / name).write_text(text, encoding="utf-8")

    if client_root is None:
        client = base / "genmanip-client"
        for name, text in {"src/genmanip_client/__init__.py": CLIENT_INIT,
                           "src/genmanip_client/eval_client.py": EVAL_CLIENT,
                           "src/genmanip_client/submit.py": SUBMIT,
                           "src/genmanip_client/vis_utils.py": '"""Fixture placeholder (no license to vendor)."""\n',
                           "pyproject.toml": '[project]\nname = "genmanip-client"\nversion = "0.2.0"\n'}.items():
            (client / name).parent.mkdir(parents=True, exist_ok=True)
            (client / name).write_text(text, encoding="utf-8")
        client_commit = git_commit(client)
    else:
        client = Path(client_root).resolve()
        client_commit = subprocess.check_output(["git", "-C", str(client), "rev-parse", "HEAD"], text=True).strip()

    checkpoint = base / "checkpoints" / CHECKPOINT
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.yaml").write_text(
        "# fixture: the fields the bridge verifies and the server reads, not a training config\n"
        f"dataloader:\n  type: ebench\n  action_mode: eef\n  unify_action: true\n  num_frames: {chunk_rows + 1}\n")
    (checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer, not statistics")
    (checkpoint / WEIGHTS).write_bytes(b"fixture weights, not a model")

    case = fixture_case(num_steps)
    panel = base / "task-panel.json"
    panel.write_text(json.dumps({"schema": "oeh.eval.task_panel.v1",
                                 "benchmarks": {"ebench": {"status": "frozen", "cases": [case]}}}))
    assets = base / "ebench-asset-fingerprint.json"
    assets.write_text(json.dumps([{"root": str(genmanip / tree), "files": 1, "tree_sha256": "fixture"}
                                  for tree in ("saved/assets", "saved/tasks")]))
    python, shim = _bridge_python(client_python)
    paths = [client / "src"]
    if shim:
        shims = base / "shims"
        shims.mkdir()
        (shims / "turbojpeg.py").write_text(TURBOJPEG_SHIM, encoding="utf-8")
        paths.insert(0, shims)
    return Host(base, genmanip, openwam, client, checkpoint, env_prefix(base / "envs/openwam", sys.executable),
                env_prefix(base / "envs/genmanip", sys.executable),
                env_prefix(base / "envs/ebench", python, pythonpath=tuple(paths)), commit, client_commit, panel,
                assets, sha(genmanip / f"saved/tasks/{TASK_NAME}/{SEED}/meta_info.pkl"), num_steps, shim)


def weight_set(host: Host) -> str:
    return hashlib.sha256(sha(host.checkpoint / WEIGHTS).encode()).hexdigest()


TEACHER_MODEL = "synthetic-teacher"


def condition(host: Host, kind: str, *, policy_config: Path | None = None) -> dict:
    row = {
        "display_name": {"openwam_direct": "OpenWAM-alpha direct", "oeh": "OpenWAM-alpha through OEH review"}[kind],
        "policy": {"kind": kind, "dir": str(host.client_dir), "env": str(host.openwam_env),
                   "checkpoint_name": f"{CHECKPOINT}-fixture", "checkpoint_dir": str(host.checkpoint),
                   "eval_env": str(host.bridge_env)},
        "model": {"model_id": f"{CHECKPOINT} (fixture bytes)", "checkpoint_sha256": weight_set(host),
                  "normalization_sha256": sha(host.checkpoint / "normalization_stats.npy")},
        "inputs": {"permitted_observations": ["vision", "state", "instruction"],
                   "action_fields": ["left_xyz", "left_quat_wxyz", "left_fingers", "right_xyz", "right_quat_wxyz",
                                     "right_fingers", "base_motion"],
                   "action_limits": {"native_action": "genmanip_ee_pose", "finite": True}},
        "budgets": {"max_chunk_steps": 1, "wall_seconds": 240, "server_ready_seconds": 60},
        "compute": {"concurrency": 1, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture",
                    "env_gpu_model": "fixture", "driver_version": "fixture", "simulator_version": "fixture",
                    "policy_env_identity": "fixture", "sim_env_identity": "fixture",
                    "bridge_env_identity": "fixture"},
        "configuration": {},
        "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"],
    }
    if kind == "oeh":
        row["policy"]["endpoint"] = "in the bridge client (oeh_policy.ebench_entry)"
        row["configuration"] = {"policy_config": str(policy_config)}
        row["model"].update(teacher_model_id=TEACHER_MODEL, teacher_provider="fixture Responses API",
                            teacher_inputs=["cam_overlook", "cam_left_wrist", "cam_right_wrist", "ee_state"],
                            usage_source="Responses API usage")
        row["evidence_requirements"] += ["executed_actions", "oeh_admission", "oeh_receipt"]
    return row


def campaign(host: Host, conditions: dict, path: Path, *, comparisons: list | None = None,
             settings: dict | None = None, panel_edit=None) -> Path:
    panel = json.loads(host.panel.read_text())
    if panel_edit is not None:
        panel_edit(panel["benchmarks"]["ebench"]["cases"][0])
    panel_path = path.with_name(path.stem + "-panel.json")
    panel_path.write_text(json.dumps(panel))
    case = panel["benchmarks"]["ebench"]["cases"][0]
    config = {"schema": "oeh.eval.campaign.v3", "adapter": "ebench", "split": "development",
              "benchmark_root": str(host.genmanip), "openwam_root": str(host.openwam), "seeds": [case["seed"]],
              "benchmark_settings": {"config_path": case["config_path"], "task_name": case["task_name"],
                                     "genmanip_seed": case["genmanip_seed"], "source_commit": host.commit,
                                     "client_root": str(host.client), "sim_env": str(host.sim_env),
                                     "native_step_limit": case["native_step_limit"], "physics_dt": 1 / 30,
                                     "request_timeout": 300.0, "sim_ready_seconds": 60, "genmanip_environment": {},
                                     "meta_info_sha256": host.meta_info_sha256, **(settings or {})},
              "assets": {str(host.assets): sha(host.assets)}, "conditions": conditions,
              "comparisons": comparisons or [],
              "task_panel": {"path": str(panel_path), "sha256": sha(panel_path), "case_id": case["case_id"]}}
    path.write_text(json.dumps(config, indent=2))
    return path


def review_block(teacher_url: str, key_file: Path, **extra) -> dict:
    """A review block for the fixture: the spec's timings shortened, a Responses API teacher whose key is in a file."""
    return {"call_seconds": 8, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
            "empty_candidate_holds": 3, "max_decisions": 0, "control_hz": 30.0, "task": FAMILY,
            "teacher": {"model": TEACHER_MODEL, "reasoning_effort": "high", "api_key_file": str(key_file),
                        "base_url": teacher_url, "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0],
                        "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}},
            **extra}


def key_file(base: Path) -> Path:
    path = base / "secrets" / "openai.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"OPENAI_API_KEY={KEY}\n")
    return path


def oeh_config(host: Host, output: Path, *, kernel: str, review: dict, **extra) -> Path:
    """Freeze the repository's EBench review template against the fixture host with the real freeze.

    Labelled synthetic (the fixture checkout is not the upstream commit). The review workspace is derived by
    `oeh_policy.ebench_bounds` from this host's lift2.py stand-in, cuRobo configuration and URDF."""
    from oeh_policy.ebench_freeze import freeze
    template = json.loads((REPOSITORY / "python/oeh-policy/examples/ebench-review.template.json").read_text())
    template.update(data_kind="synthetic", repository=str(REPOSITORY), kernel=kernel,
                    output=str(output.parent / f"{output.stem}-runtime"), model_id="synthetic-openwam-ebench-fixture",
                    native_step_limit=host.num_steps, max_chunk_steps=chunk_rows(host), wall_seconds=240,
                    decision_seconds=20, identity_paths=[], review=review, **extra)
    template["ebench"].update(
        root=str(host.genmanip), openwam_root=str(host.openwam), official_bridge_path=str(host.bridge),
        checkpoint_file=str(host.checkpoint / WEIGHTS),
        normalization_file=str(host.checkpoint / "normalization_stats.npy"),
        checkpoint_config=str(host.checkpoint / "config.yaml"),
        expected_checkpoint_sha256=sha(host.checkpoint / WEIGHTS),
        expected_normalization_sha256=sha(host.checkpoint / "normalization_stats.npy"),
        config_path=CONFIG_PATH, task_name=TASK_NAME, seed=SEED, physics_dt=1 / 30, send_state=True)
    source = output.with_name(output.stem + ".template.json")
    source.write_text(json.dumps(template))
    freeze(source, output)
    return output


def chunk_rows(host: Host) -> int:
    import yaml
    return int(yaml.safe_load((host.checkpoint / "config.yaml").read_text())["dataloader"]["num_frames"]) - 1


class FakeTeacher:
    """A Responses API endpoint answering each review packet with the next scripted decision (a function of the
    packet); GET /v1/models/<model> answers the runtime's preflight."""

    def __init__(self, script, delay: float = 0.0):
        self.script, self.delay, self.requests = script, delay, []
        teacher = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(200, {"id": self.path.rsplit("/", 1)[-1], "object": "model"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                teacher.requests.append(body)
                if teacher.delay:
                    time.sleep(teacher.delay)
                packet = teacher.latest_packet(body)
                index = len(teacher.requests)
                arguments = teacher.script[min(index - 1, len(teacher.script) - 1)](packet, body)
                self._send(200, {"id": f"resp_{index}", "status": "completed", "output": [
                    {"type": "reasoning", "id": f"rs_{index}", "encrypted_content": "opaque", "summary": []},
                    {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}",
                     "name": "robodojo_execute", "arguments": json.dumps(arguments), "status": "completed"}],
                    "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600},
                              "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 20},
                              "total_tokens": 1050}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    @staticmethod
    def latest_packet(body):
        for item in reversed(body["input"]):
            content = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") == "input_text" and part["text"].startswith('{"'):
                    data = json.loads(part["text"])
                    if "student_proposal" in data:
                        return data
        raise AssertionError("no packet in request")

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def assessment(first: bool = False) -> dict:
    return {"task_progress": {"verified_completed": [], "currently_attempting": "reach", "remaining": ["place"]},
            "current_subgoal": "reach the apple", "execution_status": "not_started" if first else "progressing",
            "execution_evidence": "views", "expected_next_intent": "approach", "predicted_next_intent": "approach",
            "intent_status": "aligned", "intent_evidence": "trajectory"}


def empty_fields(packet: dict) -> dict:
    arm = {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}
    target = {name: {"position": packet["current_eef"][name]["position"],
                     "quaternion_wxyz": packet["current_eef"][name]["quaternion_wxyz"], "gripper_closed": False}
              for name in ("left", "right")}
    return {"edit": {"left": dict(arm), "right": dict(arm)}, "target": target}


def student(packet: dict, body: dict) -> dict:
    """Execute OpenWAM's whole candidate chunk as it came."""
    return {"request_id": packet["request_id"], "mode": "student", "steps": packet["student_proposal"]["rows"],
            "reason": "aligned approach", **empty_fields(packet), "assessment": assessment(packet["decision"] == 0)}


def os_environ_without(*names: str) -> dict:
    return {key: value for key, value in os.environ.items() if key not in names}
