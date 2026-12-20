"""EBench campaigns through OpenWAM's released EBench bridge loop, end to end with stand-ins.

Each attempt runs for real: `oeh_eval.ebench_launch` starts the fake OpenWAM server, the GenManip stand-in server
(through `oeh_eval.ebench_sim`, which wraps the stand-in's worker pool exactly as it wraps GenManip's) and the bridge
client as subprocesses; the client submits the case's job (`gmp submit`) and runs the vendored pinned
`openwam2ebench_interface.py` `main`, which talks to the GenManip server over HTTP (pickled bodies) and to the OpenWAM
server over a real WebSocket. Only the simulator, the model and the envs are stand-ins (see ebench_fixture.py), and no
online service or token is involved. No fixture result is a benchmark result.

With OEH_TEST_GENMANIP_ROOT / OEH_TEST_GENMANIP_CLIENT_ROOT (checkouts at the pins) the stand-ins are compared with
the real sources, the released ProgressManager runs the case restriction and the committed instance listing is
regenerated; with OEH_TEST_GENMANIP_CLIENT_ROOT and OEH_TEST_EBENCH_PYTHON (an interpreter with genmanip-client's
dependencies) a campaign runs through the real genmanip-client.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from oeh_eval import campaign as campaign_module
from oeh_eval import ebench, ebench_client, ebench_launch, ebench_sim, runtime_config
from oeh_eval.benchmarks import REGISTRY
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.ebench_client import NATIVE_SCHEMA
from oeh_eval.registry import load_config

import ebench_fixture as fx
from test_shared_serving import L40S, ServiceHost

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
HAS_OEH_POLICY = importlib.util.find_spec("oeh_policy") is not None
# What the vendored OpenWAM bridge and the stand-ins import; oeh-eval itself needs none of it.
MISSING = [name for name in ("numpy", "yaml", "websockets", "cv2", "PIL") if importlib.util.find_spec(name) is None]
needs_client_deps = unittest.skipIf(MISSING, f"EBench bridge dependencies missing: {MISSING}")
GENMANIP_ROOT = os.environ.get("OEH_TEST_GENMANIP_ROOT")
CLIENT_ROOT = os.environ.get("OEH_TEST_GENMANIP_CLIENT_ROOT")
EBENCH_PYTHON = os.environ.get("OEH_TEST_EBENCH_PYTHON")
PANEL = fx.REPOSITORY / "python/oeh-eval/ops/panel"
LISTING = PANEL / "ebench-generalist-instances-1958e37.json"
MATCH = ["seed", "actual_layout"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_dir",
           "model.checkpoint_sha256", "model.normalization_sha256", "inputs", "budgets", "compute"]
DIRECT_ATTEMPT = f"oeheval-{ebench.campaign_task(fx.TASK_NAME)}-0-openwam_direct"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def module_from(path: Path, name: str):
    """A file loaded as a module under `name` (registered while it executes: dataclasses look their module up)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


def flags(source: str, function: str) -> dict:
    """Each `add_argument` in `function`: its option strings, destination, default and action."""
    node = next(item for item in ast.walk(ast.parse(source))
                if isinstance(item, ast.FunctionDef) and item.name == function)
    found = {}
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "add_argument":
            names = tuple(arg.value for arg in call.args)
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            long = next((name for name in names if name.startswith("--")), names[0])
            dest = ast.literal_eval(keywords["dest"]) if "dest" in keywords else long.lstrip("-").replace("-", "_")
            value = {"names": names, "default": ast.literal_eval(keywords["default"]) if "default" in keywords else None,
                     "action": ast.literal_eval(keywords["action"]) if "action" in keywords else None,
                     # a builtin converter by name; any other callable (a lambda, a helper) as "callable"
                     "type": (keywords["type"].id if isinstance(keywords["type"], ast.Name)
                              and keywords["type"].id in ("str", "int", "float") else "callable")
                     if "type" in keywords else None,
                     "nargs": ast.literal_eval(keywords["nargs"]) if "nargs" in keywords else None}
            found.setdefault(dest, []).append(value)
    return found


def methods(source: str, name: str) -> dict:
    """A class's methods and their positional parameter names."""
    node = next(item for item in ast.parse(source).body if isinstance(item, ast.ClassDef) and item.name == name)
    return {item.name: [arg.arg for arg in item.args.posonlyargs + item.args.args] for item in node.body
            if isinstance(item, ast.FunctionDef)}


@contextlib.contextmanager
def stand_in(root: Path):
    """The host's GenManip stand-in modules, imported in this process (fresh classes on every use)."""
    def purge():
        for name in [name for name in sys.modules if name == "genmanip" or name.startswith("genmanip.")]:
            del sys.modules[name]
    purge()
    sys.path.insert(0, str(root))
    try:
        from genmanip.core.evaluator import isaac_worker_pool, progress_manager
        yield isaac_worker_pool, progress_manager
    finally:
        sys.path.remove(str(root))
        purge()


def released_progress_manager(root: Path):
    """GenManip's own ProgressManager from a checkout (it needs only the standard library and filelock, which it
    imports but never uses at the pin; a stand-in module serves when filelock is not installed)."""
    stub = None
    if importlib.util.find_spec("filelock") is None:
        stub = types.ModuleType("filelock")
        stub.SoftFileLock, stub.Timeout = object, TimeoutError
        sys.modules["filelock"] = stub
    try:
        return module_from(Path(root) / "genmanip/core/evaluator/progress_manager.py",
                           "oeh_test_genmanip_progress_manager").ProgressManager
    finally:
        if stub is not None:
            del sys.modules["filelock"]


# ---------------------------------------------------------------- the vendored OpenWAM sources

class FixtureSourcesTest(unittest.TestCase):
    """The vendored upstream files are the pinned ones, byte for byte."""

    def test_vendored_sources_match_their_manifest(self):
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        self.assertEqual(list(manifest), ["OpenWAM"])
        for name, digest in manifest["OpenWAM"]["files"].items():
            self.assertEqual(fx.sha(fx.FIXTURES / "OpenWAM" / name), digest, name)
        pins = (fx.REPOSITORY / "python/oeh-eval/ops/pod/pins.env").read_text()
        self.assertEqual(manifest["OpenWAM"]["commit"], re.search(r"(?m)^PIN_XPL=([0-9a-f]{40})", pins).group(1))
        # The OpenWAM files every OpenWAM fixture shares are the same bytes as RoboTwin's.
        robotwin = json.loads((fx.FIXTURES.parent / "robotwin/MANIFEST.json").read_text())["OpenWAM"]["files"]
        shared = set(robotwin) & set(manifest["OpenWAM"]["files"])
        self.assertGreaterEqual(len(shared), 8)
        self.assertEqual({name: robotwin[name] for name in shared},
                         {name: manifest["OpenWAM"]["files"][name] for name in shared})

    def test_vendored_sources_match_the_pinned_checkout_when_available(self):
        root = os.environ.get("OEH_TEST_OPENWAM_ROOT")
        if not root:
            self.skipTest("set OEH_TEST_OPENWAM_ROOT for the upstream byte comparison")
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        for name in manifest["OpenWAM"]["files"]:
            if name == "LICENSE" and not (Path(root) / name).exists():
                continue  # sparse checkouts may leave the license out
            self.assertEqual((Path(root) / name).read_bytes(), (fx.FIXTURES / "OpenWAM" / name).read_bytes(), name)

    def test_the_fake_server_has_openwams_entry_points(self):
        real = (fx.FIXTURES / "OpenWAM/openwam/deploy/server.py").read_text()
        self.assertEqual(flags(fx.OPENWAM_SERVER, "_build_argparser"), flags(real, "_build_argparser"))
        tree = {node.name: node for node in ast.parse(real).body if isinstance(node, ast.FunctionDef)}
        fake = {node.name: node for node in ast.parse(fx.OPENWAM_SERVER).body if isinstance(node, ast.FunctionDef)}
        for name in ("build_server_from_config", "main"):
            self.assertEqual([arg.arg for arg in fake[name].args.args], [arg.arg for arg in tree[name].args.args])

    def test_pinned_bridge_facts_the_adapter_relies_on(self):
        bridge = (fx.FIXTURES / "OpenWAM/benchmarks/ebench/openwam2ebench_interface.py").read_text()
        # The client class is looked up at run time (the evaluator's hook replaces it in the package).
        self.assertIn("    from genmanip_client import EvalClient  # imported here: only needed at runtime", bridge)
        self.assertIn('logger.info("run complete: %d episodes, %d steps bridged", driver.episodes, driver.steps)',
                      bridge)
        self.assertIn("driver = EBenchOpenWAMDriver(south, send_state=not args.no_send_state)", bridge)
        self.assertIn("for attempt in range(args.client_reinit_retries):", bridge)  # 0: no reconnect, one episode
        self.assertIn('if dl.get("type") != "ebench" or dl.get("action_mode") != "eef":', bridge)
        self.assertIn('p.add_argument("--token", default="", help="Bearer token (online evaluation)")', bridge)
        parsed = flags(bridge, "build_parser")
        for dest in ("url", "token", "run_id", "worker_id", "south_host", "south_port", "request_timeout",
                     "ckpt_config", "client_reinit_retries", "no_send_state", "save_process"):
            self.assertIn(dest, parsed)
        # Its own default reconnects three times; the attempt passes 0 (ebench_client.bridge_argv).
        self.assertEqual(parsed["client_reinit_retries"][0]["default"], 3)
        self.assertEqual(parsed["token"][0]["default"], "")
        conversion = (fx.FIXTURES / "OpenWAM/benchmarks/utils/action_conversion.py").read_text()
        self.assertIn("def raw23_to_ebench_action(", conversion)
        config = (fx.FIXTURES / "OpenWAM/benchmarks/ebench/policy_config.yml").read_text()
        for line in ("request_timeout: 300", "send_state: true", "save_process: false", 'token: ""'):
            self.assertIn(line, config)

    def test_the_published_table_the_protocol_cites(self):
        readme = (fx.FIXTURES / "OpenWAM/benchmarks/ebench/README.md").read_text()
        self.assertIn("the generalist split is 794 instances", readme)
        self.assertIn("| TableTop SR | TableTop Score | PnP SR | PnP Score | LongHorizon SR | LongHorizon Score | "
                      "Overall SR | Overall Score |", readme)
        self.assertIn("| **OpenWAM-α** | WAM | <u>30.0</u> | <u>44.2</u> | **67.5** | **72.0** | **44.3** | **72.6** | "
                      "**49.4** | **64.7** |", readme)
        counts = json.loads(LISTING.read_text())["counts"]["by_category"]
        # The overall SR is the instance-weighted mean of the three categories' (the protocol's strata).
        overall = (counts["TableTop"] * 30.0 + counts["PnP"] * 67.5 + counts["LongHorizon"] * 44.3) / 794
        self.assertEqual(round(overall, 1), 49.4)


# ---------------------------------------------------------------- the GenManip and genmanip-client stand-ins

class StandInWireTest(unittest.TestCase):
    """The stand-ins speak the pinned wire; compared with the released sources when checkouts are given."""

    def genmanip(self, name):
        if not GENMANIP_ROOT:
            self.skipTest("set OEH_TEST_GENMANIP_ROOT (GenManip at the pin) to compare the stand-ins")
        root = Path(GENMANIP_ROOT)
        head = __import__("subprocess").check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        self.assertEqual(head, ebench.PINNED_GENMANIP_COMMIT)
        return (root / name).read_text(encoding="utf-8")

    def client(self, name):
        if not CLIENT_ROOT:
            self.skipTest("set OEH_TEST_GENMANIP_CLIENT_ROOT (genmanip-client at the pin) to compare the stand-ins")
        return (Path(CLIENT_ROOT) / "src/genmanip_client" / name).read_text(encoding="utf-8")

    def test_the_server_flags_are_ray_eval_servers(self):
        real = flags(self.genmanip("ray_eval_server.py"), "parse_args")
        self.assertEqual(flags(fx.RAY_SERVER, "parse_args"), real)
        for flag in ("--host", "--port", *ebench.SIM_FLAGS):  # what the launch passes
            self.assertTrue(any(flag in item["names"] for entries in real.values() for item in entries), flag)
        self.assertIsNone(real["num_steps"][0]["default"])  # the task file's num_steps stands

    def test_the_routes_are_eval_servers(self):
        tree = ast.parse(self.genmanip("genmanip/core/evaluator/eval_server.py"))
        table = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                     and getattr(node.targets[0], "id", None) == "route_config")
        real = tuple((ast.literal_eval(item.elts[0]), *ast.literal_eval(item.elts[2])) for item in table.elts)
        fake = ast.literal_eval(next(node.value for node in ast.parse(fx.EVAL_SERVER).body if isinstance(node, ast.Assign)
                                     and node.targets[0].id == "ROUTES"))
        self.assertEqual(fake, real)

    def test_every_stand_in_method_is_the_released_ones(self):
        """The wrapper replaces released methods and the stand-ins mirror them: each has a released counterpart
        with the same leading parameters."""
        for path, name, source in (("genmanip/core/evaluator/isaac_worker_pool.py", "IsaacWorkerPool", fx.POOL),
                                   ("genmanip/core/evaluator/progress_manager.py", "ProgressManager", fx.PROGRESS)):
            real = methods(self.genmanip(path), name)
            for method, parameters in methods(source, name).items():
                with self.subTest(cls=name, method=method):
                    self.assertIn(method, real)
                    self.assertEqual(real[method][:len(parameters)], parameters)
        released = self.genmanip("genmanip/core/evaluator/progress_manager.py")
        for attribute in ("lock", "config_list", "task_config_map", "task_seed_list", "task_num_test_list",
                          "result_list", "worker_to_task_map", "done"):  # what CaseProgress reads and sets
            self.assertIn(f"        self.{attribute}", released)

    def test_submit_and_the_client_are_genmanip_clients(self):
        self.assertEqual(flags(fx.SUBMIT, "build_argparser"), flags(self.client("submit.py"), "build_argparser"))
        real = self.client("eval_client.py")
        init = next(node for node in ast.walk(ast.parse(real)) if isinstance(node, ast.ClassDef)
                    and node.name == "EvalClient")
        init = next(node for node in init.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        fake = next(node for node in ast.walk(ast.parse(fx.EVAL_CLIENT)) if isinstance(node, ast.FunctionDef)
                    and node.name == "__init__")
        self.assertEqual([arg.arg for arg in fake.args.args], [arg.arg for arg in init.args.args])
        for route in ('"/docs"', "/kill", "/reset", "/reset_result", "/step"):
            self.assertIn(route.strip('"'), real)

    def test_the_case_restriction_runs_on_the_released_progress_manager(self):
        self.genmanip("genmanip/core/evaluator/progress_manager.py")
        manager = released_progress_manager(Path(GENMANIP_ROOT))
        with tempfile.TemporaryDirectory() as temp:
            host = fx.build(Path(temp) / "host")
            case = {"config_path": f"{fx.CONFIG_PATH}.yml", "task_name": fx.TASK_NAME, "seed": "001", "run_id": "run"}
            with stand_in(host.genmanip) as (pool_module, _):
                ebench_sim.restrict(pool_module.IsaacWorkerPool, manager, case, Path(temp) / "report.json")
                pool = pool_module.IsaacWorkerPool(argparse.Namespace(run_id=None, num_steps=None, save_process=False),
                                                   str(host.genmanip), world_size=1)
                pool.start_new_job("run", [case["config_path"]])
                progress = pool.progress_manager
                self.assertIsInstance(progress, manager)
                self.assertEqual((progress.task_seed_list, progress.task_num_test_list),
                                 ({fx.TASK_NAME: ["001"]}, {fx.TASK_NAME: 1}))
                config, seed = progress.get_next_task("0")  # the released lock file and all
                self.assertEqual((config["task_name"], seed), (fx.TASK_NAME, "001"))
                self.assertEqual(progress.get_next_task("1"), (None, None))
                result = progress.record_result("0", 0.5)
                self.assertEqual((result["seed"], result["score"], result["sr"]), ("001", 0.5, 0.0))
                self.assertEqual(progress.calculate_result(), {f"(1/1){fx.TASK_NAME}": {"score": 0.5, "sr": 0.0}})
                self.assertTrue(progress.check_finished())
                # The filesystem reconcile sees the case's seed only: seed 000's result is another case's.
                episode = progress.run_dir / fx.TASK_NAME
                for seed in ("000", "001"):
                    (episode / seed).mkdir(parents=True, exist_ok=True)
                    (episode / seed / "result_info.json").write_text(json.dumps({"score": 1.0}))
                self.assertTrue(progress.reconcile_task_state_from_filesystem())
                self.assertEqual(progress.result_list, {fx.TASK_NAME: {"001": 1.0}})


class CaseRestrictionTest(unittest.TestCase):
    """`oeh_eval.ebench_sim.restrict` on the stand-in pool: the job is the case's one seed and nothing else."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base / "host")
        self.case = {"config_path": f"{fx.CONFIG_PATH}.yml", "task_name": fx.TASK_NAME, "seed": "001",
                     "run_id": "run-1"}

    def pool(self, modules, case=None):
        pool_module, progress_module = modules
        ebench_sim.restrict(pool_module.IsaacWorkerPool, progress_module.ProgressManager, case or self.case,
                            self.base / "report.json")
        return pool_module.IsaacWorkerPool(argparse.Namespace(run_id=None, num_steps=None, save_process=False),
                                           str(self.host.genmanip), world_size=1)

    def test_the_job_queues_the_case_seed_as_a_task_of_one_test(self):
        with stand_in(self.host.genmanip) as modules:
            pool = self.pool(modules)
            pool.start_new_job("run-1", [self.case["config_path"]])
            report = json.loads((self.base / "report.json").read_text())
            self.assertEqual((report["queued"], report["num_test_counted"], report["num_test"]),
                             ({fx.TASK_NAME: ["001"]}, {fx.TASK_NAME: 1}, 2))
            self.assertEqual((report["benchmark_id"], report["run_id"], report["num_steps"], report["physics_dt"]),
                             ("ebench", "run-1", 40, None))  # no physics_dt in the file: GenManip's default
            self.assertEqual(report["meta_info_sha256"],
                             fx.sha(self.host.genmanip / f"saved/tasks/{fx.TASK_NAME}/001/meta_info.pkl"))
            self.assertEqual(report["result_info_dir"], str(self.host.genmanip / "saved/eval_results/ebench/run-1"
                                                             / fx.TASK_NAME / "001"))
            with self.assertRaisesRegex(ValueError, "already has one"):
                pool.start_new_job("run-1", [self.case["config_path"]])
            # Another seed's result on disk is not this case's: the scans see seed 001 only.
            other = Path(report["result_info_dir"]).parent / "000"
            other.mkdir(parents=True)
            (other / "result_info.json").write_text(json.dumps({"score": 1.0}))
            progress = pool.progress_manager
            self.assertFalse(progress.reconcile_task_state_from_filesystem())
            self.assertEqual(progress.task_seed_list, {fx.TASK_NAME: ["001"]})
            self.assertEqual(progress.get_status([])["total_episodes"], 1)

    def test_any_other_job_is_refused_before_it_starts(self):
        for change, message in (({"config_path": f"{fx.LONG_HORIZON[0]}.yml"}, "is not the case's"),
                                ({"run_id": "run-2"}, "is not the case's")):
            with self.subTest(change=change), stand_in(self.host.genmanip) as modules:
                pool = self.pool(modules)
                job = {**self.case, **change}
                with self.assertRaisesRegex(ValueError, message):
                    pool.start_new_job(job["run_id"], [job["config_path"]])
                self.assertIsNone(pool.progress_manager)
                self.assertFalse((self.base / "report.json").exists())

    def test_a_seed_outside_the_task_or_a_file_of_two_tasks_is_refused(self):
        with stand_in(self.host.genmanip) as modules:
            pool = self.pool(modules, {**self.case, "seed": "002"})
            with self.assertRaisesRegex(ValueError, "not one of"):
                pool.start_new_job("run-1", [self.case["config_path"]])
        double = self.host.genmanip / "configs/tasks/ebench/mobile_manip/val_train/double.yml"
        double.write_text(fx.task_file(fx.TASK_NAME, 2, 40) + fx.task_file("ebench/mobile_manip/other", 1, 40)
                          .replace("evaluation_configs:\n", ""))
        with stand_in(self.host.genmanip) as modules:
            pool = self.pool(modules, {**self.case, "config_path": "ebench/mobile_manip/val_train/double.yml"})
            with self.assertRaisesRegex(ValueError, "not exactly"):
                pool.start_new_job("run-1", ["ebench/mobile_manip/val_train/double.yml"])

    def test_the_wrapper_runs_from_the_checkout_only(self):
        with patch.object(sys, "argv", ["ebench_sim"]), self.assertRaisesRegex(SystemExit, "run from the GenManip"):
            ebench_sim.main(["--root", str(self.host.genmanip), "--report", str(self.base / "r.json"),
                             "--config-path", self.case["config_path"], "--task-name", fx.TASK_NAME, "--seed", "000",
                             "--run-id", "run", "--", "--port", "1"])


# ---------------------------------------------------------------- the instance listing

class ListingTest(unittest.TestCase):
    """ops/panel/list_ebench_instances.py reads the generalist splits as GenManip's job parser does."""

    @classmethod
    def setUpClass(cls):
        cls.lister = module_from(PANEL / "list_ebench_instances.py", "oeh_test_list_ebench_instances")

    def test_the_fixture_splits_are_listed_breadth_first_with_their_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            host = fx.build(Path(temp) / "host")
            data = self.lister.listing(host.genmanip)
            self.assertEqual(data["counts"], {"instances": 6, "by_split": {"test_mini": 1, "val_train": 2,
                                                                           "val_unseen": 3},
                                              "by_category": {"LongHorizon": 3, "PnP": 2, "TableTop": 1}})
            self.assertEqual(data["genmanip_head"], host.commit)
            files = {row["config_path"]: row for row in data["task_files"]}
            self.assertEqual(files[fx.TABLE_TOP[0]]["physics_dt"], 0.0166666667)
            self.assertEqual(files[fx.CONFIG_PATH]["physics_dt"], 1 / 30)
            self.assertEqual((files[fx.CONFIG_PATH]["category"], files[fx.LONG_HORIZON[0]]["category"]),
                             ("PnP", "LongHorizon"))
            self.assertIn("ebench/mobile_manip/val_train/val_train.json", data["split_files"])
            out, layouts = Path(temp) / "listing.json", Path(temp) / "layouts.json"
            self.lister.main(["--genmanip-root", str(host.genmanip), "--out", str(out), "--layouts", str(layouts)])
            first = out.read_bytes()
            self.lister.main(["--genmanip-root", str(host.genmanip), "--out", str(out)])
            self.assertEqual(out.read_bytes(), first)  # byte for byte the same from the same checkout
            record = json.loads(layouts.read_text())["layouts"]
            self.assertEqual(len(record), 6)
            self.assertEqual(record[f"{fx.TASK_NAME}/000"], host.meta_info_sha256)
            (host.genmanip / f"saved/tasks/{fx.TASK_NAME}/001/meta_info.pkl").unlink()
            with self.assertRaisesRegex(SystemExit, "1 recorded layouts missing"):
                self.lister.main(["--genmanip-root", str(host.genmanip), "--out", str(out), "--layouts",
                                  str(layouts)])

    def test_the_committed_listing_is_the_generalist_result_at_the_pin(self):
        data = json.loads(LISTING.read_text())
        self.assertEqual(data["genmanip_head"], ebench.PINNED_GENMANIP_COMMIT)
        self.assertEqual(data["counts"], {"instances": 794,
                                          "by_split": {"test_mini": 510, "val_train": 130, "val_unseen": 154},
                                          "by_category": {"LongHorizon": 267, "PnP": 310, "TableTop": 217}})
        families = {row["family"] for row in data["task_files"]}
        self.assertEqual(len(families), 26)
        for row in data["task_files"]:
            self.assertRegex(row["config_path"], ebench.CONFIG_PATH)
            self.assertEqual(row["config_path"].split("/")[2], row["split"])

    def test_the_committed_listing_regenerates_from_the_pinned_checkout(self):
        if not GENMANIP_ROOT:
            self.skipTest("set OEH_TEST_GENMANIP_ROOT (GenManip at the pin) to regenerate the listing")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "listing.json"
            self.lister.main(["--genmanip-root", GENMANIP_ROOT, "--out", str(out)])
            self.assertEqual(out.read_bytes(), LISTING.read_bytes())


# ---------------------------------------------------------------- the campaign config and its preflight

class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base / "host")
        for name, value in (("PINNED_GENMANIP_COMMIT", self.host.commit),
                            ("PINNED_CLIENT_COMMIT", self.host.client_commit)):
            patcher = patch.object(ebench, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def config(self, name="campaign.json", **kwargs):
        conditions = {"openwam_direct": fx.condition(self.host, "openwam_direct")}
        return load_config(fx.campaign(self.host, conditions, self.base / name, **kwargs))

    def test_the_registry_wires_ebench_to_this_adapter(self):
        entry = REGISTRY["ebench"]
        self.assertEqual((entry.status, entry.embodiment, entry.action_space, entry.openwam_folder),
                         ("wired", "dual_arm_mobile_ee", "ebench_ee", "ebench"))
        self.assertTrue(entry.review)
        config = self.config()
        self.assertIsInstance(config, ebench.EBenchConfig)
        self.assertEqual((config.task, config.seeds), ("mobile_manip.apple_to_fruit_bowl_val_train", (0,)))
        for name in ebench.EXECUTION_MODULES:
            self.assertTrue((Path(ebench.__file__).parent / f"{name}.py").is_file(), name)

    def test_the_campaign_binds_one_frozen_case_of_the_pinned_task_files(self):
        cases = {"source must be the unmodified pin": dict(settings={"source_commit": "0" * 40}),
                 "three-digit seed": dict(settings={"genmanip_seed": "0"}),
                 "no .yml": dict(settings={"config_path": fx.CONFIG_PATH + ".yml"}),
                 "on the config's track": dict(settings={"task_name": "ebench/table_top_manip/apple"}),
                 "differs from the frozen panel case": dict(settings={"native_step_limit": 30}),
                 "seeds must be exactly the frozen panel case seed": dict(
                     panel_edit=lambda case: case.update(genmanip_seed="001")),
                 "physics_dt must be a positive number": dict(settings={"physics_dt": 0}),
                 "genmanip_environment must map": dict(settings={"genmanip_environment": {"A B": "x"}}),
                 "meta_info_sha256 must be": dict(settings={"meta_info_sha256": "layout"})}
        for message, kwargs in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.config(**kwargs)

    def test_the_freeze_checks_the_checkouts_and_the_task_file(self):
        config = self.config()
        frozen = config.freeze_shared()
        self.assertEqual(frozen["task_settings"], {"task_name": fx.TASK_NAME, "num_test": 2, "num_steps": 40,
                                                   "physics_dt": 1 / 30})
        self.assertEqual(frozen["client_git_head"], self.host.client_commit)
        with self.assertRaisesRegex(ValueError, "differs from the task file's num_steps 40"):
            self.config("steps.json", settings={"native_step_limit": 30},
                        panel_edit=lambda case: case.update(native_step_limit=30)).freeze_shared()
        with self.assertRaisesRegex(ValueError, "not one of the task's 2 GenManip seeds"):
            self.config("seed.json", settings={"genmanip_seed": "002"},
                        panel_edit=lambda case: case.update(genmanip_seed="002", seed=2)).freeze_shared()
        with patch.object(ebench, "PINNED_CLIENT_COMMIT", "f" * 40), \
                self.assertRaisesRegex(ValueError, "not EBench's pin"):
            config.freeze_shared()
        (self.host.genmanip / "ray_eval_server.py").write_text("# edited\n")
        with self.assertRaisesRegex(ValueError, "tracked modifications"):
            config.freeze_shared()

    def test_preflight_names_what_the_condition_must_freeze(self):
        config = self.config()
        config.freeze_shared()

        def issues(edit=None, settings=None):
            condition = fx.condition(self.host, "openwam_direct")
            if edit:
                edit(condition)
            loaded = load_config(fx.campaign(self.host, {"openwam_direct": condition}, self.base / "pre.json",
                                             settings=settings))
            plan = AttemptPlan(DIRECT_ATTEMPT, "development", loaded.scenario(0, "openwam_direct"),
                               loaded.conditions["openwam_direct"], self.base / "attempt")
            return "; ".join(loaded.make_scenario().preflight(plan))

        self.assertEqual(issues(), "")
        self.assertIn("max_chunk_steps must be 1", issues(lambda c: c["budgets"].update(max_chunk_steps=32)))
        self.assertIn("only the review OEH condition has a teacher",
                      issues(lambda c: c["model"].update(teacher_model_id="t", teacher_provider="p",
                                                         teacher_inputs=["x"], usage_source="u")))
        self.assertIn("identities must be frozen", issues(lambda c: c["compute"].update(bridge_env_identity="FILL_")))
        self.assertIn("action fields must be GenManip's ee_pose layout",
                      issues(lambda c: c["inputs"].update(action_fields=["left_xyz"])))
        self.assertIn("sim_ready_seconds must be below wall_seconds", issues(settings={"sim_ready_seconds": 240}))
        self.assertIn("differs from meta_info_sha256", issues(settings={"meta_info_sha256": "0" * 64}))


class JudgeTest(unittest.TestCase):
    """GenManip's episode result as its server returned it decides; result_info.json, result.json, the case report
    and the runner log must agree with it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base / "host")
        with patch.object(ebench, "PINNED_GENMANIP_COMMIT", self.host.commit):
            self.config = load_config(fx.campaign(self.host, {"openwam_direct": fx.condition(self.host, "openwam_direct")},
                                                  self.base / "campaign.json"))
        self.plan = AttemptPlan(DIRECT_ATTEMPT, "development", self.config.scenario(0, "openwam_direct"),
                                self.config.conditions["openwam_direct"], self.base / "attempt")
        self.plan.output.mkdir()
        self.run = DIRECT_ATTEMPT + ".r0123abcd"
        self.config.runs[self.plan.attempt_id] = self.run

    def write(self, *, score=1.0, steps=8, run=None, info=None, job=None, report=None, log_steps=None, **native):
        run = run or self.run
        sr = 1.0 if abs(score - 1) < 1e-6 else 0.0
        episode = os.path.join("ebench", run, fx.TASK_NAME, fx.SEED)
        key = f"(1/1){fx.TASK_NAME}"
        data = {"schema": NATIVE_SCHEMA, "config_path": fx.CONFIG_PATH, "task_name": fx.TASK_NAME, "seed": fx.SEED,
                "run_id": run, "expected_episode_id": episode, "episode_id": episode, "cwd": str(self.host.openwam),
                "resets": [{"episode_id": episode, "timestep": 0, "reset": True, "robot_id": "lift2"}],
                "observations": steps, "observed_timesteps": {"first": 0, "last": steps - 1, "consecutive": True},
                "native_steps": steps,
                "terminal": {"done": True, "lock_lost": False, "obs_after": None, "metric": {key: {"score": score,
                                                                                                    "sr": sr}},
                             "episode_result": {"episode_id": episode, "task_name": fx.TASK_NAME, "seed": fx.SEED,
                                                "score": score, "sr": sr}}}
        for name, value in native.items():
            if name in data["terminal"]:
                data["terminal"][name] = value
            else:
                data[name] = value
        (self.plan.output / ebench_client.NATIVE_EPISODE).write_text(json.dumps(data))
        directory = ebench.run_dir(self.config, run) / fx.TASK_NAME / fx.SEED
        directory.mkdir(parents=True, exist_ok=True)
        case = {"config_path": f"{fx.CONFIG_PATH}.yml", "task_name": fx.TASK_NAME, "seed": fx.SEED, "run_id": run,
                "benchmark_id": "ebench", "num_steps": 40, "args_num_steps": None, "save_process": False,
                "queued": {fx.TASK_NAME: [fx.SEED]}, "num_test_counted": {fx.TASK_NAME: 1},
                "cwd": str(self.host.genmanip), "result_info_dir": str(directory),
                "meta_info_sha256": self.host.meta_info_sha256, **(report or {})}
        (self.plan.output / ebench.SIM_REPORT).write_text(json.dumps(case))
        (directory / "result_info.json").write_text(json.dumps(info or {"score": score, "success_rate": int(sr),
                                                                         "log_info": {}}))
        (ebench.run_dir(self.config, run) / "result.json").write_text(
            json.dumps(job or {key: {"score": score, "sr": sr}}))
        count = steps if log_steps is None else log_steps
        (self.plan.output / "runner.log").write_text(
            f"[openwam2ebench] episode 1 start\n[openwam2ebench] run complete: 1 episodes, {count} steps bridged\n")
        return directory / "result_info.json"

    def judge(self, result):
        return self.config.make_judge().read_native(self.plan, result)

    def clear(self):
        for path in (self.plan.output, self.host.genmanip / "saved/eval_results"):
            if path.exists():
                shutil.rmtree(path)
        self.plan.output.mkdir()

    def test_success_is_score_one_and_the_layout_is_the_seeds_recorded_scene(self):
        outcome = self.judge(self.write())
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score), (True, 1.0))
        self.assertEqual(outcome.actual_layout, f"{fx.TASK_NAME}/000@meta_info:{self.host.meta_info_sha256}")

    def test_a_partial_score_is_a_failure_that_keeps_its_score(self):
        outcome = self.judge(self.write(score=0.5, steps=40))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score), (False, 0.5))

    def test_inconsistent_or_missing_evidence_is_unjudged(self):
        key = f"(1/1){fx.TASK_NAME}"
        cases = {"native episode run_id": dict(run_id="another"),
                 "one GenManip episode": dict(resets=[]),
                 "did not end the job": dict(lock_lost=True),
                 "returned no episode result": dict(episode_result=None),
                 "is not GenManip's rule": dict(episode_result={"episode_id": "x", "score": 0.7, "sr": 1.0}),
                 "is not this one episode's": dict(metric={f"(1/2){fx.TASK_NAME}": {"score": 1.0, "sr": 1.0}}),
                 "outside 1 .. the task's num_steps": dict(steps=41),
                 "one consecutive observation": dict(observed_timesteps={"first": 0, "last": 7, "consecutive": False}),
                 "result_info.json (score": dict(info={"score": 0.0, "success_rate": 0}),
                 "the job's result.json": dict(job={key: {"score": 1.0, "sr": 1.0}, "*other": {}}),
                 "case report queued": dict(report={"queued": {fx.TASK_NAME: ["000", "001"]}}),
                 "case report args_num_steps": dict(report={"args_num_steps": 5}),
                 "runner log must show": dict(log_steps=7),
                 "not the frozen meta_info_sha256": dict(report={"meta_info_sha256": "0" * 64})}
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                self.clear()
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid)
                self.assertIn(reason, outcome.reason)
        self.clear()
        self.write()
        self.assertIn("result_info.json missing", self.judge(None).reason)
        (self.plan.output / ebench_client.NATIVE_EPISODE).unlink()
        self.assertIn("native-episode.json", self.judge(None).reason)

    def test_another_executions_result_is_never_read(self):
        result = self.write(run=DIRECT_ATTEMPT + ".rffffffff")
        outcome = self.judge(result)
        self.assertFalse(outcome.valid)
        self.assertIn("native episode run_id", outcome.reason)
        del self.config.runs[self.plan.attempt_id]
        self.assertIn(f"no execution of {DIRECT_ATTEMPT} was launched", self.judge(result).reason)


class LauncherTest(unittest.TestCase):
    def test_the_health_probe_is_a_direct_loopback_get_of_docs(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                seen.append(self.path)
                self.send_response(200 if self.path == "/docs" else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = ThreadingHTTPServer((ebench_launch.HOST, 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}):
                self.assertTrue(ebench_launch.sim_responds(server.server_port, 2.0))
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(seen, ["/docs"])
        self.assertFalse(ebench_launch.sim_responds(server.server_port, 0.5))  # nothing listens any more

    def test_the_client_sees_loopback_without_a_proxy_and_both_ports(self):
        env = ebench_launch.client_environment({"client": {"environment": {"A": "1"}, "unset": ["SECRET"]}},
                                               {"SECRET": "x", "PATH": "/bin"}, 1, 2)
        self.assertEqual((env["A"], env[ebench_client.SIM_PORT_ENV], env[ebench_client.POLICY_PORT_ENV]), ("1", "1", "2"))
        self.assertEqual((env["NO_PROXY"], env["no_proxy"]), ("127.0.0.1,localhost", "127.0.0.1,localhost"))
        self.assertNotIn("SECRET", env)

    def test_a_shared_sessions_host_reaches_the_bridge_unproxied(self):
        env = ebench_launch.client_environment({"client": {"environment": {}, "unset": []}}, {}, 1, 2,
                                               "pod-a.runpod.internal")
        self.assertEqual((env[ebench_client.POLICY_HOST_ENV], env["NO_PROXY"], env["no_proxy"]),
                         ("pod-a.runpod.internal", "127.0.0.1,localhost,pod-a.runpod.internal",
                          "127.0.0.1,localhost,pod-a.runpod.internal"))
        argv = ebench_client.bridge_argv({"run_id": "run", "request_timeout": 300.0, "ckpt_config": "/c.yaml"}, 7, 8,
                                         "pod-a.runpod.internal")
        self.assertEqual(argv[argv.index("--url") + 1], "http://127.0.0.1:7")  # GenManip stays with the attempt
        self.assertEqual(argv[argv.index("--south-host"):argv.index("--south-port") + 2],
                         ["--south-host", "pod-a.runpod.internal", "--south-port", "8"])

    def test_the_bridge_arguments_are_single_eval_shs_on_the_local_server(self):
        argv = ebench_client.bridge_argv({"run_id": "run", "request_timeout": 300.0, "ckpt_config": "/c.yaml"}, 7, 8)
        self.assertEqual(argv, ["--url", "http://127.0.0.1:7", "--run-id", "run", "--worker-id", "0", "--south-host",
                                "127.0.0.1", "--south-port", "8", "--request-timeout", "300.0", "--ckpt-config",
                                "/c.yaml", "--client-reinit-retries", "0"])
        self.assertNotIn("--token", argv)
        single = (fx.FIXTURES / "OpenWAM/benchmarks/ebench/single_eval.sh").read_text()
        self.assertIn("gmp submit", single)


# ---------------------------------------------------------------- end to end

@needs_client_deps
class EBenchCampaignTest(unittest.TestCase):
    """Real launcher, simulator wrapper, bridge client and pinned bridge loop; stand-in GenManip and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def host(self, **kwargs):
        host = fx.build(self.base / "host", **kwargs)
        for name, value in (("PINNED_GENMANIP_COMMIT", host.commit), ("PINNED_CLIENT_COMMIT", host.client_commit)):
            patcher = patch.object(ebench, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return host

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def review(self, host, teacher, name="review", **review):
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the OEH condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        return fx.oeh_config(host, self.base / f"{name}.frozen.json", kernel=KERNEL,
                             review=fx.review_block(teacher.url, fx.key_file(self.base), **review))

    def attempt(self, root, row):
        return root / "attempts" / row["attempt_id"]

    def assert_direct_completed(self, host, report, root, *, steps=8, score=1.0):
        row = report["attempts"][0]
        attempt = self.attempt(root, row)
        log = (attempt / "runner.log").read_text() if (attempt / "runner.log").exists() else ""
        self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
        self.assertEqual((row["native"]["success"], row["native"]["score"]), (score == 1.0, score))
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual(native["native_steps"], steps)
        return row, attempt, native

    def test_direct_condition_runs_the_released_bridge_and_is_judged_from_genmanips_result(self):
        host = self.host()
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row, attempt, native = self.assert_direct_completed(host, report, root)
        run = row["run_id"]
        self.assertRegex(run, rf"^{re.escape(row['attempt_id'])}\.r[0-9a-f]{{8}}$")
        episode = f"ebench/{run}/{fx.TASK_NAME}/000"
        self.assertEqual(row["native"]["actual_layout"], f"{fx.TASK_NAME}/000@meta_info:{host.meta_info_sha256}")
        self.assertEqual((native["episode_id"], native["instruction"], native["observations"]),
                         (episode, fx.INSTRUCTION, 8))
        key = f"(1/1){fx.TASK_NAME}"
        self.assertEqual(native["terminal"]["metric"], {key: {"score": 1.0, "sr": 1.0}})
        # GenManip's own records, under this execution's run id: the episode's result_info.json and the job's
        # result.json; the client's copy under GENMANIP_RESULT_DIR.
        results = host.genmanip / "saved/eval_results/ebench" / run
        self.assertEqual(json.loads((results / "result.json").read_text()), {key: {"score": 1.0, "sr": 1.0}})
        info = json.loads((results / fx.TASK_NAME / "000/result_info.json").read_text())
        self.assertEqual((info["score"], info["success_rate"]), (1.0, 1))
        client = json.loads((attempt / "genmanip-client" / episode / "result.json").read_text())
        self.assertEqual(client, {"score": 1.0, "sr": 1.0})
        self.assertEqual((attempt / "evidence/native_job_result").read_bytes(), (results / "result.json").read_bytes())
        case = json.loads((attempt / "evidence/genmanip_case_report").read_text())
        self.assertEqual((case["queued"], case["num_test"], case["run_id"]), ({fx.TASK_NAME: ["000"]}, 2, run))
        # The wire: the job submitted with gmp submit's JSON, then the released EvalClient's calls; never a token.
        wire = host.wire
        self.assertFalse(any(item["authorization"] for item in wire))
        routes = [(item["method"], item["route"]) for item in wire]
        start = routes.index(("POST", "/start_new_job"))
        self.assertEqual(routes[:start + 2], [("GET", "/docs"), ("GET", "/status"), ("POST", "/start_new_job"),
                                              ("GET", "/status")])
        self.assertEqual(routes[start + 2:start + 5], [("GET", "/docs"), ("POST", "/kill"), ("POST", "/reset")])
        self.assertEqual(routes.count(("POST", "/step")), 8)
        self.assertEqual(routes[-1], ("POST", "/kill"))  # client.close()
        self.assertEqual({item["content_type"] for item in wire if item["route"] in ("/reset", "/step",
                                                                                      "/reset_result")},
                         {"application/octet-stream"})
        self.assertEqual({item["run_id_header"] for item in wire[start + 2:]}, {run})
        # The evaluator's sidecar: one observation and one proposed action per native step; no judgment.
        events = rows(attempt / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind in ("observation", "action_proposed", "native_step_completed"):
            self.assertEqual(kinds.count(kind), 8, kind)
        self.assertNotIn("action_executed", kinds)  # no OEH receipt in condition 1
        self.assertEqual(kinds[:2], ["native_job_submitted", "native_episode_assigned"])
        observation = next(e["payload"] for e in events if e["kind"] == "observation")
        self.assertEqual(observation["fields"], ["instruction", "state", "vision"])
        self.assertEqual(set(observation["descriptor"]["vision"]), {"cam_overlook", "cam_left_wrist", "cam_right_wrist"})
        self.assertEqual({item["format"] for item in observation["files"]}, {"jpeg"})  # as GenManip sent them
        self.assertNotIn("policy_input_sha256", observation)
        sidecar = (attempt / "evidence/policy_events").read_text()
        for secret in ("episode_result", '"sr"', "result_info", "meta_info"):
            self.assertNotIn(secret, sidecar)
        # What the bridge ran with, recomputed by the client and compared with the campaign's freeze.
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual(env["differences"], [])
        effective = env["effective"]
        self.assertEqual((effective["online_token"], effective["url_host"], effective["client_reinit_retries"],
                          effective["save_process"], effective["send_state"], effective["request_timeout"]),
                         (False, "127.0.0.1", 0, False, True, 300.0))
        self.assertEqual(effective["policy_module"]["name"], ebench_client.OFFICIAL_DRIVER)
        server = json.loads((attempt / "evidence/runtime_config_policy").read_text())
        self.assertEqual(server["differences"], [])
        self.assertEqual(server["constructor_args"]["ckpt_name"], fx.WEIGHTS)
        launcher = json.loads((attempt / "evidence/launcher_report").read_text())
        self.assertEqual((launcher["status"], launcher["client"]["returncode"], launcher["sim"]["ready"]), (0, 0, True))
        spec = json.loads((attempt / "evidence/ebench_launch").read_text())
        self.assertIn("OEH_CODEX_HOME", spec["client"]["unset"])
        self.assertNotIn("GENMANIP_RESULT_DIR", spec["sim"]["environment"])
        wire = [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset"] + ["obs"] * 8)  # nothing carries success

    def test_direct_and_oeh_review_are_one_matched_pair(self):
        host = self.host()
        teacher = fx.FakeTeacher([fx.student])
        self.addCleanup(teacher.close)
        frozen = self.review(host, teacher)
        report, root = self.run_campaign(
            host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                   "openwam_oeh_review": fx.condition(host, "oeh", policy_config=frozen)},
            comparisons=[{"id": "direct_vs_oeh_review", "left": "openwam_direct", "right": "openwam_oeh_review",
                          "match_on": MATCH, "require_equal": REQUIRE}])
        statuses = {row["condition"]: (row["status"], row["status_reason"]) for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": ("completed", None), "openwam_oeh_review": ("completed", None)})
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        # The teacher accepted OpenWAM's whole chunk each time: OEH executed exactly the direct condition's actions.
        self.assertIs(pair["action_parity_exact"], True)
        self.assertEqual(pair["action_counts"], [8, 8])
        self.assertIs(pair["initial_observation_identical"], True)
        direct, review = (self.attempt(root, row) for row in report["attempts"])
        events = rows(review / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind in ("oeh_admission", "oeh_receipt", "action_executed", "native_action_submitted", "observation"):
            self.assertEqual(kinds.count(kind), 8, kind)
        self.assertEqual(kinds.count("teacher_decision"), 2)  # one per 4-row chunk
        observed = [e["payload"]["policy_input_sha256"] for e in events if e["kind"] == "observation"]
        self.assertEqual(observed, [e["payload"]["sha256"] for e in events if e["kind"] == "policy_input"])
        executed = [e["payload"]["sha256"] for e in events if e["kind"] == "action_executed"]
        self.assertEqual(executed, [e["payload"]["sha256"] for e in events if e["kind"] == "native_step_completed"])
        env = json.loads((review / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["differences"], env["effective"]["policy_module"]["name"]), ([], "oeh_policy.ebench_entry"))
        # Each chunk is generated from the same observation in both conditions (the review driver sends a RESET
        # and asks for the chunk's rows on that observation; the direct one pops one row per native step).
        direct_wire, review_wire = rows(direct / "fake-server-wire.jsonl"), rows(review / "fake-server-wire.jsonl")
        self.assertEqual([item["type"] for item in review_wire], ["ping", "ping"] + (["reset"] + ["obs"] * 4) * 2)
        self.assertEqual([review_wire[3]["sha256"], review_wire[8]["sha256"]],
                         [direct_wire[3]["sha256"], direct_wire[7]["sha256"]])
        seal = json.loads((review / "evidence/oeh_runtime_seal").read_text())
        self.assertIn("events.jsonl", seal["files"])
        run = next(row["run_id"] for row in report["attempts"] if row["condition"] == "openwam_oeh_review")
        self.assertTrue(any(path.name.startswith(run + "-") for path in (self.base / "review.frozen-runtime").iterdir()))
        # The teacher saw the review packet only: the instruction, the task note, the state and the views.
        self.assertEqual(len(teacher.requests), 2)
        packet = fx.FakeTeacher.latest_packet(teacher.requests[0])
        self.assertEqual((packet["instruction"], packet["max_episode_steps"], packet["task_context"]["task"]),
                         (fx.INSTRUCTION, 40, fx.FAMILY))
        self.assertEqual(packet["student_proposal"]["rows"], 4)
        self.assertEqual(packet["student_proposal"]["columns"][-3:], ["base_dx", "base_dy", "base_dyaw"])
        self.assertEqual(packet["base"], {"pose": [0.0, 0.0, 0.0], "start": [0.0, 0.0, 0.0]})
        self.assertEqual([image["camera"] for image in packet["images"]],
                         ["cam_overlook", "cam_left_wrist", "cam_right_wrist"])
        shown = json.dumps(teacher.requests)
        for secret in (run, str(host.genmanip), "result_info", "meta_info", "episode_result", "eval_results"):
            self.assertNotIn(secret, shown)
        self.assertNotIn(fx.KEY, (review / "evidence/policy_events").read_text())
        self.assertTrue(teacher.requests[0]["input"][0]["content"].startswith("# EBench hybrid policy agent"))

    def test_a_failed_episode_runs_to_the_task_step_limit_and_keeps_its_partial_score(self):
        host = self.host(success_after=None, num_steps=6, partial_score=0.5)
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row, attempt, native = self.assert_direct_completed(host, report, root, steps=6, score=0.5)
        key = f"(1/1){fx.TASK_NAME}"
        self.assertEqual(native["terminal"]["metric"], {key: {"score": 0.5, "sr": 0.0}})
        self.assertIn("run complete: 1 episodes, 6 steps bridged", (attempt / "evidence/runner_log").read_text())

    def test_a_lost_episode_lock_restarts_the_seed_and_the_attempt_has_no_result(self):
        host = self.host(lose_lock_at=3)
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "aborted", row["status_reason"])
        self.assertFalse(row["native"]["valid"])
        events = rows(self.attempt(root, row) / "evidence/policy_events")
        restarted = [e["payload"] for e in events if e["kind"] == "native_episode_restarted"]
        self.assertEqual([(item["index"], item["lock_lost"]) for item in restarted], [(2, True)])
        self.assertFalse((self.attempt(root, row) / ebench_client.NATIVE_EPISODE).exists())

    def test_the_wall_clock_limit_stops_all_three_processes(self):
        host = self.host(success_after=None, step_seconds=0.3)  # 40 steps would take 12 s
        condition = fx.condition(host, "openwam_direct")
        condition["budgets"].update(wall_seconds=6, server_ready_seconds=4)
        report, root = self.run_campaign(host, {"openwam_direct": condition}, settings={"sim_ready_seconds": 4})
        row = report["attempts"][0]
        self.assertEqual((row["status"], row["status_reason"]), ("aborted", "wall-clock timeout"))
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertEqual(launcher["stopped"], "SIGTERM")
        for part in ("server", "sim", "client"):
            with self.assertRaises(ProcessLookupError):  # nothing keeps a GPU after the attempt
                os.kill(launcher[part]["pid"], 0)

    def test_leftovers_named_after_the_same_execution_refuse_it(self):
        host = self.host()
        run = DIRECT_ATTEMPT + ".r0badc0de"
        leftover = host.genmanip / "saved/eval_results/ebench" / run
        leftover.mkdir(parents=True)
        with patch.object(campaign_module, "_execution_id", lambda attempt: run):
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn(f"native output for execution {run} already exists: {leftover}", row["status_reason"])

    def test_a_runtime_config_mismatch_refuses_before_the_job_is_submitted(self):
        host = self.host()
        original = ebench.EBenchScenario.expected_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "request_timeout": 299.0}

        with patch.object(ebench.EBenchScenario, "expected_runtime", drifted):
            report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("request_timeout: ran 300.0, frozen 299.0", row["status_reason"])
        self.assertNotIn(("POST", "/start_new_job"), [(item["method"], item["route"]) for item in host.wire])
        kinds = [event["kind"] for event in rows(self.attempt(root, row) / "evidence/policy_events")]
        self.assertNotIn("observation", kinds)

    def test_a_pinned_file_edited_after_the_freeze_refuses_the_attempt(self):
        host = self.host()
        original = ebench.EBenchScenario.launch

        def edit_then_launch(scenario, plan, run, sidecar):
            helper = host.openwam / "benchmarks/utils/client.py"
            helper.write_text(helper.read_text() + "\n# edited after the freeze\n")
            return original(scenario, plan, run, sidecar)

        with patch.object(ebench.EBenchScenario, "launch", edit_then_launch):
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("files_sha256", row["status_reason"])

    def test_native_steps_the_evaluator_did_not_record_are_invalid_evidence(self):
        host = self.host()
        real = campaign_module._run_command

        def drop_a_step(command, *, cwd, env, timeout, log_path):
            result = real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            sidecar = Path(env["OEH_EVAL_EVENTS"])
            lines = sidecar.read_text().splitlines()
            last = max(i for i, line in enumerate(lines) if json.loads(line)["kind"] == "native_step_completed")
            sidecar.write_text("\n".join(lines[:last] + lines[last + 1:]) + "\n")
            return result

        with patch.object(campaign_module, "_run_command", side_effect=drop_a_step):
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertTrue(row["native"]["valid"])
        self.assertIn("the evaluator's native step records differ from the native step count", row["status_reason"])

    def test_a_genmanip_server_that_exits_before_it_is_ready_aborts_the_attempt(self):
        host = self.host()
        original = ebench.EBenchScenario.launch

        def broken_sim(scenario, plan, run, sidecar):
            spec = original(scenario, plan, run, sidecar)
            path = plan.output / ebench.LAUNCH_SPEC
            data = json.loads(path.read_text())
            data["sim"]["argv"] = [sys.executable, "-c", "raise SystemExit(7)"]
            path.write_text(json.dumps(data))
            return spec

        with patch.object(ebench.EBenchScenario, "launch", broken_sim):
            report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "aborted")
        self.assertIn("runner exited 4", row["status_reason"])
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertEqual(launcher["sim"]["failure"], "GenManip server exited 7 before it was ready")
        self.assertNotIn("client", launcher)

    def test_direct_condition_through_the_released_genmanip_client(self):
        if not (CLIENT_ROOT and EBENCH_PYTHON):
            self.skipTest("set OEH_TEST_GENMANIP_CLIENT_ROOT and OEH_TEST_EBENCH_PYTHON for the released client")
        host = self.host(client_root=Path(CLIENT_ROOT), client_python=EBENCH_PYTHON)
        self.assertEqual(host.client_commit, ebench.PINNED_CLIENT_COMMIT)
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row, attempt, native = self.assert_direct_completed(host, report, root)
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual(env["differences"], [])
        self.assertEqual(env["effective"]["files_sha256"]["genmanip_client:eval_client.py"],
                         fx.sha(Path(CLIENT_ROOT) / "src/genmanip_client/eval_client.py"))
        version = __import__("subprocess").check_output(
            [EBENCH_PYTHON, "-c", "import sys; print(sys.version.split()[0])"], text=True).strip()
        self.assertEqual(env["effective"]["python_version"], version)
        self.assertFalse(any(item["authorization"] for item in host.wire))


class RuntimeConfigTest(unittest.TestCase):
    def test_ebench_reports_are_compared_except_the_route(self):
        effective = {"config_path": "c", "run_id": "r1", "policy_module": {"name": "a", "sha256": "b"},
                     "request_timeout": 300.0}
        with tempfile.TemporaryDirectory() as same, tempfile.TemporaryDirectory() as drifted:
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(Path(same) / "policy-events.jsonl")}):
                runtime_config.report_ebench_env(effective, dict(effective))
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(Path(drifted) / "policy-events.jsonl")}), \
                    self.assertRaisesRegex(RuntimeError, "request_timeout"):
                runtime_config.report_ebench_env(effective, {**effective, "request_timeout": 299.0})
            report = json.loads((Path(drifted) / runtime_config.ENV_FILE).read_text())
            self.assertEqual(report["entry"], runtime_config.EBENCH_CLIENT_ENTRY)
            loaded, missing, differences = runtime_config.load(Path(same), dict(effective))
            self.assertEqual((missing, differences),  # the server's report is the policy server's, absent here
                             (["effective runtime config not reported: runtime-config-policy.json"], []))
            self.assertEqual(set(loaded["ebench_client"]), {"config_path", "request_timeout"})
            # The route (driver module and run id) differs between conditions; the rest is compared.
            loaded, missing, differences = runtime_config.load(Path(drifted), {**effective, "request_timeout": 299.0})
            self.assertTrue(any("request_timeout" in item for item in differences))



@needs_client_deps
class EBenchSharedServingTest(ServiceHost, unittest.TestCase):
    """Attempts on a shared OpenWAM service (`compute.serving`): the real `oeh_eval.shared_openwam` process over the
    fixture's fake server, started with the command `oeh-eval serve-openwam` builds from the campaign config, on this
    host (one GPU's service) or in a pool (an inference pod's, found through the pool's directory; advertised here on
    loopback). GenManip's server still starts with each attempt."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.host = fx.build(self.base / "host")
        for name, value in (("PINNED_GENMANIP_COMMIT", self.host.commit),
                            ("PINNED_CLIENT_COMMIT", self.host.client_commit)):
            patcher = patch.object(ebench, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.host_setup(self.base)

    def shared(self, condition: dict, pool: str | None) -> dict:
        layout = {"mode": "shared", "sessions_per_gpu": 2, "manifest_root": str(self.manifests)}
        if pool:
            layout["service_pool"] = pool
        condition["compute"].update(policy_gpu_model=L40S[0], env_gpu_model=L40S[0], driver_version=L40S[1],
                                    concurrency=2, serving=layout)
        return condition

    def run_shared(self, conditions: dict, pool: str | None, **kwargs):
        path = fx.campaign(self.host, conditions, self.base / "campaign.json", **kwargs)
        with patch("oeh_eval.serving.advertised_host", lambda: "127.0.0.1"):
            command = self.start_service(path)
        if pool:
            self.assertEqual(Path(command["manifest"]).parent, self.manifests / pool)
        return run_campaign(load_config(path), self.base / "out"), command

    def direct_on(self, pool: str | None) -> None:
        conditions = {"openwam_direct": self.shared(fx.condition(self.host, "openwam_direct"), pool)}
        report, command = self.run_shared(conditions, pool)
        [row] = report["attempts"]
        attempt = self.base / "out/attempts" / row["attempt_id"]
        log = (attempt / "runner.log").read_text() if (attempt / "runner.log").exists() else ""
        self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
        self.assertIs(row["native"]["success"], True)
        manifest = self.assert_sealed_session(attempt, row, command)
        launcher = json.loads((attempt / "launcher.json").read_text())
        self.assertNotIn("server", launcher)
        self.assertEqual(launcher["policy_host"], "127.0.0.1")
        self.assertIn(launcher["policy_port"], manifest["service"]["session_ports"])
        self.assertIn("returncode_after_stop", launcher["sim"])  # GenManip ran with the attempt
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual(env["differences"], [])
        self.assertEqual(env["effective"]["south_host"], "127.0.0.1")
        self.assertNotIn("south_host", env["expected"])  # the lease decides it, as it decides the port

    def test_a_direct_attempt_leases_a_session_of_this_hosts_service_and_starts_no_server(self):
        self.direct_on(None)

    def test_a_direct_attempt_leases_a_session_of_a_pool_service(self):
        self.direct_on("infer-ebench")

    def test_direct_and_review_match_on_one_pool_service(self):
        """The exclusive matched pair (the teacher keeps each 4-row chunk), each arm on its own session of one
        pooled service: the review arm executes exactly the direct arm's actions."""
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the OEH condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        teacher = fx.FakeTeacher([fx.student])
        self.addCleanup(teacher.close)
        frozen = fx.oeh_config(self.host, self.base / "review.frozen.json", kernel=KERNEL,
                               review=fx.review_block(teacher.url, fx.key_file(self.base)))
        conditions = {"openwam_direct": self.shared(fx.condition(self.host, "openwam_direct"), "infer-ebench"),
                      "openwam_oeh_review": self.shared(fx.condition(self.host, "oeh", policy_config=frozen),
                                                        "infer-ebench")}
        report, command = self.run_shared(
            conditions, "infer-ebench",
            comparisons=[{"id": "direct_vs_oeh_review", "left": "openwam_direct", "right": "openwam_oeh_review",
                          "match_on": MATCH, "require_equal": REQUIRE}])
        for row in report["attempts"]:
            attempt = self.base / "out/attempts" / row["attempt_id"]
            self.assertEqual((row["status"], row["native"]["success"]), ("completed", True), row["status_reason"])
            self.assert_sealed_session(attempt, row, command)
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertEqual((pair["action_parity_exact"], pair["action_counts"]), (True, [8, 8]))
        self.assertEqual(len(teacher.requests), 2)


if __name__ == "__main__":
    unittest.main()
