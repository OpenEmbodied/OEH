"""LIBERO-Pro through OpenWAM's pinned LIBERO loop: adapter, emitter, panel50 and its study cards, on fakes.

`LiberoProWorld` is LiberoWorld's fake pod (unmodified pinned loop, stub simulator, fake OpenWAM server) with a
LIBERO-PRO checkout as the benchmark: its stub `libero` package registers every suite of its task map, as LIBERO-PRO's
benchmark/__init__.py does, each base suite has its five <base>_<kind> suites listing the same task names in the same
order, and the perturbed BDDL and init files differ from the base task's. The base init files are not JSON, so an
attempt that opened them instead of the perturbed suite's would fail. The compile tests use test_matrix's fixture pod
with a LIBERO-PRO checkout holding the pinned task map (fixtures/libero_pro) and the record 32_libero_pro.sh writes,
and compile the committed spec's review condition with the real review template and teacher prompt set.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pytest

from libero_world import FAKES, FLAGS, PINNED, POLICY_EXAMPLES, PROTOCOL, SPATIAL, LiberoWorld, git_commit
from test_matrix import PINS, build_pod, checkpoint, sim_env, write

from oeh_eval import study
from oeh_eval.benchmarks import REGISTRY, reviewable
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.libero import (OFFICIAL_SEED, PINNED_LOOP_SHA256, PRO_MANIFEST, PRO_MANIFEST_SCHEMA, PRO_MAX_STEPS,
                             PRO_PERTURBATIONS, PRO_UNDELIVERED, PRO_UNPUBLISHED, SUITES, LiberoConfig, _check_panel, _check_settings,
                             pro_suite, task_map)
from oeh_eval.libero_emit import LIBERO_TEACHER_INPUTS, libero_review_task
from oeh_eval.libero_official import FOLDERS
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CLIENT_MARGIN_SECONDS, CompileError, model_call_seconds
from oeh_eval.panel import load_case
from oeh_eval.record import sha_file, validate_record
from oeh_eval.registry import adapter_class, applied, launch_environment, load_config
from oeh_eval.runtime_config import EXPECTED_ENV

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/libero-pro-review-panel50.yaml"
PLUS_SPEC = PACKAGE / "examples/matrix/libero-plus-review-panel50.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
REVIEW_TEMPLATE = Path("python/oeh-policy/examples/libero-pro-review.template.json")
FAST_TEMPLATE = Path("python/oeh-policy/examples/libero-pro-fast.template.json")
ACCOUNTS = "/workspace/oeh-campaign/codex-accounts-astra.txt"
PANEL = PACKAGE / "examples/task-panel-libero-pro-panel50.json"
LISTS = REPO / "experiments/openwam-gpt-hybrid/libero-pro"
POD_MANIFEST = LISTS / "libero-pro-manifest.json"  # 32_libero_pro.sh's record on the first dev pod (2026-10-06)
CARDS = PACKAGE / "examples/study"
SELECT = PACKAGE / "ops/panel/select_libero_pro_panel50.py"
TASK_MAP = HERE / "fixtures/libero_pro/libero_suite_task_map.py"  # LIBERO-PRO eafdb80's base and perturbed suites
PIN = "eafdb809426b13153aa1e4c42d6601844217dfec"
KERNEL = os.environ.get("OEH_TEST_KERNEL")
RUNNABLE = tuple(kind for kind in PRO_PERTURBATIONS if kind not in (*PRO_UNDELIVERED, *PRO_UNPUBLISHED))
DOMAINS = {"object": "Object", "swap": "Position"}
DIRECT, FAST, REVIEW = "openwam_direct", "openwam_oeh_fast", "openwam_oeh_review"
PRO_CASE = {"case_id": "libero_spatial_swap__0__i3", "role": "formal", "domain": "Position", "perturbation": "swap",
            "base_suite": "libero_spatial", "suite": "libero_spatial_swap", "task_id": 0, "task_name": SPATIAL[0],
            "init_state_index": 3, "seed": 42, "max_steps": 600}


def perturbed_bddl(name: str, suite: str) -> str:
    return f"(define (problem {name}))\n; LIBERO-Pro {suite}\n"


def case_ids(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]


class LiberoProWorld(LiberoWorld):
    """LiberoWorld's OpenWAM, checkpoint and simulator env, with a LIBERO-PRO checkout as the benchmark."""

    def __init__(self, root: Path, case: dict | None = None):
        super().__init__(root, "libero")
        base = task_map(self.bench / "libero/libero/benchmark/libero_suite_task_map.py")  # LiberoWorld's four suites
        self.benchmark, self.case = "libero_pro", copy.deepcopy(case or PRO_CASE)
        self.bench = root / "LIBERO-PRO"
        shutil.copytree(FAKES / "libero", self.bench / "libero")
        package = self.bench / "libero/libero"
        with (package / "benchmark/__init__.py").open("a") as handle:
            handle.write("\n\nfor _suite in libero_task_map:  # LIBERO-PRO registers every suite of its map\n"
                         "    if _suite not in BENCHMARK_MAPPING:\n"
                         "        register_benchmark(type(_suite.upper(), (Benchmark,), {'name': _suite}))\n")
        names = {**base, **{f"{suite}_{kind}": list(tasks) for suite, tasks in base.items()
                            for kind in PRO_PERTURBATIONS}}
        self.map_path = write(package / "benchmark/libero_suite_task_map.py",
                              "libero_task_map = " + json.dumps(names, indent=4) + "\n")
        for suite, tasks in names.items():
            for name in tasks:
                if suite in SUITES:  # the base task: what a no-op perturbation would run
                    write(package / "bddl_files" / suite / f"{name}.bddl", f"(define (problem {name}))\n")
                    write(package / "init_files" / suite / f"{name}.pruned_init",
                          "not JSON: a LIBERO-Pro attempt opens its perturbed suite's init states\n")
                else:
                    write(package / "bddl_files" / suite / f"{name}.bddl", perturbed_bddl(name, suite))
                    write(package / "init_files" / suite / f"{name}.pruned_init",
                          json.dumps([[float(i) + 0.5, float(i) / 2, 0.0] for i in range(50)]))
        write(package / "assets/README", "fixture assets\n")
        self.source_commit = git_commit(self.bench)
        self.panel = self.write_panel()

    def write_panel(self, case: dict | None = None) -> Path:
        if self.benchmark != "libero_pro":  # LiberoWorld.__init__ writes its own panel first
            return super().write_panel(case)
        path = self.root / "task-panel-libero-pro.json"
        path.write_text(json.dumps({"schema": "oeh.eval.task_panel.v1", "benchmarks": {
            "libero_pro": {"status": "frozen", "cases": [case or self.case]}}}))
        return path

    def settings(self) -> dict:
        c = self.case
        return {"suite": c["suite"], "task_id": c["task_id"], "task_name": c["task_name"],
                "init_state_index": c["init_state_index"], "source_commit": self.source_commit,
                "openwam_commit": self.openwam_commit, "protocol": {**PROTOCOL, "seed": 42, "rng_mode": "environment"},
                "openwam_server": {"deploy_config": str(self.openwam / "configs/deploy.yaml"), "device": "cuda:0",
                                   "flags": dict(FLAGS)}}

    def campaign(self, conditions: dict, *, comparisons: list | None = None, settings: dict | None = None,
                 name: str = "campaign.json") -> Path:
        config = {"schema": "oeh.eval.campaign.v3", "adapter": "libero_pro", "split": "development", "seeds": [42],
                  "benchmark_root": str(self.bench), "openwam_root": str(self.openwam),
                  "benchmark_settings": settings or self.settings(),
                  "task_panel": {"path": str(self.panel), "sha256": sha_file(self.panel),
                                 "case_id": self.case["case_id"]},
                  "assets": {}, "conditions": conditions, "comparisons": comparisons or []}
        path = self.root / name
        path.write_text(json.dumps(config, indent=2))
        return path

    def freeze_oeh(self, name: str, kernel: Path, *, template: str = "libero-pro-fast", suite: str | None = None,
                   **changes) -> Path:
        """Freeze a repository template (LIBERO-Pro's fast one by default) against this world."""
        from oeh_policy.contracts import encoded
        from oeh_policy.libero_config import freeze
        cfg = json.loads((POLICY_EXAMPLES / f"{template}.template.json").read_text())
        cfg.update(source_root=str(self.openwam), benchmark_root=str(self.bench), checkpoint_dir=str(self.checkpoint),
                   official_deploy_config=str(self.openwam / "configs/deploy.yaml"),
                   official_client_config=str(self.openwam / "benchmarks/libero/policy_config.yml"),
                   kernel=str(kernel), output=str(self.root / f"oeh-runtime-{name}"),
                   compute={"device": "cuda:0", "gpu": "fixture", "server_env": "fixture"},
                   wall_seconds=120, decision_seconds=30, **changes)
        cfg["native"].update(suite=suite or self.case["suite"], task_id=self.case["task_id"])
        path = self.root / f"{name}.frozen.json"
        path.write_bytes(encoded(freeze(cfg)))
        return path


def events(attempt: Path, kind: str) -> list[dict]:
    rows = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
    return [row["payload"] for row in rows if row["kind"] == kind]


class LiberoProAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def world(self, name: str = "world", case: dict | None = None) -> LiberoProWorld:
        root = self.root / name
        root.mkdir()
        return LiberoProWorld(root, case)

    def plan(self, config: LiberoConfig, condition: str) -> AttemptPlan:
        return AttemptPlan("a", "development", config.scenario(42, condition), config.conditions[condition],
                           self.root / "attempts" / condition)

    def test_direct_condition_runs_the_perturbed_suite_through_the_pinned_libero_loop(self):
        world = self.world()
        config = LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)}))
        self.assertEqual((config.folder, str(config.client_config)),
                         ("libero", str(world.openwam / "benchmarks/libero/policy_config.yml")))
        output = world.root / "out"
        [row] = run_campaign(config, output)["attempts"]
        [attempt] = [path for path in (output / "attempts").iterdir() if path.name.endswith(f"-{DIRECT}")]
        log = (attempt / "evidence/runner_log").read_text()
        self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
        # Success means the loop read the perturbed suite's init states: the base task's file is not JSON.
        self.assertEqual((row["native"]["success"], row["native"]["actual_layout"]),
                         (True, "libero_spatial_swap/0/init3"))
        native = json.loads((attempt / "native-results/results.json").read_text())
        self.assertEqual((native["suite"], native["task"], native["instruction"], native["trial_start"]),
                         ("libero_spatial_swap", SPATIAL[0], " ".join(SPATIAL[0].split("_")), 3))
        runtime = events(attempt, "runtime_config")[0]
        self.assertEqual((runtime["missing"], runtime["differences"]), ([], []))
        self.assertEqual(runtime["effective"]["env"]["resolved"], {"trial_start": 3, "trial_stop": 4, "max_steps": 600})
        validate_record(attempt)
        # The identity freezes the perturbed suite's own files beside the base task's BDDL it must differ from.
        shared = config.freeze_shared()
        task, package = shared["task"], world.bench / "libero/libero"
        expected = {"bddl_file": package / "bddl_files/libero_spatial_swap" / f"{SPATIAL[0]}.bddl",
                    "init_states_file": package / "init_files/libero_spatial_swap" / f"{SPATIAL[0]}.pruned_init",
                    "base_bddl_file": package / "bddl_files/libero_spatial" / f"{SPATIAL[0]}.bddl"}
        for key, path in expected.items():
            digest = key.replace("_file", "_sha256")
            self.assertEqual((task[key], task[digest], shared["files_sha256"][str(path)]),
                             (str(path), sha_file(path), sha_file(path)), key)
        self.assertEqual((task["base_suite"], task["perturbation"]), ("libero_spatial", "swap"))
        self.assertEqual(shared["official_loop_sha256"], PINNED_LOOP_SHA256["libero"])
        reset = config.scenario(42, DIRECT).reset
        self.assertEqual((reset["official_loop"], reset["base_suite"], reset["perturbation"], reset["max_steps"]),
                         ("OpenWAM benchmarks/libero/single_eval.py", "libero_spatial", "swap", 600))

    def test_settings_refuse_what_the_pinned_loop_cannot_run(self):
        world = self.world()
        good = world.settings()
        _check_settings("libero_pro", good)
        _check_settings("libero_pro", {**good, "suite": "libero_10_swap"})  # 600 steps here, where libero_10 has 700
        for suite, message in (("libero_spatial_lan", "never reaches the policy"),
                               ("libero_10_env", "publishes the 'env' suites"),
                               ("libero_goal_task", "never reaches the policy"),
                               ("libero_spatial", "LIBERO-Pro suite must be"),
                               ("libero_90_swap", "LIBERO-Pro suite must be"),
                               ("libero_spatial_light", "LIBERO-Pro suite must be")):
            with self.subTest(suite=suite), self.assertRaisesRegex(ValueError, message):
                _check_settings("libero_pro", {**good, "suite": suite})
        for protocol, message in (({"max_steps": 700}, "official per-suite max_steps"),
                                  ({"seed": 10000, "rng_mode": "official_global"}, "seed/rng_mode")):
            with self.subTest(protocol=protocol), self.assertRaisesRegex(ValueError, message):
                _check_settings("libero_pro", {**good, "suite": "libero_10_swap",
                                               "protocol": {**good["protocol"], **protocol}})
        with self.assertRaisesRegex(ValueError, "suite must be one the pinned single_eval supports"):
            _check_settings("libero", {**good, "suite": "libero_spatial_swap"})  # LIBERO keeps its four suites

    def test_the_campaign_binds_the_panel_cases_perturbation_and_files(self):
        world = self.world()
        for key, value in (("perturbation", "object"), ("base_suite", "libero_goal")):
            with self.subTest(key=key):
                world.panel = world.write_panel({**world.case, key: value})
                path = world.campaign({DIRECT: world.condition(DIRECT)})
                with self.assertRaisesRegex(ValueError, f"{key} differs from the frozen panel case"):
                    LiberoConfig.load(path)
        package = world.bench / "libero/libero"
        files = {"bddl": sha_file(package / "bddl_files/libero_spatial_swap" / f"{SPATIAL[0]}.bddl"),
                 "init": sha_file(package / "init_files/libero_spatial_swap" / f"{SPATIAL[0]}.pruned_init"),
                 "base_bddl": sha_file(package / "bddl_files/libero_spatial" / f"{SPATIAL[0]}.bddl")}
        world.panel = world.write_panel({**world.case, "files": files})  # what --pod-manifest freezes
        LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)})).freeze_shared()
        world.panel = world.write_panel({**world.case, "files": {**files, "init": "0" * 64}})
        with self.assertRaisesRegex(ValueError, "init sha256 .* is not the panel's 0{64}"):
            LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)})).freeze_shared()

    def test_a_no_op_perturbation_and_a_reordered_suite_are_refused(self):
        world = self.world()
        package = world.bench / "libero/libero"
        perturbed = package / "bddl_files/libero_spatial_swap" / f"{SPATIAL[0]}.bddl"
        perturbed.write_bytes((package / "bddl_files/libero_spatial" / f"{SPATIAL[0]}.bddl").read_bytes())
        world.source_commit = git_commit(world.bench)
        config = LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)}))
        with self.assertRaisesRegex(ValueError, "byte-identical to the base task's: a no-op perturbation"):
            config.freeze_shared()
        # A perturbed suite is its base suite's tasks in the base order; one that is not names another task.
        perturbed.write_text(perturbed_bddl(SPATIAL[0], "libero_spatial_swap"))
        names = task_map(world.map_path)
        names["libero_spatial"].reverse()
        world.map_path.write_text("libero_task_map = " + json.dumps(names, indent=4) + "\n")
        world.source_commit = git_commit(world.bench)
        config = LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)}))
        with self.assertRaisesRegex(ValueError, "libero_spatial_swap\\[0\\] is .*, not libero_spatial's task 0"):
            config.freeze_shared()

    def test_the_client_runs_the_libero_folder_on_libero_variables(self):
        world = self.world()
        config = LiberoConfig.load(world.campaign({DIRECT: world.condition(DIRECT)}))
        launch = config.make_scenario().launch(self.plan(config, DIRECT), "a.r00000001",
                                               self.root / "attempts/policy-events.jsonl")
        client = json.loads(launch.command[-1])["client"]
        self.assertEqual(client["env"]["LIBERO_PATH"], str(world.bench))
        self.assertNotIn("LIBERO_PLUS_PATH", client["env"])
        self.assertIn(str(world.openwam / "benchmarks/libero"), client["env"]["PYTHONPATH"].split(os.pathsep))
        argv = client["argv"]
        self.assertEqual(argv[argv.index("--benchmark") + 1], "libero_pro")
        self.assertEqual((argv[argv.index("--suite") + 1], argv[argv.index("--config") + 1]),
                         ("libero_spatial_swap", str(world.openwam / "benchmarks/libero/policy_config.yml")))
        expected = json.loads(launch.environment[EXPECTED_ENV])  # what both processes must report having run
        self.assertEqual((expected["suite"], expected["resolved"]["max_steps"]), ("libero_spatial_swap", 600))

    def test_an_oeh_fast_config_must_be_frozen_for_libero_pro_and_its_suite(self):
        world = self.world()
        kernel = world.root / "kernel-fixture"
        kernel.write_bytes(b"not run: the attempt stops at preflight")
        fast = world.freeze_oeh("fast", kernel)
        frozen = json.loads(fast.read_text())
        self.assertEqual((frozen["benchmark"], frozen["native"]["suite"], frozen["native_step_limit"]),
                         ("libero_pro", "libero_spatial_swap", 600))
        self.assertIn("benchmarks/libero/single_eval.py", frozen["source_hashes"])
        config = LiberoConfig.load(world.campaign({FAST: world.condition(FAST, fast)}))
        self.assertEqual(config.make_scenario().preflight(self.plan(config, FAST)), [])
        # A config frozen for LIBERO (its template, a base suite) is not this campaign's.
        libero = world.freeze_oeh("libero", kernel, template="libero-fast", suite="libero_spatial")
        config = LiberoConfig.load(world.campaign({FAST: world.condition(FAST, libero)}))
        issues = config.make_scenario().preflight(self.plan(config, FAST))
        self.assertTrue(any("for 'libero', not oeh.policy.libero.v1 for libero_pro" in issue for issue in issues),
                        issues)
        self.assertTrue(any("native.suite is 'libero_spatial', campaign froze 'libero_spatial_swap'" in issue
                            for issue in issues), issues)

    @pytest.mark.slow  # a real-kernel two-condition campaign through the pinned loop
    def test_oeh_fast_matches_direct_on_a_perturbed_suite(self):
        if not KERNEL:
            self.skipTest("set OEH_TEST_KERNEL to a built kernel with distill-sim-ready")
        world = self.world()
        fast = world.freeze_oeh("fast", Path(KERNEL))
        path = world.campaign({DIRECT: world.condition(DIRECT), FAST: world.condition(FAST, fast)}, comparisons=[
            {"id": "direct_vs_oeh_fast", "left": DIRECT, "right": FAST,
             "match_on": ["seed", "actual_layout", "initial_observation_sha256"],
             "require_equal": ["policy.policy_dir", "policy.eval_env", "budgets"]}])
        output = world.root / "out"
        report = run_campaign(LiberoConfig.load(path), output)
        for row in report["attempts"]:
            log = (output / "attempts" / row["attempt_id"] / "evidence/runner_log").read_text()
            self.assertEqual(row["status"], "completed", (row["condition"], row["status_reason"], log[-4000:]))
        pair = report["matched_comparisons"]["42"]["direct_vs_oeh_fast"]
        self.assertEqual((pair["status"], pair["action_parity_exact"], pair["action_counts"]),
                         ("matched", True, [3, 3]))


class LiberoProRegistryTest(unittest.TestCase):
    def test_libero_pro_is_wired_to_the_libero_loop_and_reviewable(self):
        from oeh_policy import libero_boundary, libero_config, profiles
        item = REGISTRY["libero_pro"]
        self.assertIs(adapter_class("libero_pro"), LiberoConfig)
        self.assertEqual((item.status, item.review, item.openwam_folder), ("wired", True, "libero"))
        self.assertIn("libero_pro", reviewable())
        self.assertIn("libero_pro", profiles.REVIEW_BENCHMARKS)
        self.assertEqual((FOLDERS["libero_pro"], libero_boundary.BENCHMARKS["libero_pro"]), ("libero", "libero"))
        self.assertEqual(PINNED_LOOP_SHA256["libero_pro"], PINNED_LOOP_SHA256["libero"])
        # The evaluator's and the policy side's suites agree: every runnable perturbed suite, 600 steps.
        self.assertEqual(libero_config.PRO_SUITES, {f"{base}_{kind}": PRO_MAX_STEPS for base in SUITES
                                                    for kind in RUNNABLE})
        self.assertEqual(libero_config.BASE_SUITES, SUITES)
        self.assertEqual(RUNNABLE, ("object", "swap"))

    def test_seed_and_step_budget_are_the_pinned_policy_configs_for_unnamed_suites(self):
        import yaml
        config = yaml.safe_load((PINNED / "benchmarks/libero/policy_config.yml").read_text())
        self.assertEqual(OFFICIAL_SEED["libero_pro"], (config["seed"], config["rng_mode"]))
        self.assertEqual(config["max_steps"], PRO_MAX_STEPS)
        self.assertFalse(set(config["max_steps_by_suite"]) & set(f"{base}_{kind}" for base in SUITES
                                                                 for kind in PRO_PERTURBATIONS))
        self.assertEqual(sha_file(PINNED / "benchmarks/libero/policy_config.yml"),
                         PINNED_LOOP_SHA256["libero"]["benchmarks/libero/policy_config.yml"])


class LiberoProPanelTest(unittest.TestCase):
    """panel50 v1 + fill + no-env: 8 strata (base suite x object/swap), 60 formal cases (7 or 8 a stratum), 12
    development."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.panel = json.loads(PANEL.read_text())
        self.entry = self.panel["benchmarks"]["libero_pro"]
        self.names = task_map(TASK_MAP)

    def tearDown(self):
        self.temp.cleanup()

    def select(self, out: Path, *extra: str) -> subprocess.CompletedProcess:
        out.mkdir()
        return subprocess.run([sys.executable, str(SELECT), "--task-map", str(TASK_MAP), "--openwam", str(PINNED),
                               "--panel", str(out / PANEL.name), "--formal", str(out / "formal-cases.txt"),
                               "--dev", str(out / "dev-cases.txt"), *extra], capture_output=True, text=True)

    def test_the_script_regenerates_the_panel_and_both_lists_byte_for_byte(self):
        """From the first pod's record (committed beside the lists): the same files byte for byte; without it, the same
        draws (that record has no no-op perturbation and no init file under 50) and no frozen digests."""
        result = self.select(self.tmp / "again", "--pod-manifest", str(POD_MANIFEST))
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, committed in ((PANEL.name, PANEL), ("formal-cases.txt", LISTS / "formal-cases.txt"),
                                ("dev-cases.txt", LISTS / "dev-cases.txt")):
            self.assertEqual((self.tmp / "again" / name).read_bytes(), committed.read_bytes(), name)
        self.assertEqual(self.entry["selection"]["task_files"]["sha256"], sha_file(POD_MANIFEST))
        result = self.select(self.tmp / "offline")
        self.assertEqual(result.returncode, 0, result.stderr)
        offline = json.loads((self.tmp / "offline" / PANEL.name).read_text())["benchmarks"]["libero_pro"]["cases"]
        self.assertEqual(offline, [{k: v for k, v in case.items() if k != "files"} for case in self.entry["cases"]])

    def test_strata_and_a_development_set_disjoint_by_base_task(self):
        cases = self.entry["cases"]
        formal = [case for case in cases if case["role"] == "formal"]
        dev = [case for case in cases if case["role"] == "dev"]
        self.assertEqual((len(formal), len(dev), len(cases)), (60, 12, 72))
        strata = [f"{base}_{kind}" for base in SUITES for kind in RUNNABLE]
        self.assertEqual(self.entry["selection"]["strata"], strata)
        counts = {suite: sum(case["suite"] == suite for case in formal) for suite in strata}
        self.assertEqual(sorted(counts.values()), [7] * 4 + [8] * 4)
        for base in SUITES:  # one 8 and one 7 stratum per suite; the 7 holds the suite's second development case
            own = [suite for suite in strata if suite.rpartition("_")[0] == base]
            self.assertEqual(sorted(counts[suite] for suite in own), [7, 8])
            self.assertEqual(sum(case["suite"] == min(own, key=counts.get) for case in dev), 2)
        self.assertEqual(sum(counts[s] for s in strata if s.endswith("_object")), 30)
        self.assertEqual(sorted(set(case["suite"] for case in dev)), sorted(strata))
        held = self.entry["selection"]["held_out_for_development"]
        self.assertEqual(sorted(held), sorted(SUITES))
        for case in cases:
            with self.subTest(case=case["case_id"]):
                self.assertEqual((case["task_id"] in held[case["base_suite"]]), case["role"] == "dev")
                self.assertEqual(pro_suite(case["suite"]), (case["base_suite"], case["perturbation"]))
                self.assertEqual(case["domain"], DOMAINS[case["perturbation"]])
                self.assertEqual(self.names[case["suite"]][case["task_id"]], case["task_name"])
                self.assertEqual(case["case_id"], f"{case['suite']}__{case['task_id']}__i{case['init_state_index']}")
                self.assertEqual((case["seed"], case["max_steps"]), (42, 600))
                self.assertTrue(0 <= case["init_state_index"] < 50)
                settings = {"suite": case["suite"], "task_id": case["task_id"], "task_name": case["task_name"],
                            "init_state_index": case["init_state_index"],
                            "protocol": {"seed": 42, "max_steps": PRO_MAX_STEPS}}
                _check_panel("libero_pro", settings, case)  # the adapter binds every case as written
        def base_tasks(role):
            return {(case["base_suite"], case["task_id"]) for case in cases if case["role"] == role}
        self.assertFalse(base_tasks("formal") & base_tasks("dev"))
        reference = {"path": str(PANEL), "sha256": sha_file(PANEL), "case_id": dev[0]["case_id"]}
        self.assertTrue(load_case(reference, "libero_pro").complete)

    def test_the_lists_are_the_panels_roles_in_panel_order(self):
        digest = sha_file(PANEL)
        for role, name in (("formal", "formal-cases.txt"), ("dev", "dev-cases.txt")):
            text = (LISTS / name).read_text()
            self.assertIn(f"# Panel sha256: {digest}\n", text)
            self.assertEqual(case_ids(LISTS / name), [c["case_id"] for c in self.entry["cases"] if c["role"] == role])

    def manifest(self, path: Path, commit: str = PIN, noop: tuple = (), counts: dict | None = None) -> Path:
        """A record shaped as 32_libero_pro.sh writes it, with made-up digests."""
        def digest(text):
            return hashlib.sha256(text.encode()).hexdigest()
        suites = {}
        for base in SUITES:
            for kind in RUNNABLE:
                suite, tasks = f"{base}_{kind}", []
                for index, name in enumerate(self.names[suite]):
                    base_bddl = digest(f"{base}/{name}.bddl")
                    tasks.append({"task_id": index, "task_name": name, "base_bddl_sha256": base_bddl,
                                  "bddl_sha256": base_bddl if (suite, index) in noop else digest(f"{suite}/{name}"),
                                  "init_states_sha256": digest(f"{suite}/{name}.pruned_init"),
                                  "init_states": (counts or {}).get(suite, 50)})
                suites[suite] = {"base_suite": base, "perturbation": kind, "tasks": tasks}
        return write(path, json.dumps({"schema": PRO_MANIFEST_SCHEMA, "libero_pro_commit": commit,
                                       "data_repository": "datasets/zhouxueyang/LIBERO-Pro",
                                       "data_revision": "f" * 40, "suites": suites}))

    def test_a_pod_manifest_freezes_the_files_and_draws_around_no_ops_and_short_init_files(self):
        noop = ("libero_goal_object", 0)  # a formal task of the committed panel, in a 7 stratum
        record = self.manifest(self.tmp / "manifest.json", noop=(noop,), counts={"libero_spatial_object": 3})
        result = self.select(self.tmp / "pod", "--pod-manifest", str(record))
        self.assertEqual(result.returncode, 0, result.stderr)
        entry = json.loads((self.tmp / "pod" / PANEL.name).read_text())["benchmarks"]["libero_pro"]
        rows = {(suite, row["task_id"]): row for suite, item in json.loads(record.read_text())["suites"].items()
                for row in item["tasks"]}
        self.assertEqual((sum(c["role"] == "formal" for c in entry["cases"]), len(entry["cases"])), (60, 72))
        self.assertNotIn(noop, {(case["suite"], case["task_id"]) for case in entry["cases"]})
        for case in entry["cases"]:
            row = rows[case["suite"], case["task_id"]]
            self.assertEqual(case["files"], {"bddl": row["bddl_sha256"], "init": row["init_states_sha256"],
                                             "base_bddl": row["base_bddl_sha256"]})
            self.assertLess(case["init_state_index"], row["init_states"])
        self.assertEqual(entry["selection"]["task_files"], {"record": "32_libero_pro.sh state/libero-pro-manifest.json",
                                                            "sha256": sha_file(record), "data_revision": "f" * 40})
        full = self.manifest(self.tmp / "full.json", noop=(("libero_goal_swap", 0),))  # an 8 stratum takes its pool
        short = self.select(self.tmp / "short", "--pod-manifest", str(full))
        self.assertNotEqual(short.returncode, 0)
        self.assertIn("libero_goal_swap: too few perturbed tasks for 8 formal cases", short.stderr)
        other = self.manifest(self.tmp / "other.json", commit="0" * 40)
        refused = self.select(self.tmp / "refused", "--pod-manifest", str(other))
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn(f"not a {PRO_MANIFEST_SCHEMA} record of LIBERO-PRO eafdb80", refused.stderr)


class LiberoProStudyCardTest(unittest.TestCase):
    def test_both_cards_pass_the_offline_check_on_the_committed_panel(self):
        for name, cases, tasks in (("dev", 12, {"Object": 6, "Position": 6}),
                                   ("formal", 60, {"Object": 30, "Position": 30})):
            with self.subTest(card=name):
                loaded = study.load_card(CARDS / f"libero-pro-review-{name}.yaml")
                planned = study.plan(loaded, roots={"oeh": str(REPO)})
                self.assertEqual(planned["errors"], [])
                self.assertEqual(planned["cases"], case_ids(LISTS / f"{name}-cases.txt"))
                self.assertEqual((len(planned["cases"]), planned["tasks"]), (cases, tasks))
                self.assertEqual(planned["arms"], [DIRECT, REVIEW])
                self.assertEqual(planned["model"]["id"], "OpenWAM-Alpha-Sim-LIBERO")
                card = loaded["card"]
                self.assertEqual((card["study"]["split"], card["design"]["reference"]),
                                 ({"dev": "development", "formal": "test"}[name], DIRECT))
                self.assertEqual(card["design"]["comparisons"], [{"treatment": REVIEW, "goal": "superiority",
                                                                  "effect_pp": 20, "assumed_loss_pp": 5}])


def add_libero_pro(pod: dict, counts: int = 50) -> None:
    """A LIBERO-PRO checkout with the pinned task map and every runnable perturbed task's files, the record
    32_libero_pro.sh writes (state/libero-pro-manifest.json), its simulator env, the LIBERO checkpoint, the panel and
    both templates in the oeh checkout, and the teacher's logins file (paths only), which the adapter checks."""
    campaign, oeh = pod["campaign"], pod["oeh"]
    root = campaign / "LIBERO-PRO"
    package = root / "libero/libero"
    names = task_map(TASK_MAP)
    shutil.copy(TASK_MAP, write(package / "benchmark/libero_suite_task_map.py", ""))
    for base in SUITES:
        for name in names[base]:
            write(package / "bddl_files" / base / f"{name}.bddl", f"(define (problem {name}))\n")
            for kind in RUNNABLE:
                suite = f"{base}_{kind}"
                write(package / "bddl_files" / suite / f"{name}.bddl", perturbed_bddl(name, suite))
                write(package / "init_files" / suite / f"{name}.pruned_init", f"init {suite}\n")
    pod["heads"]["libero_pro"] = git_commit(root)
    suites = {}
    for base in SUITES:
        for kind in RUNNABLE:
            suite = f"{base}_{kind}"
            suites[suite] = {"base_suite": base, "perturbation": kind, "tasks": [
                {"task_id": index, "task_name": name, "init_states": counts,
                 "bddl_sha256": sha_file(package / "bddl_files" / suite / f"{name}.bddl"),
                 "init_states_sha256": sha_file(package / "init_files" / suite / f"{name}.pruned_init"),
                 "base_bddl_sha256": sha_file(package / "bddl_files" / base / f"{name}.bddl")}
                for index, name in enumerate(names[suite])]}
    pod["manifest"] = write(pod["state"] / PRO_MANIFEST, json.dumps(
        {"schema": PRO_MANIFEST_SCHEMA, "libero_pro_commit": pod["heads"]["libero_pro"],
         "data_repository": "datasets/zhouxueyang/LIBERO-Pro", "data_revision": "f" * 40, "suites": suites}))
    pod["identity"]["libero_pro"] = {"root": str(root), "head": pod["heads"]["libero_pro"]}
    pod["identity"]["checkpoints"]["OpenWAM-Alpha-Sim-LIBERO"] = checkpoint(
        campaign / "checkpoints", "OpenWAM-Alpha-Sim-LIBERO", "110b07e4d5581c81520a77419cbb0e9371df231b",
        "checkpoint_step_10690.safetensors")
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    sim_env(campaign / "envs/libero-pro")
    write(pod["state"] / "pip-freeze-libero-pro.txt", "mujoco==3.3.2\nrobosuite==1.4.0\n")
    for path in (FAST_TEMPLATE, REVIEW_TEMPLATE):
        shutil.copy(REPO / path, write(oeh / path, ""))
    # The committed panel froze the real HF files' digests (--pod-manifest); this pod's stand-in files are refrozen in
    # its copy, as the selector would freeze them from this pod's record.
    panel = json.loads(PANEL.read_text())
    for case in panel["benchmarks"]["libero_pro"]["cases"]:
        row = suites[case["suite"]]["tasks"][case["task_id"]]
        case["files"] = {"bddl": row["bddl_sha256"], "init": row["init_states_sha256"],
                         "base_bddl": row["base_bddl_sha256"]}
    write(oeh / PANEL.relative_to(REPO), json.dumps(panel, indent=2) + "\n")
    pod["accounts"] = write(campaign / "codex-accounts-astra.txt", "/fixture/codex-login\n")


class LiberoProCompileTest(unittest.TestCase):
    """The committed spec compiles both its conditions into configs the loader and its preflight accept; an OEH fast
    arm compiles from the fast template too."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_libero_pro(self.pod)
        text = SPEC.read_text(encoding="utf-8")
        for key, pin in (("libero_pro", PIN), ("xpolicylab", PINS["xpolicylab"])):
            text = text.replace(pin, self.pod["heads"][key])  # the fixture repos stand in for the pinned checkouts
        self.spec = write(self.tmp / SPEC.name, text.replace(ACCOUNTS, str(self.pod["accounts"])))
        import yaml
        data = yaml.safe_load(text)
        data["conditions"][1] = {"id": FAST, "role": "oeh_fast", "display_name": "OpenWAM through OEH (fast)"}
        del data["review"]
        data["comparisons"][0].update(id="direct_vs_oeh_fast", right="oeh_fast")
        data["benchmarks"]["libero_pro"]["templates"] = {"fast": f"${{oeh}}/{FAST_TEMPLATE}"}
        self.fast_spec = write(self.tmp / "libero-pro-fast.json", json.dumps(data))
        self.dev = case_ids(LISTS / "dev-cases.txt")

    def tearDown(self):
        self.temp.cleanup()

    def compile(self, name: str, spec: Path | None = None, **kwargs) -> dict:
        return compile_matrix(spec or self.spec, self.tmp / name, roots=self.pod["roots"], **kwargs)

    def assert_accepted(self, case: dict) -> None:
        """The case config loads, freezes and passes preflight for every condition, as `matrix run` launches it."""
        path = Path(case["config"])
        with applied(launch_environment(path)):
            config = load_config(path)
            self.assertEqual(config.panel.case_id, case["case_id"])
            config.freeze_shared()
            for condition_id, condition in config.conditions.items():
                config.freeze_condition(condition)
                plan = AttemptPlan("preflight-only", config.split, config.scenario(42, condition_id), condition,
                                   self.tmp / "never-run" / condition_id)
                self.assertEqual(config.make_scenario().preflight(plan), [], (case["case_id"], condition_id))

    def test_dev_cases_compile_into_configs_the_loader_and_its_preflight_accept(self):
        lock = self.compile("dev", roles=["dev"])
        self.assertEqual([case["case_id"] for case in lock["cases"]], self.dev)
        self.assertEqual(lock["benchmarks"]["libero_pro"]["emitter"], "final")
        pro = self.pod["campaign"] / "LIBERO-PRO/libero/libero"
        oeh = self.pod["oeh"]
        spec = load_spec(self.spec, self.pod["roots"])
        self.assertIn(str(self.pod["manifest"]), lock["sources"])
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text())
            settings = data["benchmark_settings"]
            config = LiberoConfig.load(Path(case["config"]))
            self.assertEqual((config.benchmark, list(config.conditions)), ("libero_pro", [DIRECT, REVIEW]))
            self.assertEqual(dict(config.protocol), config._protocol_from_pinned())
            self.assertEqual((settings["source_commit"], settings["protocol"]["max_steps"]),
                             (self.pod["heads"]["libero_pro"], 600))
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             f"{oeh}/python/oeh-plugins:{oeh}/python/oeh-eval:{oeh}/python/oeh-policy:{oeh}/python/oeh-sdk")
            self.assert_accepted(case)
            suite, base = settings["suite"], pro_suite(settings["suite"])[0]
            name = settings["task_name"]
            for path in (pro / "bddl_files" / suite / f"{name}.bddl", pro / "bddl_files" / base / f"{name}.bddl",
                         pro / "init_files" / suite / f"{name}.pruned_init"):
                self.assertIn(str(path), lock["sources"])
            review = data["conditions"][REVIEW]
            self.assertEqual((review["model"]["teacher_model_id"], review["model"]["teacher_inputs"]),
                             ("gpt-6-astra", LIBERO_TEACHER_INPUTS))
            # One native action per official call in both arms: equal budgets, so the pair can match.
            self.assertEqual(review["budgets"], data["conditions"][DIRECT]["budgets"])
            frozen = json.loads(Path(review["configuration"]["policy_config"]).read_text())
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["native"]["suite"],
                              frozen["native"]["task_id"], frozen["native_step_limit"], frozen["benchmark_root"]),
                             ("review", "libero_pro", suite, settings["task_id"], 600, str(pro.parents[1])))
            self.assertTrue(frozen["official_client_config"].endswith("/benchmarks/libero/policy_config.yml"))
            # The official server's executed chunk is the candidate; the harness's own rows get decision_seconds.
            self.assertEqual((frozen["max_chunk_steps"], frozen["decision_seconds"]), (10, 60))
            # Every variant keeps the base task's name, which keys the teacher's goal-only note.
            self.assertEqual(frozen["review"]["task"], name)
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            self.assertEqual((frozen["review"]["control_hz"], frozen["review"]["first_call_extra_seconds"]), (20, 185))
            self.assertTrue(frozen["control_hz_source"].startswith("LIBERO-PRO eafdb80"))
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            self.assertEqual(frozen["review"]["teacher"]["codex_accounts_file"], str(self.pod["accounts"]))
            self.assertEqual(model_call_seconds(frozen), 290)  # 300 s official request_timeout less the 10 s margin
            self.assertEqual(frozen["osc_controller"]["python"], review["policy"]["eval_env"] + "/bin/python")
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            teacher_files = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                                   for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher_files, ["libero_pro/SKILL.md", "libero_pro/task_context.json",
                                             "libero_pro/teacher_context.md", "teacher/gate_prompt.md"])
        verify_lock(self.tmp / "dev/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.libero_pro (B3), served by the LIBERO family's Provider module: the campaign
        compiles through the row (the Provider's emit, once per case, on ctx.benchmark 'libero_pro'), `matrix run`'s
        load reaches the adapter through the row's own switch (enabled_libero_pro, the only active row), and what the
        Model reads is pinned: the chunk the official server executes, the official client config, the teacher inputs
        and the teacher files by content. Byte equality with the compiler before the move is G1-bench's."""
        from oeh_eval import libero_provider, plugins
        from oeh_eval.libero_official import FOLDERS
        from oeh_eval.libero_openwam import OFFICIAL_SERVER_FLAGS
        emitted, loaded, emit, enabled = [], [], libero_provider.emit, libero_provider.enabled_libero_pro

        def spy_emit(ctx, case):
            emitted.append((ctx.benchmark, case["case_id"]))
            return emit(ctx, case)

        def spy_enabled(cfg):
            loaded.append((cfg.get("adapter"), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        with patch.object(libero_provider, "emit", spy_emit):
            lock = self.compile("g6", roles=["dev"])
        self.assertEqual(emitted, [("libero_pro", case["case_id"]) for case in lock["cases"]])
        self.assertTrue(lock["cases"])
        for case in lock["cases"]:
            path = Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), libero_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.libero_pro"])
            with patch.object(libero_provider, "enabled_libero_pro", spy_enabled), \
                    applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(loaded[-1], ("libero_pro", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("libero_pro"))
            self.assertEqual(data["benchmark_settings"]["openwam_server"]["flags"], OFFICIAL_SERVER_FLAGS)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             frozen["configuration_sha256"])
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["max_chunk_steps"],
                              frozen["official_server"]),
                             ("review", "libero_pro", OFFICIAL_SERVER_FLAGS["inference_horizon"],
                              OFFICIAL_SERVER_FLAGS))
            self.assertTrue(frozen["official_client_config"].endswith(
                f"/benchmarks/{FOLDERS['libero_pro']}/policy_config.yml"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], LIBERO_TEACHER_INPUTS)
            teacher = {name: digest for name, digest in frozen["identity_files"].items()
                       if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(REPO).as_posix() for name in teacher),
                             [f"python/oeh-policy/oeh_policy/teacher/{name}" for name in (
                                 "gate_prompt.md", "libero_pro/SKILL.md", "libero_pro/task_context.json",
                                 "libero_pro/teacher_context.md")])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assert_accepted(case)

    def test_a_first_call_beyond_the_official_request_timeout_is_refused(self):
        import yaml
        data = yaml.safe_load(self.spec.read_text(encoding="utf-8"))
        data["review"]["first_call_extra_seconds"] = 186
        slow = write(self.tmp / "slow.json", json.dumps(data))
        with self.assertRaisesRegex(CompileError, r"review: the OEH server's first call may take 291 s .* more than "
                                                  r"the 300 s the official libero_pro client allows one request "
                                                  r"\(benchmarks/libero/policy_config.yml request_timeout 300"):
            self.compile("slow", slow, case_ids=[self.dev[0]])

    def test_an_oeh_fast_arm_compiles_from_the_fast_template(self):
        [case] = self.compile("fast", self.fast_spec, case_ids=[self.dev[0]])["cases"]
        data = json.loads(Path(case["config"]).read_text())
        self.assertEqual(list(data["conditions"]), [DIRECT, FAST])
        self.assert_accepted(case)
        frozen = json.loads(Path(data["conditions"][FAST]["configuration"]["policy_config"]).read_text())
        self.assertEqual((frozen["benchmark"], frozen["mode"], frozen["max_chunk_steps"], frozen["native_step_limit"]),
                         ("libero_pro", "fast", 1, 600))
        self.assertNotIn("review", frozen)

    def test_compile_refuses_a_case_its_record_does_not_back(self):
        case = self.dev[0]  # libero_spatial_object__0__i27
        suite, index, start = "libero_spatial_object", 0, 27
        name = task_map(TASK_MAP)[suite][index]
        record = json.loads(self.pod["manifest"].read_text())

        def refused(label: str, message: str) -> None:
            with self.subTest(label), self.assertRaisesRegex(CompileError, message):
                self.compile(label, case_ids=[case])

        def recorded(**changes) -> None:
            data = copy.deepcopy(record)
            data["suites"][suite]["tasks"][index].update(changes)
            self.pod["manifest"].write_text(json.dumps(data))

        recorded(init_states=start)
        refused("short", f"init_state_index {start}, but {suite}/{name}.pruned_init holds {start} init states")
        recorded(init_states_sha256="0" * 64)
        refused("digest", "the task files differ from state/libero-pro-manifest.json")
        self.pod["manifest"].unlink()
        refused("missing", "run ops/pod/32_libero_pro.sh")
        self.pod["manifest"].write_text(json.dumps(record))
        package = self.pod["campaign"] / "LIBERO-PRO/libero/libero"
        perturbed = package / "bddl_files" / suite / f"{name}.bddl"
        perturbed.write_bytes((package / "bddl_files/libero_spatial" / f"{name}.bddl").read_bytes())
        refused("no-op", "byte-identical to the base task's")
        perturbed.write_text(perturbed_bddl(name, suite))
        self.assertEqual([item["case_id"] for item in self.compile("restored", case_ids=[case])["cases"]], [case])


class LiberoProSpecTest(unittest.TestCase):
    """One review configuration for the LIBERO family: the spec's review block and defaults are LIBERO-Plus's."""

    def test_the_review_block_and_defaults_are_libero_plus_s(self):
        spec, plus, guard = load_spec(SPEC), load_spec(PLUS_SPEC), load_spec(GUARD_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        self.assertEqual(spec["review"], plus["review"])
        self.assertEqual(spec["defaults"], plus["defaults"])
        # Both are the RoboDojo formal round's review arm without its guard; the spec says why the one value differs.
        robodojo = {key: value for key, value in guard["review"].items() if key != "guard"}
        self.assertEqual(set(spec["review"]), set(robodojo))
        self.assertEqual(sorted(key for key in robodojo if spec["review"][key] != robodojo[key]),
                         ["first_call_extra_seconds"])
        self.assertEqual(model_call_seconds({"mode": "review", "review": spec["review"]}), 300 - CLIENT_MARGIN_SECONDS)
        self.assertEqual(list(spec["benchmarks"]), ["libero_pro"])
        self.assertEqual(list(spec["benchmarks"]["libero_pro"]["templates"]), ["review"])
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / REVIEW_TEMPLATE).read_text(encoding="utf-8"))
        review = {key: value for key, value in template["review"].items() if key not in ("task", "control_hz",
                                                                                         "limits")}
        self.assertEqual(review, spec["review"])
        self.assertEqual((template["benchmark"], template["mode"], template["review"]["control_hz"],
                          template["max_chunk_steps"], template["decision_seconds"]),
                         ("libero_pro", "review", 20, 10, spec["defaults"]["decision_seconds"]))
        plus = json.loads((REPO / "python/oeh-policy/examples/libero-plus-review.template.json").read_text())
        self.assertEqual(template["review"]["limits"], plus["review"]["limits"])
        self.assertEqual(template["review_workspace"]["workspace_bounds_m"],
                         plus["review_workspace"]["workspace_bounds_m"])
        self.assertEqual(scan([REPO / REVIEW_TEMPLATE]), [])


class LiberoProTeacherNotesTest(unittest.TestCase):
    """teacher/libero_pro/task_context.json: one goal-only note per base task, keyed by the name every variant keeps."""

    def test_every_base_task_and_every_panel_case_has_a_goal_only_note(self):
        from oeh_policy import teacher
        names = task_map(TASK_MAP)
        notes = json.loads((teacher.prompt_dir("libero_pro") / "task_context.json").read_text())["notes"]
        self.assertEqual(list(notes), [name for base in SUITES for name in names[base]])
        for base in SUITES:
            for kind in RUNNABLE:
                self.assertEqual(names[f"{base}_{kind}"], names[base])  # the perturbed suites keep the names
        for case in json.loads(PANEL.read_text())["benchmarks"]["libero_pro"]["cases"]:
            self.assertEqual(libero_review_task(case)[0], case["task_name"])
            self.assertEqual(teacher.task_context(case["task_name"], "libero_pro"),
                             {"task": case["task_name"], "process": notes[case["task_name"]]})
        # The appearance words LIBERO-PRO's object variants change (libero_ood/ood_object.yaml) and the size words.
        appearance = re.compile(r"\b(black|white|yellow|red|green|blue|brown|wooden|porcelain|akita|bigger|smaller)\b",
                                re.IGNORECASE)
        self.assertEqual({name: note for name, note in notes.items() if appearance.search(note)}, {})


if __name__ == "__main__":
    unittest.main()
