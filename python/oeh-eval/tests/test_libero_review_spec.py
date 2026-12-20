"""LIBERO's review study: the registry's review flag, panel50 v1 and its selector, the study cards, the spec, its
compile with the real review template and teacher prompt set, and the teacher's task notes.

The panel is regenerated from fixtures: LIBERO-PRO's task-map extract (fixtures/libero_pro), whose four base suites are
LIBERO 8f1084e's (the selector checks them by content), and the pinned OpenWAM benchmarks/libero/policy_config.yml
(fixtures/openwam_fa431ec). The compile tests use test_matrix's fixture pod with a LIBERO checkout holding the pinned
task map and a BDDL and init file for every task. With OEH_TEST_LIBERO_ROOT (a LIBERO 8f1084e clone) the selector also
runs on the real task map, and every task of the panel is checked to have its BDDL file and 50 init states there.
"""

import json
import os
from pathlib import Path
import pickletools
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from libero_world import PINNED, git_commit
from test_matrix import PINS, build_pod, checkpoint, sim_env, write

from oeh_eval import study
from oeh_eval.benchmarks import REGISTRY, reviewable
from oeh_eval.credentials import scan
from oeh_eval.contracts import AttemptPlan
from oeh_eval.libero import SUITES, LiberoConfig, _check_panel, task_map
from oeh_eval.libero_emit import LIBERO_TEACHER_INPUTS, libero_review_task
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CLIENT_MARGIN_SECONDS, CompileError, model_call_seconds
from oeh_eval.panel import load_case
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/libero-review-panel50.yaml"
PLUS_SPEC = PACKAGE / "examples/matrix/libero-plus-review-panel50.yaml"
REVIEW_TEMPLATE = Path("python/oeh-policy/examples/libero-review.template.json")
ACCOUNTS = "/workspace/oeh-campaign/codex-accounts-astra.txt"
PANEL = PACKAGE / "examples/task-panel-libero-panel50.json"
CAMPAIGN_PANEL = PACKAGE / "examples/task-panel.json"
LISTS = REPO / "experiments/openwam-gpt-hybrid/libero"
CARDS = PACKAGE / "examples/study"
SELECT = PACKAGE / "ops/panel/select_libero_panel50.py"
TASK_MAP = HERE / "fixtures/libero_pro/libero_suite_task_map.py"  # its four base suites are LIBERO 8f1084e's
FILES = ("python/oeh-eval/examples/task-panel-libero-panel50.json",
         "experiments/openwam-gpt-hybrid/libero/formal-cases.txt", "experiments/openwam-gpt-hybrid/libero/dev-cases.txt")
# The six base LIBERO cases of the campaign panel (task-panel.json), which already ran.
RAN = {"libero_spatial__0__i0", "libero_object__9__i16", "libero_goal__9__i10", "libero_spatial__6__i29",
       "libero_10__3__i40", "libero_10__2__i38"}
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"


def case_ids(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]


def names() -> dict[str, list[str]]:
    return {suite: task_map(TASK_MAP)[suite] for suite in SUITES}


def select(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SELECT), *argv], capture_output=True, text=True)


class LiberoRegistryTest(unittest.TestCase):
    def test_libero_is_wired_and_reviewable_on_the_libero_loop(self):
        item = REGISTRY["libero"]
        self.assertEqual((item.status, item.review, item.action_space, item.openwam_folder),
                         ("wired", True, "libero_eef10", "libero"))
        self.assertIn("libero", reviewable())
        self.assertEqual(load_spec(SPEC)["benchmarks"]["libero"]["pins"]["libero"], PINS["libero"])


class LiberoPanelTest(unittest.TestCase):
    """panel50 v1: 40 strata (suite x task), 3 formal cases each; 12 development cases, 3 tasks per suite."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.entry = json.loads(PANEL.read_text())["benchmarks"]["libero"]

    def tearDown(self):
        self.temp.cleanup()

    def test_the_script_regenerates_the_panel_and_both_lists_byte_for_byte(self):
        repo = self.tmp / "repo"
        shutil.copy(CAMPAIGN_PANEL, write(repo / CAMPAIGN_PANEL.relative_to(REPO), ""))
        result = select("--task-map", str(TASK_MAP), "--openwam", str(PINNED), "--repo", str(repo))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), list(FILES))
        for path in FILES:
            self.assertEqual((repo / path).read_bytes(), (REPO / path).read_bytes(), path)
        checked = select("--task-map", str(TASK_MAP), "--openwam", str(PINNED), "--repo", str(REPO), "--check")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        (repo / FILES[2]).write_text("stale\n")
        stale = select("--task-map", str(TASK_MAP), "--openwam", str(PINNED), "--repo", str(repo), "--check")
        self.assertEqual((stale.returncode, stale.stderr.strip()), (1, f"differs: {FILES[2]}"))

    def test_the_inputs_are_checked_by_content(self):
        other = write(self.tmp / "map.py", TASK_MAP.read_text().replace("pick_up_the_ketchup", "pick_up_the_mustard"))
        result = select("--task-map", str(other), "--openwam", str(PINNED), "--repo", str(REPO), "--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("the four suites are not LIBERO 8f1084e's", result.stderr)
        openwam = self.tmp / "OpenWAM"
        shutil.copytree(PINNED, openwam)
        config = openwam / "benchmarks/libero/policy_config.yml"
        config.write_text(config.read_text().replace("seed: 42", "seed: 7"))
        result = select("--task-map", str(TASK_MAP), "--openwam", str(openwam), "--repo", str(REPO), "--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not XPolicyLab fa431ec's", result.stderr)

    def test_every_task_is_a_stratum_and_the_development_set_is_disjoint_by_case(self):
        cases, tasks = self.entry["cases"], names()
        formal = [case for case in cases if case["role"] == "formal"]
        dev = [case for case in cases if case["role"] == "dev"]
        self.assertEqual((len(formal), len(dev), len(cases)), (120, 12, 132))
        strata = [f"{suite}__{task_id}" for suite in SUITES for task_id in range(10)]
        self.assertEqual(self.entry["selection"]["strata"], strata)
        self.assertEqual({stratum: sum(case["domain"] == stratum for case in formal) for stratum in strata},
                         dict.fromkeys(strata, 3))
        self.assertEqual({suite: sum(case["suite"] == suite for case in dev) for suite in SUITES},
                         dict.fromkeys(SUITES, 3))
        self.assertEqual(len({case["domain"] for case in dev}), 12)  # three distinct tasks per suite
        self.assertEqual(self.entry["selection"]["development_tasks"],
                         {suite: sorted(case["task_id"] for case in dev if case["suite"] == suite) for suite in SUITES})
        self.assertFalse({case["case_id"] for case in formal} & {case["case_id"] for case in dev})
        # The campaign panel's six base cases already ran: none is drawn again, and the panel says which they are.
        campaign = json.loads(CAMPAIGN_PANEL.read_text())["benchmarks"]["libero"]["cases"]
        self.assertEqual({case["case_id"] for case in campaign}, RAN)
        self.assertEqual(self.entry["selection"]["excluded"]["case_ids"], [case["case_id"] for case in campaign])
        self.assertFalse({case["case_id"] for case in cases} & RAN)
        for case in cases:
            with self.subTest(case=case["case_id"]):
                self.assertEqual(tasks[case["suite"]][case["task_id"]], case["task_name"])
                self.assertEqual(case["case_id"], f"{case['suite']}__{case['task_id']}__i{case['init_state_index']}")
                self.assertEqual(case["domain"], f"{case['suite']}__{case['task_id']}")
                self.assertEqual((case["seed"], case["max_steps"]), (42, SUITES[case["suite"]]))
                self.assertTrue(0 <= case["init_state_index"] < 50)
                settings = {"suite": case["suite"], "task_id": case["task_id"], "task_name": case["task_name"],
                            "init_state_index": case["init_state_index"],
                            "protocol": {"seed": 42, "max_steps": SUITES[case["suite"]]}}
                _check_panel("libero", settings, case)  # the adapter binds every case as written
        reference = {"path": str(PANEL), "sha256": sha_file(PANEL), "case_id": dev[0]["case_id"]}
        self.assertTrue(load_case(reference, "libero").complete)

    def test_the_lists_are_the_panels_roles_in_panel_order(self):
        digest = sha_file(PANEL)
        for role, name in (("formal", "formal-cases.txt"), ("dev", "dev-cases.txt")):
            text = (LISTS / name).read_text()
            self.assertIn(f"# Panel sha256: {digest}\n", text)
            self.assertEqual(case_ids(LISTS / name), [c["case_id"] for c in self.entry["cases"] if c["role"] == role])

    @unittest.skipUnless(os.environ.get("OEH_TEST_LIBERO_ROOT"), "set OEH_TEST_LIBERO_ROOT to a LIBERO 8f1084e clone")
    def test_on_the_real_checkout_every_task_has_its_files_and_50_init_states(self):
        root = Path(os.environ["OEH_TEST_LIBERO_ROOT"]) / "libero/libero"
        real = root / "benchmark/libero_suite_task_map.py"
        result = select("--task-map", str(real), "--openwam", str(PINNED), "--repo", str(REPO), "--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        for suite, tasks in names().items():
            for name in tasks:
                with self.subTest(task=f"{suite}/{name}"):
                    self.assertTrue((root / "bddl_files" / suite / f"{name}.bddl").is_file())
                    self.assertEqual(init_states(root / "init_files" / suite / f"{name}.pruned_init"), 50)


def init_states(path: Path) -> int:
    """How many init states a LIBERO .pruned_init holds, read from its pickle opcodes and never unpickled: it is
    torch.save of a numpy array (states x MuJoCo state), whose ndarray state tuple opens (1, shape, ...)."""
    with zipfile.ZipFile(path) as archive:
        data = archive.read(next(name for name in archive.namelist() if name.endswith("data.pkl")))
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data)]
    integers = ("BININT1", "BININT2", "BININT", "LONG1")
    for index, (name, arg) in enumerate(ops[:-1]):
        if name == "MARK" and ops[index + 1] == ("BININT1", 1):
            end = index + 2
            while ops[end][0] in integers:
                end += 1
            if ops[end][0].startswith("TUPLE") and end > index + 2:
                return int(ops[index + 2][1])
    raise ValueError(f"{path}: no ndarray shape in the pickle")


class LiberoStudyCardTest(unittest.TestCase):
    def test_both_cards_pass_the_offline_check_on_the_committed_panel(self):
        for name, cases, tasks in (("dev", 12, 12), ("formal", 120, 40)):
            with self.subTest(card=name):
                loaded = study.load_card(CARDS / f"libero-review-{name}.yaml")
                planned = study.plan(loaded, roots={"oeh": str(REPO)})
                self.assertEqual(planned["errors"], [])
                self.assertEqual(planned["cases"], case_ids(LISTS / f"{name}-cases.txt"))
                self.assertEqual((len(planned["cases"]), len(planned["tasks"])), (cases, tasks))
                self.assertEqual(set(planned["tasks"].values()), {cases // tasks})
                self.assertEqual(planned["arms"], [DIRECT, REVIEW])
                self.assertEqual(planned["model"]["id"], "OpenWAM-Alpha-Sim-LIBERO")
                card = loaded["card"]
                self.assertEqual((card["study"]["split"], card["design"]["reference"], card["design"]["benchmark"]),
                                 ({"dev": "development", "formal": "test"}[name], DIRECT, "libero"))
                # Non-inferiority read from the 90% interval's lower bound: the equivalence goal at a 5 pp margin.
                self.assertEqual(card["design"]["comparisons"], [{"treatment": REVIEW, "goal": "equivalence",
                                                                  "effect_pp": 5, "assumed_discordance_pp": 3}])
                self.assertEqual(card["expect"]["compute"], {"gpu_model": "NVIDIA L40S",
                                                             "driver_version": "580.159.04"})
                if name == "formal":
                    [line] = planned["power"]
                    self.assertGreaterEqual(line["power"], 0.8)
                    self.assertEqual(line["pairs_needed"], 103)
                    self.assertLessEqual(planned["estimate"]["usd"], card["budget"]["max_usd"])


def add_libero_review(pod: dict) -> None:
    """A LIBERO checkout with the pinned task map and a BDDL and init file for every task of its four suites, its
    simulator env, the LIBERO checkpoint, the panel and review template in the oeh checkout, and the teacher's logins
    file (paths only), which the adapter checks."""
    campaign, oeh = pod["campaign"], pod["oeh"]
    root = campaign / "LIBERO"
    package = root / "libero/libero"
    tasks = names()
    write(package / "benchmark/libero_suite_task_map.py", "libero_task_map = " + json.dumps(tasks, indent=4) + "\n")
    for suite, listed in tasks.items():
        for name in listed:
            write(package / "bddl_files" / suite / f"{name}.bddl", f"(define (problem {name}))\n")
            write(package / "init_files" / suite / f"{name}.pruned_init", f"init {suite}/{name}\n")
    pod["heads"]["libero"] = git_commit(root)
    pod["identity"]["libero"] = {"root": str(root), "head": pod["heads"]["libero"]}
    pod["identity"]["checkpoints"]["OpenWAM-Alpha-Sim-LIBERO"] = checkpoint(
        campaign / "checkpoints", "OpenWAM-Alpha-Sim-LIBERO", "110b07e4d5581c81520a77419cbb0e9371df231b",
        "checkpoint_step_10690.safetensors")
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    sim_env(campaign / "envs/libero")
    write(pod["state"] / "pip-freeze-libero.txt", "mujoco==3.3.2\nrobosuite==1.4.0\n")
    for path in (PANEL.relative_to(REPO), REVIEW_TEMPLATE):
        shutil.copy(REPO / path, write(oeh / path, ""))
    pod["accounts"] = write(campaign / "codex-accounts-astra.txt", "/fixture/codex-login\n")


class LiberoCompileTest(unittest.TestCase):
    """The committed spec compiles both its conditions into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_libero_review(self.pod)
        text = SPEC.read_text(encoding="utf-8")
        for key in ("libero", "xpolicylab"):
            text = text.replace(PINS[key], self.pod["heads"][key])  # the fixture repos stand in for the pinned ones
        self.spec = write(self.tmp / SPEC.name, text.replace(ACCOUNTS, str(self.pod["accounts"])))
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
        self.assertEqual(lock["benchmarks"]["libero"]["emitter"], "final")
        package = self.pod["campaign"] / "LIBERO/libero/libero"
        oeh = self.pod["oeh"]
        spec = load_spec(self.spec, self.pod["roots"])
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text())
            settings = data["benchmark_settings"]
            config = LiberoConfig.load(Path(case["config"]))
            self.assertEqual((config.benchmark, list(config.conditions)), ("libero", [DIRECT, REVIEW]))
            self.assertEqual(dict(config.protocol), config._protocol_from_pinned())
            suite, name = settings["suite"], settings["task_name"]
            self.assertEqual((settings["source_commit"], settings["protocol"]["max_steps"]),
                             (self.pod["heads"]["libero"], SUITES[suite]))
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             f"{oeh}/python/oeh-plugins:{oeh}/python/oeh-eval:{oeh}/python/oeh-policy:{oeh}/python/oeh-sdk")
            self.assert_accepted(case)
            for path in (package / "bddl_files" / suite / f"{name}.bddl",
                         package / "init_files" / suite / f"{name}.pruned_init"):
                self.assertIn(str(path), lock["sources"])
            review = data["conditions"][REVIEW]
            self.assertEqual((review["model"]["teacher_model_id"], review["model"]["teacher_inputs"]),
                             ("gpt-6-astra", LIBERO_TEACHER_INPUTS))
            # One native action per official call in both arms: equal budgets, so the pair can match.
            self.assertEqual(review["budgets"], data["conditions"][DIRECT]["budgets"])
            frozen = json.loads(Path(review["configuration"]["policy_config"]).read_text())
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["native"]["suite"],
                              frozen["native"]["task_id"], frozen["native_step_limit"], frozen["benchmark_root"]),
                             ("review", "libero", suite, settings["task_id"], SUITES[suite], str(package.parents[1])))
            self.assertTrue(frozen["official_client_config"].endswith("/benchmarks/libero/policy_config.yml"))
            # The official server's executed chunk is the candidate; the harness's own rows get decision_seconds.
            self.assertEqual((frozen["max_chunk_steps"], frozen["decision_seconds"]), (10, 60))
            # The task's own name keys the teacher's note.
            self.assertEqual(frozen["review"]["task"], name)
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            self.assertEqual((frozen["review"]["control_hz"], frozen["review"]["first_call_extra_seconds"]), (20, 185))
            self.assertTrue(frozen["control_hz_source"].startswith("LIBERO 8f1084e"))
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
            self.assertEqual(teacher_files, ["libero/SKILL.md", "libero/task_context.json", "libero/teacher_context.md",
                                             "teacher/gate_prompt.md"])
        verify_lock(self.tmp / "dev/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.libero (B3): the committed campaign compiles through the row (its Provider's
        emit, once per case, and no compiler-table entry), `matrix run`'s load reaches the adapter through the row's
        own switch (enabled_libero, the only active row), and what the Model reads is pinned: the frozen review block,
        the chunk the official server executes (OFFICIAL_SERVER_FLAGS), the official client config (FOLDERS), the
        teacher inputs, and the teacher files by content. Byte equality with the compiler before the move is
        G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        from oeh_eval import libero_provider, plugins
        from oeh_eval.libero_official import FOLDERS
        from oeh_eval.libero_openwam import OFFICIAL_SERVER_FLAGS
        emitted, loaded, emit, enabled = [], [], libero_provider.emit, libero_provider.enabled_libero

        def spy_emit(ctx, case):
            emitted.append((ctx.benchmark, case["case_id"]))
            return emit(ctx, case)

        def spy_enabled(cfg):
            loaded.append((cfg.get("adapter"), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        with patch.object(libero_provider, "emit", spy_emit):
            lock = self.compile("g6", roles=["dev"])
        self.assertEqual(emitted, [("libero", case_id) for case_id in self.dev])
        cases = {case["case_id"]: case for case in json.loads(PANEL.read_text())["benchmarks"]["libero"]["cases"]}
        for case in lock["cases"]:
            path = Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), libero_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.libero"])
            with patch.object(libero_provider, "enabled_libero", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(loaded[-1], ("libero", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("libero"))
            self.assertEqual(data["benchmark_settings"]["openwam_server"]["flags"], OFFICIAL_SERVER_FLAGS)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             frozen["configuration_sha256"])
            task = cases[case["case_id"]]["task_name"]
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 20, "empty_candidate_holds": 3, "first_call_extra_seconds": 185,
                "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
                    "correction_max_translation_m": 0.05,
                    "home_max_steps": 32, "home_open_threshold": 0.8, "row_max_rotation_rad": 0.1,
                    "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": task, "task_source": f"task panel case {case['case_id']} task_name",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": str(self.pod["accounts"]), "codex_program": "codex",
                            "context_images": 6, "image_max_edge": 480, "max_attempts": 4, "max_invalid": 6,
                            "max_output_tokens": None, "model": "gpt-6-astra", "prices_usd_per_million": None,
                            "prune_above_tokens": 180000, "reasoning_effort": "xhigh", "request_timeout_s": 150,
                            "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            keys = ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment", "official_server")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.libero.v1", "mode": "review", "benchmark": "libero",
                              "max_chunk_steps": OFFICIAL_SERVER_FLAGS["inference_horizon"],
                              "embodiment": "single_arm_eef", "official_server": OFFICIAL_SERVER_FLAGS})
            self.assertTrue(frozen["official_client_config"].endswith(
                f"/benchmarks/{FOLDERS['libero']}/policy_config.yml"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], LIBERO_TEACHER_INPUTS)
            teacher = {name: digest for name, digest in frozen["identity_files"].items()
                       if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(REPO).as_posix() for name in teacher),
                             [f"python/oeh-policy/oeh_policy/teacher/{name}" for name in (
                                 "gate_prompt.md", "libero/SKILL.md", "libero/task_context.json",
                                 "libero/teacher_context.md")])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assert_accepted(case)
        verify_lock(self.tmp / "g6/matrix.lock.json")

    def test_a_first_call_beyond_the_official_request_timeout_is_refused(self):
        import yaml
        data = yaml.safe_load(self.spec.read_text(encoding="utf-8"))
        data["review"]["first_call_extra_seconds"] = 186
        slow = write(self.tmp / "slow.json", json.dumps(data))
        with self.assertRaisesRegex(CompileError, r"review: the OEH server's first call may take 291 s .* more than "
                                                  r"the 300 s the official libero client allows one request "
                                                  r"\(benchmarks/libero/policy_config.yml request_timeout 300"):
            self.compile("slow", slow, case_ids=[self.dev[0]])


class LiberoSpecTest(unittest.TestCase):
    """One review configuration for the LIBERO family: the spec's review block and defaults are LIBERO-Plus's."""

    def test_the_review_block_and_defaults_are_libero_plus_s(self):
        spec, plus = load_spec(SPEC), load_spec(PLUS_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        self.assertEqual(spec["review"], plus["review"])
        self.assertEqual(spec["defaults"], plus["defaults"])
        self.assertEqual(spec["comparisons"], plus["comparisons"])
        self.assertEqual(model_call_seconds({"mode": "review", "review": spec["review"]}), 300 - CLIENT_MARGIN_SECONDS)
        self.assertEqual(list(spec["benchmarks"]), ["libero"])
        block = spec["benchmarks"]["libero"]
        self.assertEqual(list(block["templates"]), ["review"])
        self.assertEqual((block["adapter"], block["sim_env"].rsplit("/", 1)[1], block["sim_freeze"]),
                         ("libero", "libero", "pip-freeze-libero.txt"))
        plus_block = plus["benchmarks"]["libero_plus"]
        for key in ("checkpoint", "inputs", "control_hz", "server_device", "server_ready_seconds", "embodiment"):
            self.assertEqual(block[key], plus_block[key], key)
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / REVIEW_TEMPLATE).read_text(encoding="utf-8"))
        review = {key: value for key, value in template["review"].items() if key not in ("task", "control_hz",
                                                                                         "limits")}
        self.assertEqual(review, spec["review"])
        self.assertEqual((template["benchmark"], template["mode"], template["review"]["control_hz"],
                          template["max_chunk_steps"], template["decision_seconds"]),
                         ("libero", "review", 20, 10, spec["defaults"]["decision_seconds"]))
        native = template["native"]
        self.assertEqual(template["review"]["task"], names()[native["suite"]][native["task_id"]])
        self.assertEqual((native["seed"], native["rng_mode"], native["max_steps"]),
                         (42, "environment", SUITES[native["suite"]]))
        plus = json.loads((REPO / "python/oeh-policy/examples/libero-plus-review.template.json").read_text())
        self.assertEqual(template["review"]["limits"], plus["review"]["limits"])
        self.assertEqual(template["review_workspace"]["workspace_bounds_m"],
                         plus["review_workspace"]["workspace_bounds_m"])
        self.assertEqual(scan([REPO / REVIEW_TEMPLATE]), [])


class LiberoTeacherNotesTest(unittest.TestCase):
    """teacher/libero/task_context.json: one note per task of the four suites, keyed by its task_name."""

    def test_every_task_and_every_panel_case_has_its_note(self):
        from oeh_policy import teacher
        tasks = names()
        notes = json.loads((teacher.prompt_dir("libero") / "task_context.json").read_text())["notes"]
        self.assertEqual(sorted(notes), sorted(name for suite in SUITES for name in tasks[suite]))
        for case in json.loads(PANEL.read_text())["benchmarks"]["libero"]["cases"]:
            self.assertEqual(libero_review_task(case)[0], case["task_name"])
            self.assertEqual(teacher.task_context(case["task_name"], "libero"),
                             {"task": case["task_name"], "process": notes[case["task_name"]]})
        # LIBERO checks an object on another object by contact and a 3 cm offset (check_ontop): every such goal says so.
        on_objects = [name for name in notes if name.startswith("pick_up_the_black_bowl_")] + [
            "put_the_bowl_on_the_plate", "put_the_cream_cheese_in_the_bowl",
            "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
            "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"]
        self.assertEqual(sorted(name for name, note in notes.items() if "within about 3 cm" in note),
                         sorted(on_objects))


if __name__ == "__main__":
    unittest.main()
