"""LIBERO-Plus review: the oeh_review condition's compile, its adapter checks, the run files and the tables.

The compile runs against test_matrix's fixture pod (pinned OpenWAM loop files, fixture LIBERO-Plus checkout and
simulator env) with the real review template and teacher prompt set; the panel selection runs on a synthetic task
space with the real script, and the committed panel is checked against the panels that already ran. The selection
is also re-run against the pinned upstream checkouts when OEH_TEST_LIBERO_ROOT, OEH_TEST_LIBERO_PLUS_ROOT and
OEH_TEST_OPENWAM_ROOT name them (it must reproduce the committed files byte for byte).
"""

from collections import Counter
import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import libero as libero_adapter
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.libero import LiberoConfig
from oeh_eval.libero_emit import LIBERO_TEACHER_INPUTS, libero_review_task
from oeh_eval.matrix import compile_matrix, load_spec
from oeh_eval.matrix_emit import CLIENT_MARGIN_SECONDS, CompileError, model_call_seconds
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM, build_tables, render_markdown

import fixture_campaigns as fx
from fixture_campaigns import ok
from test_matrix import PINS, add_libero, build_pod, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
OPS = PACKAGE / "ops/panel"
SPEC = PACKAGE / "examples/matrix/libero-plus-review-panel50.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
TEMPLATE = "python/oeh-policy/examples/libero-plus-review.template.json"
PANEL = PACKAGE / "examples/task-panel-libero-plus-panel50.json"
FORMAL = REPO / "experiments/openwam-gpt-hybrid/libero-plus/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/libero-plus/dev-cases.txt"
CARDS = {split: PACKAGE / f"examples/study/libero-plus-review-{split}.yaml" for split in ("dev", "formal")}
REVIEW = "openwam_oeh_review"
DIRECT = "openwam_direct"
SWEEP_CATEGORIES = ("Camera Viewpoints", "Sensor Noise", "Robot Initial States")


def load_script(name: str):
    if str(OPS) not in sys.path:
        sys.path.insert(0, str(OPS))  # the script imports its siblings (select_lp_sweep, select_panel_v2)
    spec = importlib.util.spec_from_file_location(name, OPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def git_commit(path: Path) -> str:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm",
                    "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


class ReviewCompileTest(unittest.TestCase):
    """The spec's review condition compiles on the fixture pod into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_libero(self.pod)
        shutil.copy(REPO / TEMPLATE, write(self.pod["oeh"] / TEMPLATE, ""))
        self.accounts = write(self.pod["campaign"] / "codex-accounts-astra.txt", "/fixture/codex-login\n")
        self.environ = patch.dict(os.environ, {"FAKE_COUNTER": str(self.tmp / "runner-calls.txt")})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def spec(self, name: str = "spec", edit=None) -> Path:
        """The committed spec on the fixture pod: its pins, the pod's campaign panel (whose LIBERO-Plus cases the
        fixture checkout holds) and a credential file that exists."""
        text = SPEC.read_text(encoding="utf-8")
        for key in ("libero_plus", "xpolicylab"):
            text = text.replace(PINS[key], self.pod["heads"][key])
        text = text.replace("task-panel-libero-plus-panel50.json", "task-panel.json")
        text = text.replace("roles: [dev, formal]", "roles: [pilot, real]")
        text = text.replace("/workspace/oeh-campaign/codex-accounts-astra.txt", str(self.accounts))
        data = yaml.safe_load(text)
        if edit is not None:
            edit(data)
        return write(self.tmp / f"{name}.yaml", yaml.safe_dump(data, sort_keys=False))

    def preflight(self, path: Path, config=None) -> dict[str, list[str]]:
        with applied(launch_environment(path)):
            config = config or load_config(path)
            config.freeze_shared()
            scenario = config.make_scenario()
            issues = {}
            for condition_id, condition in config.conditions.items():
                config.freeze_condition(condition)
                plan_ = AttemptPlan("preflight-only", config.split, config.scenario(config.seeds[0], condition_id),
                                    condition, self.tmp / "never-run" / condition_id)
                issues[condition_id] = scenario.preflight(plan_)
        return issues

    def test_review_configs_freeze_the_spec_teacher_the_case_task_and_the_official_chunk(self):
        lock = compile_matrix(self.spec(), self.tmp / "out", roots=self.pod["roots"], benchmarks=["libero_plus"])
        panel = json.loads((self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
        cases = {case["case_id"]: case for case in panel["benchmarks"]["libero_plus"]["cases"]}
        self.assertEqual([case["case_id"] for case in lock["cases"]], list(cases))
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, REVIEW])
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]),
                             ("gpt-6-astra", LIBERO_TEACHER_INPUTS))
            self.assertNotIn("gpt_model_id", model)
            self.assertNotIn("codex_weekly_quota_max_percent", model)  # the Codex quota gate does not apply
            # One native action per official call in both arms: equal budgets, so the pair can match.
            self.assertEqual(data["conditions"][REVIEW]["budgets"], data["conditions"][DIRECT]["budgets"])
            self.assertEqual(data["conditions"][REVIEW]["budgets"]["max_chunk_steps"], 1)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["max_chunk_steps"]),
                             ("review", "libero_plus", 10))
            panel_case = cases[case["case_id"]]
            language = panel_case["category"] == "Language Instructions"
            self.assertEqual(frozen["review"]["task"], None if language else panel_case["base_task"])
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            self.assertEqual((frozen["review"]["control_hz"], frozen["review"]["first_call_extra_seconds"]), (20, 185))
            self.assertTrue(frozen["control_hz_source"].startswith("LIBERO-Plus 4976dc3"))
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            self.assertEqual(frozen["osc_controller"]["python"],
                             data["conditions"][REVIEW]["policy"]["eval_env"] + "/bin/python")
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            self.assertEqual((frozen["native"]["suite"], frozen["native"]["task_id"], frozen["native_step_limit"]),
                             (panel_case["suite"], panel_case["task_id"], panel_case["max_steps"]))
            teacher_files = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                                   for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher_files, ["libero_plus/SKILL.md", "libero_plus/task_context.json",
                                             "libero_plus/teacher_context.md", "teacher/gate_prompt.md"])
            self.assertEqual(model_call_seconds(frozen), 290)  # 300 s official request_timeout less the 10 s margin
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{p}") for p in ("oeh-plugins", "oeh-eval",
                                                                                     "oeh-policy", "oeh-sdk")))
            config = LiberoConfig.load(Path(case["config"]))
            self.assertEqual(config.panel.case_id, case["case_id"])
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.libero_plus (B3), served by the LIBERO family's Provider module: the campaign
        compiles through the row (the Provider's emit, once per case, on ctx.benchmark 'libero_plus'), `matrix run`'s
        load reaches the adapter through the row's own switch (enabled_libero_plus, the only active row), and what the
        Model reads is pinned: the chunk the official server executes, the official client config, the teacher inputs
        and the teacher files by content. Byte equality with the compiler before the move is G1-bench's."""
        from oeh_eval import libero_provider, plugins
        from oeh_eval.libero_official import FOLDERS
        from oeh_eval.libero_openwam import OFFICIAL_SERVER_FLAGS
        emitted, loaded, emit, enabled = [], [], libero_provider.emit, libero_provider.enabled_libero_plus

        def spy_emit(ctx, case):
            emitted.append((ctx.benchmark, case["case_id"]))
            return emit(ctx, case)

        def spy_enabled(cfg):
            loaded.append((cfg.get("adapter"), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        with patch.object(libero_provider, "emit", spy_emit):
            lock = compile_matrix(self.spec(), self.tmp / "g6", roots=self.pod["roots"],
                                  benchmarks=["libero_plus"])
        self.assertEqual(emitted, [("libero_plus", case["case_id"]) for case in lock["cases"]])
        self.assertTrue(lock["cases"])
        for case in lock["cases"]:
            path = Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), libero_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.libero_plus"])
            with patch.object(libero_provider, "enabled_libero_plus", spy_enabled), \
                    applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(loaded[-1], ("libero_plus", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("libero_plus"))
            self.assertEqual(data["benchmark_settings"]["openwam_server"]["flags"], OFFICIAL_SERVER_FLAGS)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             frozen["configuration_sha256"])
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["max_chunk_steps"],
                              frozen["official_server"]),
                             ("review", "libero_plus", OFFICIAL_SERVER_FLAGS["inference_horizon"],
                              OFFICIAL_SERVER_FLAGS))
            self.assertTrue(frozen["official_client_config"].endswith(
                f"/benchmarks/{FOLDERS['libero_plus']}/policy_config.yml"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], LIBERO_TEACHER_INPUTS)
            teacher = {name: digest for name, digest in frozen["identity_files"].items()
                       if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(REPO).as_posix() for name in teacher),
                             [f"python/oeh-policy/oeh_policy/teacher/{name}" for name in (
                                 "gate_prompt.md", "libero_plus/SKILL.md", "libero_plus/task_context.json",
                                 "libero_plus/teacher_context.md")])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])

    def test_a_first_call_beyond_the_official_request_timeout_is_refused(self):
        spec = self.spec("slow", lambda data: data["review"].update(first_call_extra_seconds=186))
        with self.assertRaisesRegex(CompileError, r"review: the OEH server's first call may take 291 s .* more than "
                                                  r"the 300 s the official libero_plus client allows one request "
                                                  r"\(benchmarks/libero-plus/policy_config.yml request_timeout 300"):
            compile_matrix(spec, self.tmp / "slow", roots=self.pod["roots"], benchmarks=["libero_plus"],
                           roles=["pilot"])

    def test_hybrid_v4_is_refused_off_robodojo(self):
        on_stall = yaml.safe_load((PACKAGE / "examples/matrix/robodojo-hybrid-v4-dev.yaml").read_text())["hybrid_v4"]

        def v4(data):
            data["conditions"][1] = {"id": "openwam_oeh_hybrid_v4", "role": "oeh_hybrid_v4", "display_name": "v4"}
            data["hybrid_v4"] = on_stall
            data["comparisons"][0]["right"] = "oeh_hybrid_v4"
        with self.assertRaisesRegex(CompileError, "oeh_hybrid_v4 .* runs on RoboDojo only"):
            compile_matrix(self.spec("v4", v4), self.tmp / "v4", roots=self.pod["roots"], benchmarks=["libero_plus"],
                           roles=["pilot"])

    def test_the_adapter_checks_the_review_arm_against_its_frozen_config(self):
        lock = compile_matrix(self.spec(), self.tmp / "out", roots=self.pod["roots"], benchmarks=["libero_plus"],
                              roles=["pilot"])
        path = Path(lock["cases"][0]["config"])
        config = LiberoConfig.load(path)
        review = config.conditions[REVIEW]

        def issues(condition=review, **patches):
            with contextlib.ExitStack() as stack:
                for name, value in patches.items():
                    stack.enter_context(patch.object(libero_adapter, name, value))
                changed = dataclasses.replace(config, conditions={**config.conditions, REVIEW: condition})
                return self.preflight(path, changed)[REVIEW]
        self.assertEqual(issues(), [])
        # The registry gates the mode: a benchmark whose runtime has no review mode refuses the frozen config.
        self.assertIn("OEH policy config mode 'review'; libero_plus runs fast or hybrid",
                      issues(reviewable=lambda: ("robodojo",)))
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertTrue(any("teacher_model_id 'another-model' must name the frozen review teacher's model "
                            "'gpt-6-astra'" in item for item in issues(other)))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        self.accounts.unlink()
        self.assertTrue(any("credential file" in item and "does not exist" in item for item in issues()))


class ReviewTaskTest(unittest.TestCase):
    def test_the_task_is_the_base_task_and_none_for_a_reworded_instruction(self):
        case = {"case_id": "libero_plus__camera__goal__1", "category": "Camera Viewpoints", "base_task": "base",
                "task_name": "base_view_1"}
        self.assertEqual(libero_review_task(case), ("base", "task panel case libero_plus__camera__goal__1 base_task"))
        self.assertEqual(libero_review_task({**case, "category": "Language Instructions"})[0], None)
        plain = {"case_id": "libero_goal__3__i0", "domain": "goal", "task_name": "put_the_bowl_on_the_plate"}
        self.assertEqual(libero_review_task(plain)[0], "put_the_bowl_on_the_plate")


class SpecTest(unittest.TestCase):
    def test_the_review_block_is_robodojos_formal_round_without_its_guard(self):
        spec, guard = load_spec(SPEC), load_spec(GUARD_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        robodojo = {key: value for key, value in guard["review"].items() if key != "guard"}
        self.assertEqual(spec["review"]["teacher"], robodojo["teacher"])  # api, model, effort, logins file, timings
        different = sorted(key for key in robodojo if spec["review"].get(key) != robodojo[key])
        self.assertEqual(different, ["first_call_extra_seconds"])  # the comment beside it says why
        self.assertEqual(set(spec["review"]), set(robodojo))
        self.assertEqual(model_call_seconds({"mode": "review", "review": spec["review"]}), 300 - CLIENT_MARGIN_SECONDS)
        self.assertEqual(spec["defaults"]["wall_seconds"], guard["defaults"]["wall_seconds"])
        self.assertEqual(list(spec["benchmarks"]), ["libero_plus"])
        self.assertEqual(spec["benchmarks"]["libero_plus"]["checkpoint"]["revision"],
                         "110b07e4d5581c81520a77419cbb0e9371df231b")
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        review = {key: value for key, value in template["review"].items() if key not in ("task", "control_hz",
                                                                                         "limits")}
        self.assertEqual(review, spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (20, 10))

    def test_both_study_cards_check_offline(self):
        for split, (cases, file) in {"dev": (12, DEV), "formal": (60, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["cases"], listed(file))
            self.assertEqual((len(planned["cases"]), len(planned["tasks"])), (cases, 3))
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            self.assertEqual(planned["card"]["study"]["split"], "development" if split == "dev" else "test")


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 60 formal cases (one per category x level x suite cell) and 12 development
    cases, disjoint, never a task that already ran."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["libero_plus"]
        self.cases = self.entry["cases"]

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for role, path, count in (("formal", FORMAL, 60), ("dev", DEV, 12)):
            ids = listed(path)
            self.assertEqual(ids, [case["case_id"] for case in self.cases if case["role"] == role])
            self.assertEqual(len(set(ids)), count)
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual(list(self.panel["benchmarks"]), ["libero_plus"])
        self.assertEqual(self.entry["status"], "frozen")

    def test_strata_split_and_exclusions(self):
        formal = [case for case in self.cases if case["role"] == "formal"]
        dev = [case for case in self.cases if case["role"] == "dev"]
        def count(cases, *keys):
            return {k: sum(tuple(c[x] for x in keys) == k for c in cases)
                    for k in {tuple(c[x] for x in keys) for c in cases}}
        self.assertEqual(sorted(count(formal, "category").values()), [20, 20, 20])
        self.assertEqual(set(count(formal, "category", "difficulty_level", "suite").values()), {1})
        self.assertEqual(len(count(formal, "category", "difficulty_level", "suite")), 60)
        self.assertEqual(set(count(dev, "category", "suite").values()), {1})
        self.assertEqual(len(count(dev, "category", "suite")), 12)
        self.assertEqual({case["category"] for case in self.cases}, set(SWEEP_CATEGORIES))
        split = self.entry["selection"]["base_task_split"]
        for case in formal:
            self.assertIn(case["base_task"], split[case["suite"]]["test"])
        for case in dev:
            self.assertIn(case["base_task"], split[case["suite"]]["dev"])
        ran = {}
        for relative, digest in self.entry["selection"]["excluded_panels"].items():
            self.assertEqual(hashlib.sha256((REPO / relative).read_bytes()).hexdigest(), digest, relative)
            for case in json.loads((REPO / relative).read_text())["benchmarks"]["libero_plus"]["cases"]:
                ran[(case["suite"], case["task_id"])] = case
        self.assertFalse({(case["suite"], case["task_id"]) for case in formal} & set(ran))
        sweep = json.loads((PACKAGE / "examples/task-panel-lp-sweep.json").read_text())
        sweep = {case["case_id"]: case for case in sweep["benchmarks"]["libero_plus"]["cases"]}
        for case in dev:  # the lp-sweep's own case, field for field
            self.assertEqual({k: v for k, v in case.items() if k != "role"},
                             {k: v for k, v in sweep[case["case_id"]].items() if k != "role"})

    @unittest.skipUnless(all(os.environ.get(name) for name in ("OEH_TEST_LIBERO_ROOT", "OEH_TEST_LIBERO_PLUS_ROOT",
                                                                "OEH_TEST_OPENWAM_ROOT")),
                         "set OEH_TEST_LIBERO_ROOT, OEH_TEST_LIBERO_PLUS_ROOT and OEH_TEST_OPENWAM_ROOT to the pinned "
                         "checkouts")
    def test_the_script_reproduces_the_committed_files_from_the_pinned_checkouts(self):
        select = load_script("select_libero_plus_panel50")
        code = select.main(["--libero", os.environ["OEH_TEST_LIBERO_ROOT"], "--libero-plus",
                            os.environ["OEH_TEST_LIBERO_PLUS_ROOT"], "--openwam", os.environ["OEH_TEST_OPENWAM_ROOT"],
                            "--repo", str(REPO), "--check"])
        self.assertEqual(code, 0)


class SelectionRuleTest(unittest.TestCase):
    """The selection rule on a synthetic task space: seeded and reproducible, stratified, disjoint, fresh."""

    BASES = 10
    OTHER = "Light Conditions"  # outside the lp-sweep space: never drawn

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.select = load_script("select_libero_plus_panel50")
        suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        bases = {suite: [f"{suite}_base_{index}" for index in range(self.BASES)] for suite in suites}
        tasks, rows = {}, {}
        for suite in suites:
            names = []
            for base in bases[suite]:
                for category in (*SWEEP_CATEGORIES, self.OTHER):
                    for level in range(1, 6):
                        for variant in range(2):
                            names.append((f"{base}_{category.split()[0].lower()}_{level}_{variant}", category, level))
            tasks[suite] = [name for name, _, _ in names]
            rows[suite] = [{"id": index + 1, "name": name, "category": category, "difficulty_level": level}
                           for index, (name, category, level) in enumerate(names)]
        self.libero = self.tmp / "LIBERO"
        write(self.libero / "libero/libero/benchmark/libero_suite_task_map.py", f"libero_task_map = {bases!r}\n")
        self.plus = self.tmp / "LIBERO-plus"
        write(self.plus / "libero/libero/benchmark/libero_suite_task_map.py", f"libero_task_map = {tasks!r}\n")
        write(self.plus / "libero/libero/benchmark/task_classification.json", json.dumps(rows))
        self.openwam = self.tmp / "OpenWAM"
        write(self.openwam / "benchmarks/libero-plus/policy_config.yml",
              "max_steps_by_suite:\n  libero_spatial: 600\n  libero_object: 600\n  libero_goal: 600\n"
              "  libero_10: 700\n")
        pins = {"libero": git_commit(self.libero), "libero_plus": git_commit(self.plus),
                "xpolicylab": git_commit(self.openwam)}
        self.pins = patch.object(self.select, "PINS", pins)
        self.pins.start()
        # The panels that already ran: an lp-sweep drawn by its own script, and a campaign panel case.
        sweep_script = load_script("select_lp_sweep")
        sweep = sweep_script.select(self.plus, self.libero, self.openwam)
        self.repo = self.tmp / "repo"
        write(self.repo / self.select.RAN[0], json.dumps({"schema": "oeh.eval.task_panel.v1",
                                                          "benchmarks": {"libero_plus": sweep}}))
        self.campaign_case = {"case_id": "campaign", "suite": "libero_goal", "task_id": 0, "role": "real"}
        write(self.repo / self.select.RAN[1], json.dumps({"schema": "oeh.eval.task_panel.v1", "benchmarks": {
            "libero_plus": {"status": "frozen", "cases": [self.campaign_case]}}}))
        self.sweep = sweep["cases"]

    def tearDown(self):
        self.pins.stop()
        self.temp.cleanup()

    def run_script(self, *extra: str) -> tuple[int, str]:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = self.select.main(["--libero", str(self.libero), "--libero-plus", str(self.plus), "--openwam",
                                     str(self.openwam), "--repo", str(self.repo), *extra])
        return code, stderr.getvalue()

    def test_the_rule_is_reproducible_stratified_and_never_reuses_a_task(self):
        files = self.select.build(self.libero, self.plus, self.openwam, self.repo)
        self.assertEqual(files, self.select.build(self.libero, self.plus, self.openwam, self.repo))
        self.assertEqual(self.run_script("--check")[0], 1)  # nothing written yet
        self.assertEqual(self.run_script(), (0, ""))
        self.assertEqual(self.run_script("--check"), (0, ""))
        for path, data in files.items():
            self.assertEqual((self.repo / path).read_bytes(), data)
        (self.repo / self.select.DEV).write_text("edited\n")
        code, stderr = self.run_script("--check")
        self.assertEqual((code, stderr.strip()), (1, f"differs: {self.select.DEV}"))
        entry = json.loads(files[self.select.PANEL])["benchmarks"]["libero_plus"]
        formal = [case for case in entry["cases"] if case["role"] == "formal"]
        dev = [case for case in entry["cases"] if case["role"] == "dev"]
        self.assertEqual((len(formal), len(dev)), (60, 12))
        cells = Counter((c["category"], c["difficulty_level"], c["suite"]) for c in formal)
        self.assertEqual((len(cells), set(cells.values())), (60, {1}))  # one case in every cell
        seen = []
        fill = self.select.fill_cases
        def spy(first, *rest):
            seen.append(list(first))
            return fill(first, *rest)
        with patch.object(self.select, "fill_cases", spy):
            self.select.build(self.libero, self.plus, self.openwam, self.repo)
        self.assertEqual(formal[:50], seen[0])  # the first draw (50) stands; the fill only adds the 10 empty cells
        self.assertEqual(len(seen[0]), 50)
        for category in SWEEP_CATEGORIES:
            self.assertEqual(sorted(case["suite"] for case in dev if case["category"] == category),
                             sorted({c["suite"] for c in formal}))
        split = entry["selection"]["base_task_split"]
        self.assertTrue(all(len(halves["dev"]) == len(halves["test"]) == 5 for halves in split.values()))
        self.assertTrue(all(case["base_task"] in split[case["suite"]]["test"] for case in formal))
        self.assertTrue(all(case["base_task"] in split[case["suite"]]["dev"] for case in dev))
        ran = {(case["suite"], case["task_id"]) for case in self.sweep} | {("libero_goal", 0)}
        self.assertFalse({(case["suite"], case["task_id"]) for case in formal} & ran)
        sweep_ids = {case["case_id"] for case in self.sweep}
        self.assertTrue({case["case_id"] for case in dev} <= sweep_ids)
        self.assertNotIn(self.OTHER, {case["category"] for case in entry["cases"]})
        self.assertEqual(entry["selection"]["rng_seed"], "oeh-libero-plus-review-panel50/v1")
        formal_list = files[self.select.FORMAL].decode()
        self.assertTrue(formal_list.startswith("# Formal cases: "))
        self.assertEqual([line for line in formal_list.splitlines() if not line.startswith("#")],
                         [case["case_id"] for case in formal])
        self.assertTrue(files[self.select.DEV].decode().startswith("# Development cases: 12 lp-sweep cases"))

    def test_the_selection_does_not_depend_on_what_the_runs_recorded(self):
        before = self.select.build(self.libero, self.plus, self.openwam, self.repo)
        path = self.repo / self.select.RAN[0]
        data = json.loads(path.read_text())
        for index, case in enumerate(data["benchmarks"]["libero_plus"]["cases"]):
            case["direct_success"] = index % 2 == 0  # an outcome beside each sweep case is never read
        path.write_text(json.dumps(data))
        after = self.select.build(self.libero, self.plus, self.openwam, self.repo)
        def cases(files):
            return json.loads(files[self.select.PANEL])["benchmarks"]["libero_plus"]["cases"]
        self.assertEqual(cases(before), cases(after))  # only the recorded hash of the edited panel changes

    def test_a_checkout_off_its_pin_is_refused(self):
        with patch.object(self.select, "PINS", {**self.select.PINS, "libero_plus": "0" * 40}):
            with self.assertRaisesRegex(SystemExit, "not at the pinned libero_plus commit"):
                self.run_script()


class ReviewTablesTest(unittest.TestCase):
    """A LIBERO-Plus campaign with a direct and a review arm tabulates role 4 and counts the teacher's calls."""

    def test_libero_plus_direct_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = fx.conditions(root)
            review = json.loads(json.dumps(raw[fx.ROLE_IDS["oeh_hybrid"]]))
            review["display_name"] = "OpenWAM reviewed by GPT-6 Astra through OEH (review mode)"
            for key in ("gpt_model_id", "gpt_provider", "gpt_inputs"):
                review["model"].pop(key, None)
            # The fixture benchmark's model_call rows name fx.GPT; the arm counts the calls of its own teacher.
            review["model"].update(teacher_model_id=fx.GPT, teacher_inputs=list(LIBERO_TEACHER_INPUTS))
            specs = fx.parse_conditions({fx.ROLE_IDS["direct"]: raw[fx.ROLE_IDS["direct"]], REVIEW: review})
            comparisons = fx.parse_comparisons([{"id": "direct_vs_oeh_review", "left": fx.ROLE_IDS["direct"],
                                                 "right": REVIEW, "match_on": ["seed", "initial_observation_sha256"],
                                                 "require_equal": ["budgets", "compute"]}], specs)
            source = write(root / "configs/review.json", json.dumps({"fixture": "libero_plus"}))
            config = fx.FakeConfig(source, "libero_plus", "put_the_wine_bottle_on_the_rack_view_1", (10000,),
                                   "development", specs, comparisons,
                                   {fx.ROLE_IDS["direct"]: ok(False), REVIEW: ok(True, codex_calls=3)},
                                   panel_case="libero_plus__camera__goal__1095")
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                fx.run_campaign(config, root / "runs/libero_plus/case")
            tables = build_tables([root / "runs"])
        table = tables["benchmarks"]["libero_plus"]
        self.assertEqual(table["roles_active"], ["direct", "oeh_review"])
        [row] = table["cases"]
        self.assertEqual((row["cells"]["oeh_review"]["codex_calls"], row["cells"]["oeh_review"]["codex_tokens"]),
                         (3, 3000))
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_review-direct" and d["basis"] == "planned")
        self.assertEqual((delta["pairs"], delta["b_only"]), (1, 1))
        text = render_markdown(tables)
        self.assertIn("| 1 Direct | 4 OEH review | Δ 4−1 (p, n) |", text)
        self.assertIn(DETERMINISM["libero_plus"], text)


if __name__ == "__main__":
    unittest.main()
