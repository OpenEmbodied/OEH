"""The OEH review-mode spec (docs/openwam-gpt-hybrid/design.md): its call bound, its compile, and key hygiene."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import shutil

from oeh_eval.credentials import scan
from oeh_eval.matrix import CompileError, compile_matrix, load_spec
from oeh_eval.matrix_emit import model_call_seconds
from oeh_eval.tables import structural_role
from oeh_policy.model import Model

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import PINS, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60.yaml"
V4_SPEC = PACKAGE / "examples/matrix/robodojo-hybrid-v4-dev.yaml"
REVIEW_CONDITION = "  - {id: openwam_oeh_review, role: oeh_review, display_name: OpenWAM reviewed through OEH}\n"
DEV_CASES = REPO / "experiments/openwam-gpt-hybrid/dev-cases.txt"
FORMAL_CASES = REPO / "experiments/openwam-gpt-hybrid/formal-cases.txt"


def cases(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


class ReviewBoundTest(unittest.TestCase):
    def test_compile_bound_is_the_models_own_timeout_for_every_mode(self):
        review = {"call_seconds": 90, "first_call_extra_seconds": 5}
        configs = [{"mode": "fast", "decision_seconds": 60, "first_decision_seconds": 30},
                   {"mode": "fast", "decision_seconds": 20, "first_decision_seconds": 45},
                   {"mode": "hybrid", "decision_seconds": 25, "first_decision_seconds": 30},
                   {"mode": "review", "decision_seconds": 20, "review": review}]
        for cfg in configs:
            model = SimpleNamespace(cfg=cfg, runtime=None)  # before the first call: the longest bound
            self.assertEqual(model_call_seconds(cfg), Model._timeout(model), cfg["mode"])
            later = SimpleNamespace(cfg=cfg, runtime=SimpleNamespace(calls=3))
            self.assertLessEqual(Model._timeout(later), model_call_seconds(cfg))

    def test_the_review_spec_fits_the_official_client_and_names_only_a_credential_path(self):
        spec = load_spec(SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [("openwam_direct", "direct"), ("openwam_oeh_review", "oeh_review")])
        bound = model_call_seconds({"mode": "review", "decision_seconds": spec["defaults"]["decision_seconds"],
                                    "review": spec["review"]})
        self.assertLessEqual(bound, 120)  # RoboDojo's official client cuts a call at 120 s
        teacher = spec["review"]["teacher"]
        # Formal-protocol amendments 2-3: GPT-6 Astra on the user's Codex quota; the spec names the file listing the Codex
        # login directories (paths only; each login stays in its directory).
        self.assertEqual((teacher["api"], teacher["model"], teacher["reasoning_effort"]),
                         ("codex_app_server", "gpt-6-astra", "xhigh"))
        self.assertTrue(teacher["codex_accounts_file"].startswith("/workspace/"))
        self.assertNotIn("api_key_file", teacher)
        self.assertEqual(scan([SPEC]), [])  # the credential scanner the tables and pulls use

    def test_case_lists_are_the_papers_fifty_and_one_development_case_per_task(self):
        formal, dev = cases(FORMAL_CASES), cases(DEV_CASES)
        self.assertEqual((len(formal), len(set(formal)), len(dev)), (50, 50, 10))
        self.assertFalse(set(formal) & set(dev))
        tasks = lambda ids: sorted({case.split("__")[0] for case in ids})
        self.assertEqual(tasks(formal), tasks(dev))
        self.assertEqual(len(tasks(dev)), 10)


class ReviewSpecPodTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        text = SPEC.read_text(encoding="utf-8")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        self.spec = write(self.tmp / "robodojo-review-panel60.yaml", text)
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def test_review_configs_freeze_the_spec_teacher_and_the_case_task(self):
        out = self.tmp / "review"
        lock = compile_matrix(self.spec, out, roots=self.pod["roots"], state=self.pod["state"], roles=["pilot"])
        self.assertEqual(lock["warnings"] if "warnings" in lock else [], [])
        spec = load_spec(self.spec, self.pod["roots"])
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), ["openwam_direct", "openwam_oeh_review"])
            model = data["conditions"]["openwam_oeh_review"]["model"]
            self.assertEqual(model["teacher_model_id"], "gpt-6-astra")
            self.assertNotIn("codex_weekly_quota_max_percent", model)  # the Codex quota gate does not apply
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(frozen["mode"], "review")
            panel_task = next(item["task"] for item in self.pod["panel"]["benchmarks"]["robodojo"]["cases"]
                              if item["case_id"] == case["case_id"])
            self.assertEqual(frozen["review"]["task"], panel_task)
            self.assertEqual(frozen["review"]["teacher"]["codex_accounts_file"],
                             spec["review"]["teacher"]["codex_accounts_file"])
            self.assertLessEqual(model_call_seconds(frozen), 120)
            teacher_files = [path for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path]
            self.assertEqual(sorted(Path(p).name for p in teacher_files),
                             ["SKILL.md", "gate_prompt.md", "task_context.json", "teacher_context.md",
                              "terminal_contract.md"])
            self.assertNotIn("brain", frozen)
            self.assertNotIn("escalation", frozen)

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.robodojo (B8): the committed review spec compiles through the row (its Provider's
        spec_check once at load, a no-op as the compiler ran none for RoboDojo there; emit once per case; freeze once per
        review case; no compiler-table entry and no compiler code left), `matrix run`'s load reaches the adapter through
        the row's own switch (the only active row), and what the Model reads is pinned: the frozen review block, the
        32-row chunk, the teacher inputs, and the teacher files by content. RoboDojo's own refusals still run per case, in
        emit, so a spec they refuse loads and fails to compile, as before the move. Byte equality with the compiler
        before the move is G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        import collections
        from oeh_eval import matrix_emit, plugins, robodojo_provider
        from oeh_eval.matrix import verify_lock
        from oeh_eval.record import sha_file
        from oeh_eval.registry import applied, launch_environment, load_config
        calls = collections.defaultdict(list)
        emit, freeze, spec_check, enabled = (robodojo_provider.emit, robodojo_provider.freeze,
                                             robodojo_provider.spec_check, robodojo_provider.enabled)

        def spy_spec_check(spec, block, declared, name):
            calls["spec_check"].append((list(declared), name))
            return spec_check(spec, block, declared, name)

        def spy_emit(ctx, case):
            calls["emit"].append((ctx.benchmark, case["case_id"]))
            return emit(ctx, case)

        def spy_freeze(template, output, python):
            calls["freeze"].append(Path(output).parent.name)
            return freeze(template, output, python)

        def spy_enabled(cfg):
            calls["enabled"].append((plugins.named(cfg), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
            self.assertNotIn("robodojo", table)
        self.assertFalse(hasattr(matrix_emit, "emit_robodojo"))
        with patch.object(robodojo_provider, "spec_check", spy_spec_check), \
                patch.object(robodojo_provider, "emit", spy_emit), patch.object(robodojo_provider, "freeze", spy_freeze):
            lock = compile_matrix(self.spec, self.tmp / "g6", roots=self.pod["roots"], state=self.pod["state"],
                                  roles=["pilot"])
            spec = load_spec(self.spec, self.pod["roots"])  # a load alone runs the check too, before any case
        case_ids = [case["case_id"] for case in lock["cases"]]
        self.assertEqual(len(case_ids), 3)
        self.assertEqual(calls["spec_check"], [(["direct", "oeh_review"], "robodojo")] * 2)
        self.assertEqual(sorted(calls["emit"]), sorted(("robodojo", case_id) for case_id in case_ids))
        self.assertEqual(sorted(calls["freeze"]), sorted(case_ids))
        tasks = {item["case_id"]: item["task"] for item in self.pod["panel"]["benchmarks"]["robodojo"]["cases"]}
        for case in lock["cases"]:
            path = Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), robodojo_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.robodojo"])
            with patch.object(robodojo_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(calls["enabled"][-1], ("robodojo", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("robodojo"))
            review = data["conditions"]["openwam_oeh_review"]
            self.assertEqual(review["model"]["teacher_inputs"], [
                "cam_head", "cam_left_wrist", "cam_right_wrist", "ee_state", "gripper_command_ledger",
                "episode_start_ee_state", "task_instruction", "task_context", "native_step", "openwam_candidate",
                "previous_decision_record"])
            self.assertEqual(review["configuration"]["configuration_ref"], case["policy_configs"]["oeh_review"]["sha256"])
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 25, "empty_candidate_holds": 3, "first_call_extra_seconds": 0,
                "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
                    "correction_max_translation_m": 0.05, "home_max_steps": 32, "home_open_threshold": 0.8,
                    "row_max_rotation_rad": 0.1, "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": tasks[case["case_id"]],
                "task_source": f"task panel case {case['case_id']}",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": spec["review"]["teacher"]["codex_accounts_file"],
                            "codex_program": "codex", "context_images": 6, "image_max_edge": 480, "max_attempts": 4,
                            "max_invalid": 6, "max_output_tokens": None, "model": "gpt-6-astra",
                            "prices_usd_per_million": None, "prune_above_tokens": 180000,
                            "reasoning_effort": "xhigh", "request_timeout_s": 150, "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            keys = ("schema", "mode", "max_chunk_steps", "embodiment")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.v1", "mode": "review", "max_chunk_steps": 32,
                              "embodiment": "dual_arm_ee16"})
            self.assertNotIn("benchmark", frozen)  # RoboDojo is the policy's default benchmark, named by no key
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(Path(name).parents[1]).as_posix() for name in teacher),
                             ["teacher/SKILL.md", "teacher/gate_prompt.md", "teacher/task_context.json",
                              "teacher/teacher_context.md", "teacher/terminal_contract.md"])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
        verify_lock(self.tmp / "g6/matrix.lock.json")
        # The block's keys are the row's: a key only another benchmark's block may set is unknown at load.
        text = self.spec.read_text(encoding="utf-8")
        other = write(self.tmp / "other-key.yaml", text.replace("    adapter: robodojo\n",
                                                                "    adapter: robodojo\n    genmanip_environment: {}\n"))
        with self.assertRaisesRegex(CompileError, r"benchmarks.robodojo: unknown keys \['genmanip_environment'\]"):
            load_spec(other, self.pod["roots"])
        # RoboDojo's own refusal still runs per case, in emit: the spec loads, its compile is refused.
        long_call = write(self.tmp / "long-call.yaml", text.replace("  call_seconds: 90\n", "  call_seconds: 200\n"))
        load_spec(long_call, self.pod["roots"])
        with self.assertRaisesRegex(CompileError, "more than the 120 s the official RoboDojo client allows one call"):
            compile_matrix(long_call, self.tmp / "long-call", roots=self.pod["roots"], state=self.pod["state"],
                           roles=["pilot"])


class HybridV4SpecTest(unittest.TestCase):
    """OEH hybrid v4's development spec: the review spec's teacher, consulted only when OpenWAM stalls."""

    def test_the_v4_spec_reuses_the_review_teacher_and_names_only_a_credential_path(self):
        roots = {"oeh": "/workspace/oeh-checkout", "campaign": "/workspace/oeh-campaign"}  # each spec has its own checkout
        spec, review = load_spec(V4_SPEC, roots), load_spec(SPEC, roots)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [("openwam_direct", "direct"), ("openwam_oeh_hybrid_v4", "oeh_hybrid_v4")])
        logins = lambda block: {**block, "teacher": {k: v for k, v in block["teacher"].items()
                                                     if k != "codex_accounts_file"}}
        self.assertEqual(logins(spec["review"]), logins(review["review"]))  # the same teacher and call bound
        # Its own Codex logins file: v4 never draws on the logins of the review run T1 while T1 runs.
        self.assertEqual(spec["review"]["teacher"]["codex_accounts_file"],
                         "/workspace/oeh-campaign/codex-accounts-v4.txt")
        self.assertNotEqual(spec["review"]["teacher"]["codex_accounts_file"],
                            review["review"]["teacher"]["codex_accounts_file"])
        self.assertEqual(spec["benchmarks"], review["benchmarks"])
        self.assertEqual(spec["hybrid_v4"]["on_stall"]["max_teacher_decisions"], 24)
        self.assertEqual(spec["defaults"]["split"], "development")
        self.assertEqual(scan([V4_SPEC]), [])

    def test_the_hybrid_v4_block_goes_with_its_condition(self):
        text = V4_SPEC.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            def load(changed):
                path = Path(tmp) / "spec.yaml"
                path.write_text(changed, encoding="utf-8")
                return load_spec(path)

            without_condition = text.replace(
                "  - {id: openwam_oeh_hybrid_v4, role: oeh_hybrid_v4,\n", "  - {id: openwam_oeh_review, role: oeh_review,\n")
            with self.assertRaisesRegex(CompileError, "declares none"):
                load(without_condition)
            with self.assertRaisesRegex(CompileError, "exactly on_stall"):
                load(text.replace("hybrid_v4:\n  on_stall:\n", "hybrid_v4:\n  every_stall:\n"))
            with self.assertRaisesRegex(CompileError, "max_teacher_decisions"):
                load(text.replace("max_teacher_decisions: 24", "max_teacher_decisions: 0"))
            with self.assertRaisesRegex(CompileError, "every-chunk teacher"):
                load(text.replace("review:\n  call_seconds: 90\n", "review:\n  schedule: on_stall\n  call_seconds: 90\n"))


class HybridV4SpecPodTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        self.text = V4_SPEC.read_text(encoding="utf-8")
        for key, pin in self.pod["heads"].items():
            self.text = self.text.replace(PINS[key], pin)
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def compile(self, name, text):
        spec = write(self.tmp / f"{name}.yaml", text)
        lock = compile_matrix(spec, self.tmp / name, roots=self.pod["roots"], state=self.pod["state"], roles=["pilot"])
        self.assertEqual(lock["warnings"] if "warnings" in lock else [], [])
        return lock, load_spec(spec, self.pod["roots"])

    def test_v4_configs_freeze_the_review_teacher_on_the_on_stall_schedule(self):
        lock, spec = self.compile("v4", self.text)
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), ["openwam_direct", "openwam_oeh_hybrid_v4"])
            model = data["conditions"]["openwam_oeh_hybrid_v4"]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_schedule"]), ("gpt-6-astra", "on_stall"))
            self.assertEqual(structural_role(data["conditions"]["openwam_oeh_hybrid_v4"]), "oeh_hybrid_v4")
            path = Path(case["policy_configs"]["oeh_hybrid_v4"]["path"])
            self.assertEqual(path.name, "hybrid_v4.frozen.json")
            frozen = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["review"]["schedule"]), ("review", "on_stall"))
            self.assertEqual(frozen["review"]["on_stall"], spec["hybrid_v4"]["on_stall"])
            self.assertEqual(frozen["review"]["teacher"]["codex_accounts_file"],
                             spec["review"]["teacher"]["codex_accounts_file"])
            self.assertLessEqual(model_call_seconds(frozen), 120)
            teacher_files = [path for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path]
            self.assertEqual(sorted(Path(p).name for p in teacher_files),
                             ["SKILL.md", "gate_prompt.md", "on_stall.md", "task_context.json",
                              "teacher_context.md", "terminal_contract.md"])

    def test_review_and_v4_in_one_lock_freeze_apart(self):
        text = self.text.replace("conditions:\n", "conditions:\n" + REVIEW_CONDITION, 1)
        lock, _ = self.compile("both", text)
        for case in lock["cases"]:
            review = Path(case["policy_configs"]["oeh_review"]["path"])
            v4 = Path(case["policy_configs"]["oeh_hybrid_v4"]["path"])
            self.assertEqual((review.name, v4.name), ("review.frozen.json", "hybrid_v4.frozen.json"))
            review = json.loads(review.read_text(encoding="utf-8"))
            self.assertNotIn("schedule", review["review"])  # the every-chunk teacher, as in T1
            self.assertFalse(any(path.endswith("/on_stall.md") for path in review["identity_files"]))
            self.assertEqual(json.loads(v4.read_text(encoding="utf-8"))["review"]["schedule"], "on_stall")



COMPARE = {name: PACKAGE / f"examples/matrix/robodojo-teacher-compare-{name}.yaml" for name in ("gpt", "claude")}


class TeacherCompareSpecTest(unittest.TestCase):
    """The GPT and Claude review arms of the small-sample teacher comparison: one file apart only in the teacher."""

    def test_the_two_specs_differ_only_in_campaign_conditions_and_the_teachers_provider(self):
        gpt, claude = (load_spec(COMPARE[name]) for name in ("gpt", "claude"))
        provider = {"api", "model", "reasoning_effort", "codex_accounts_file", "codex_program", "claude_accounts_file",
                    "claude_program", "api_key_file", "base_url"}
        for key in set(gpt) | set(claude):
            if key in ("campaign_id", "conditions", "comparisons", "review"):
                continue
            self.assertEqual(gpt.get(key), claude.get(key), key)
        strip = lambda review: {**review, "teacher": {k: v for k, v in review["teacher"].items() if k not in provider}}
        self.assertEqual(strip(gpt["review"]), strip(claude["review"]))
        self.assertEqual((gpt["review"]["teacher"]["reasoning_effort"], claude["review"]["teacher"]["reasoning_effort"]),
                         ("xhigh", "xhigh"))
        self.assertEqual([c["role"] for c in gpt["conditions"]], ["direct", "oeh_review", "oeh_hybrid_v4"])
        self.assertEqual([c["role"] for c in claude["conditions"]], ["oeh_review", "oeh_hybrid_v4"])
        self.assertEqual(gpt["hybrid_v4"], claude["hybrid_v4"])
        self.assertEqual(gpt["hybrid_v4"], load_spec(V4_SPEC)["hybrid_v4"])  # v4's development settings
        self.assertEqual((claude["review"]["teacher"]["api"], claude["review"]["teacher"]["model"]),
                         ("claude_code", "claude-opus-5-5"))
        self.assertEqual(scan(list(COMPARE.values())), [])


class TeacherCompareSpecPodTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        self.specs = {}
        for name, path in COMPARE.items():
            text = path.read_text(encoding="utf-8")
            for key, pin in self.pod["heads"].items():
                text = text.replace(PINS[key], pin)
            self.specs[name] = write(self.tmp / path.name, text)
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def test_the_compare_queue_runs_each_case_in_both_locks_alternating_the_order(self):
        """One pinned commit, two locks, one case list: a pod takes a case and runs it in both locks before the next."""
        import subprocess
        import sys
        ops = REPO / "experiments/openwam-gpt-hybrid/ops"
        dirs = {}
        for name, spec in self.specs.items():
            dirs[name] = self.tmp / f"{name}-queue"
            compile_matrix(spec, dirs[name], roots=self.pod["roots"], state=self.pod["state"], roles=["pilot", "real"])
        env = {**os.environ, "COMPARE_STATE": str(self.tmp / "compare-state"),
               "PYTHONPATH": os.pathsep.join([str(ops), os.environ.get("PYTHONPATH", "")])}

        def take(runner="r1"):
            out = subprocess.run([sys.executable, str(ops / "compare_take.py"), runner, str(dirs["gpt"]), str(dirs["claude"])],
                                 env=env, capture_output=True, text=True, check=True)
            return out.stdout.split()

        order = list(json.loads((dirs["gpt"] / "matrix.lock.json").read_text())["cases"])
        self.assertGreaterEqual(len(order), 2)
        first, second = take(), take("r2")
        self.assertEqual(first, ["RUN", order[0]["case_id"], str(dirs["gpt"]), str(dirs["claude"])])
        self.assertEqual(second, ["RUN", order[1]["case_id"], str(dirs["claude"]), str(dirs["gpt"])])
        for _ in order[2:]:
            self.assertEqual(take()[0], "RUN")
        self.assertEqual(take(), ["DONE"])  # every case taken recently, none sealed: nothing to pick yet
        taken = self.tmp / "compare-state" / "assigned" / order[0]["case_id"] / "taken"
        os.utime(taken, (0, 0))  # its pod died long ago: the case is picked again, with its original lock order
        self.assertEqual(take("r3"), first)

    def test_both_locks_compile_the_two_by_two(self):
        """Teacher (GPT, Claude) x schedule (every chunk, on stall): each lock freezes both schedules for its teacher."""
        for name, spec in self.specs.items():
            lock = compile_matrix(spec, self.tmp / f"{name}-2x2", roots=self.pod["roots"], state=self.pod["state"],
                                  roles=["pilot"])
            case = lock["cases"][0]
            review = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            v4 = json.loads(Path(case["policy_configs"]["oeh_hybrid_v4"]["path"]).read_text(encoding="utf-8"))
            self.assertNotIn("schedule", review["review"])
            self.assertEqual(v4["review"]["schedule"], "on_stall")
            self.assertEqual(v4["review"]["teacher"], review["review"]["teacher"])
            self.assertEqual({k: v for k, v in v4["review"].items() if k not in ("schedule", "on_stall")},
                             review["review"])

    def test_both_locks_compile_and_freeze_their_own_teacher(self):
        frozen = {}
        for name, spec in self.specs.items():
            lock = compile_matrix(spec, self.tmp / name, roots=self.pod["roots"], state=self.pod["state"],
                                  roles=["pilot"])
            case = lock["cases"][0]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            condition = next(c for c in data["conditions"].values() if c["model"].get("teacher_model_id")
                             and "teacher_schedule" not in c["model"])
            frozen[name] = (condition["model"],
                            json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8")))
        self.assertEqual(frozen["gpt"][0]["teacher_model_id"], "gpt-6-astra")
        self.assertEqual(frozen["claude"][0]["teacher_model_id"], "claude-opus-5-5")
        self.assertTrue(frozen["claude"][0]["teacher_provider"].startswith("Claude Code"))
        gpt_review, claude_review = frozen["gpt"][1]["review"], frozen["claude"][1]["review"]
        self.assertEqual(claude_review["teacher"]["claude_accounts_file"], "/workspace/oeh-campaign/claude-accounts.txt")
        self.assertEqual({k: v for k, v in gpt_review.items() if k not in ("teacher", "task_source")},
                         {k: v for k, v in claude_review.items() if k not in ("teacher", "task_source")})


if __name__ == "__main__":
    unittest.main()
