"""LIBERO / LIBERO-Plus campaigns through the real pinned single_eval.py.

Every attempt runs real processes: `oeh_eval.libero_launch` starts a policy server
and the official client. The simulator is a stub `libero` package and the model a
fake OpenWAM server (tests/fixtures/libero_fakes); the loop, payload helpers,
transport and EEF10 -> OSC7 conversion are the unmodified pinned files. OEH
conditions additionally need a built kernel in `OEH_TEST_KERNEL`.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pytest

from libero_world import PLUS_PANEL_FILES, LiberoWorld, git_commit, scripted_codex

from oeh_eval.campaign import run_campaign
from oeh_eval.config_common import parse_comparisons, parse_conditions
from oeh_eval.contracts import AttemptPlan
from oeh_eval.libero import (PROTOCOL_KEYS, LiberoConfig, LiberoJudge, LiberoScenario, _check_panel,
                             _check_settings, check_comparisons, plus_bddl_name, plus_init_states_file, task_map)
from oeh_eval.libero_launch import SCHEMA, SERVER_EXITED, main as launch
from oeh_eval.record import validate_record
from oeh_eval.report import _pair

BENCHMARKS = ("libero", "libero_plus")
KERNEL = os.environ.get("OEH_TEST_KERNEL")
GPT = {"gpt_model_id": "gpt-6-sol", "gpt_provider": "codex (scripted codex exec --json stand-in)",
       "gpt_inputs": ["agentview", "eye_in_hand", "achieved_eef10", "gripper_command", "task_instruction",
                      "phase", "previous_receipt"], "usage_source": "codex exec --json turn usage events"}
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
POLICY_EXAMPLES = Path(__file__).resolve().parents[2] / "oeh-policy/examples"
PINNED_LOOP = Path(__file__).parent / "fixtures/openwam_fa431ec/benchmarks"


def events(attempt: Path) -> list[dict]:
    return [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]


def kinds(attempt: Path, kind: str) -> list[dict]:
    return [event["payload"] for event in events(attempt) if event["kind"] == kind]


class LiberoCampaignTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def world(self, benchmark: str) -> LiberoWorld:
        root = self.root / benchmark
        root.mkdir()
        return LiberoWorld(root, benchmark)

    def attempt(self, output: Path, condition: str) -> Path:
        [path] = [p for p in (output / "attempts").iterdir() if p.name.endswith(f"-{condition}")]
        return path

    def test_direct_condition_runs_the_official_loop_and_is_judged_from_results_json(self):
        for benchmark in BENCHMARKS:
            with self.subTest(benchmark=benchmark):
                world = self.world(benchmark)
                config = LiberoConfig.load(world.campaign({"openwam_direct": world.condition("openwam_direct")}))
                output = world.root / "out"
                report = run_campaign(config, output)
                [row] = report["attempts"]
                attempt = self.attempt(output, "openwam_direct")
                log = (attempt / "evidence/runner_log").read_text()
                self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
                start = world.case["init_state_index"]
                self.assertEqual(row["native"]["success"], True)
                self.assertEqual(row["native"]["actual_layout"], f"libero_spatial/{world.case['task_id']}/init{start}")
                native = json.loads((attempt / "native-results/results.json").read_text())
                self.assertEqual((native["trial_start"], native["trial_stop"]), (start, start + 1))
                self.assertEqual(native["trials"][0]["policy_steps"], 3)
                self.assertEqual(native["task"], world.case["task_name"])
                self.assertIn("server ready", log)
                # Live sidecar: one observation and one native action per policy step, settle phase counted.
                summary = kinds(attempt, "evidence_summary")[0]
                self.assertEqual((summary["proposed_actions"], summary["executed_actions"]), (3, 0))
                observations = kinds(attempt, "observation")
                self.assertEqual(len(observations), 3)
                self.assertEqual(observations[0]["fields"], ["images", "prompt", "state"])
                self.assertIsNone(observations[0]["descriptor"]["images"]["right_wrist_camera"])
                self.assertEqual(len(observations[0]["files"]), 2)  # head + wrist PNG bytes as sent
                self.assertEqual(kinds(attempt, "native_settle")[0]["steps"], 30)
                self.assertTrue(all(len(p["action"]) == 7 for p in kinds(attempt, "action_proposed")))
                self.assertNotIn("oracle", json.dumps(observations))
                # Effective runtime config from both processes, compared with the campaign.
                runtime = kinds(attempt, "runtime_config")[0]
                self.assertEqual((runtime["missing"], runtime["differences"]), ([], []))
                self.assertEqual(runtime["effective"]["env"]["resolved"],
                                 {"trial_start": start, "trial_stop": start + 1, "max_steps": 600})
                openwam = runtime["effective"]["openwam"]
                self.assertEqual(openwam["server_args"]["inference_horizon"], 10)
                self.assertEqual(openwam["deploy_cfg"]["inference"]["inference_horizon"], 10)
                self.assertEqual(openwam["ckpt_name"], "checkpoint_step_10690.safetensors")
                self.assertNotIn("port", openwam)
                validate_record(attempt)

    def three_conditions(self, world, fast: Path, hybrid: Path, codex_home: Path) -> Path:
        match = ["seed", "actual_layout", "initial_observation_sha256"]
        equal = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_dir",
                 "policy.checkpoint_name", "model.checkpoint_sha256", "model.normalization_sha256",
                 "inputs.permitted_observations", "inputs.action_limits", "budgets", "compute"]
        return world.campaign(
            {"openwam_direct": world.condition("openwam_direct"),
             "openwam_oeh_fast": world.condition("openwam_oeh_fast", fast),
             "openwam_oeh_hybrid": world.condition("openwam_oeh_hybrid", hybrid, codex_home, **GPT)},
            comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                          "match_on": match, "require_equal": equal},
                         {"id": "oeh_fast_vs_oeh_hybrid", "left": "openwam_oeh_fast",
                          "right": "openwam_oeh_hybrid", "match_on": match,
                          "require_equal": equal + ["policy.endpoint"]}])

    def assert_completed(self, report, output):
        for row in report["attempts"]:
            log = (output / "attempts" / row["attempt_id"] / "evidence/runner_log").read_text()
            self.assertEqual(row["status"], "completed", (row["condition"], row["status_reason"], log[-4000:]))

    @pytest.mark.slow  # two full real-kernel campaigns (both benchmarks), each condition through the official loop
    def test_oeh_fast_matches_direct_through_the_same_loop(self):
        if not KERNEL:
            self.skipTest("set OEH_TEST_KERNEL to a built kernel with distill-sim-ready")
        for benchmark in BENCHMARKS:
            with self.subTest(benchmark=benchmark):
                world = self.world(benchmark)
                fast = world.freeze_oeh("fast", Path(KERNEL))
                match = ["seed", "actual_layout", "initial_observation_sha256"]
                path = world.campaign(
                    {"openwam_direct": world.condition("openwam_direct"),
                     "openwam_oeh_fast": world.condition("openwam_oeh_fast", fast)},
                    comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct",
                                  "right": "openwam_oeh_fast", "match_on": match,
                                  "require_equal": ["policy.policy_dir", "policy.eval_env", "budgets"]}])
                output = world.root / "out"
                report = run_campaign(LiberoConfig.load(path), output)
                self.assert_completed(report, output)
                pairs = report["matched_comparisons"][str(world.settings()["protocol"]["seed"])]
                self.assertEqual(pairs["direct_vs_oeh_fast"]["status"], "matched", pairs)
                self.assertTrue(pairs["direct_vs_oeh_fast"]["action_parity_exact"])
                self.assertEqual(pairs["direct_vs_oeh_fast"]["action_counts"], [3, 3])
                attempt = self.attempt(output, "openwam_oeh_fast")
                summary = kinds(attempt, "evidence_summary")[0]
                self.assertEqual((summary["oeh_admissions"], summary["oeh_receipts"], summary["executed_actions"]),
                                 (3, 3, 3))
                self.assertEqual(len(kinds(attempt, "native_action_submitted")), 3)
                self.assertEqual(len(kinds(attempt, "attempt_closed")), 1)  # final OEH events reached the sidecar
                self.assertEqual(kinds(attempt, "attempt_closed")[0]["reason"], "native_terminal")
                seal = json.loads((attempt / "seal.json").read_text())
                self.assertIn("oeh_runtime_seal", seal["attachments"])
                self.assertIn("native_submissions", seal["attachments"])
                direct = kinds(self.attempt(output, "openwam_direct"), "runtime_config")[0]["effective"]
                oeh = kinds(attempt, "runtime_config")[0]["effective"]
                self.assertEqual(direct["openwam"], oeh["openwam"])
                self.assertEqual(direct["single_eval"], oeh["single_eval"])

    def test_oeh_runtime_is_named_after_each_execution(self):
        world = self.world("libero")
        fast = world.freeze_oeh("fast", Path(KERNEL) if KERNEL else world.root / "OpenWAM/configs/deploy.yaml")
        path = world.campaign({"openwam_oeh_fast": world.condition("openwam_oeh_fast", fast)})
        config = LiberoConfig.load(path)
        scenario = config.make_scenario()
        plan = AttemptPlan("oeheval-task-42-openwam_oeh_fast", config.split, config.scenario(42, "openwam_oeh_fast"),
                           config.conditions["openwam_oeh_fast"], world.root / "attempts/one")
        first, second = scenario.runtime_key(plan, "a.r00000001"), scenario.runtime_key(plan, "a.r00000002")
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("a.r00000001-"))
        self.assertEqual(scenario.run_leftovers(plan, "a.r00000001"), [])
        output = Path(json.loads(fast.read_text())["output"])
        (output / first).mkdir(parents=True)
        self.assertEqual(scenario.run_leftovers(plan, "a.r00000001"), [output / first])
        self.assertEqual(scenario.run_leftovers(plan, "a.r00000002"), [])
        scenario.launch(plan, "a.r00000002", world.root / "attempts/one/policy-events.jsonl")
        self.assertEqual(scenario.runtime_key(plan), second)  # evidence lookup follows the launched execution

    def test_campaign_identity_hashes_only_the_modules_an_attempt_executes(self):
        from oeh_eval.libero import EXECUTION_MODULES
        world = self.world("libero_plus")
        path = world.campaign({"openwam_direct": world.condition("openwam_direct")})
        package = Path(sys.modules[LiberoConfig.__module__].__file__).parent  # oeh_eval; bench_common/ is under it
        frozen = LiberoConfig.load(path).freeze_shared()["files_sha256"]
        hashed = {str(Path(item).relative_to(package)) for item in frozen if Path(item).is_relative_to(package)}
        self.assertEqual(hashed, {f"{name}.py" for name in EXECUTION_MODULES})

    @pytest.mark.slow  # three-condition real-kernel campaigns for both benchmarks, 20 policy steps each
    def test_hybrid_escalates_and_returns_to_fast_through_the_official_loop(self):
        """Condition 3: the same launch as condition 2 with the frozen hybrid config.

        20 policy steps (native done after the 20th); the frozen 20 Hz clock with a 0.5 s review
        period escalates once, at native step 10; the scripted Codex answers a 4-row
        move_relative, after which the fast VLA path drives again.
        """
        if not KERNEL:
            self.skipTest("set OEH_TEST_KERNEL to a kernel built from this tree (single-arm isolation lane)")
        for benchmark in BENCHMARKS:
            with self.subTest(benchmark=benchmark):
                world = self.world(benchmark)
                providers, home = scripted_codex(world.root, [
                    {"mode": "move_relative", "phase": "grasp", "target": "black bowl", "execute_steps": 4,
                     "delta_xyz": [0, 0, 0.01]}])
                fast = world.freeze_oeh("fast", Path(KERNEL))
                hybrid = world.freeze_oeh("hybrid", Path(KERNEL), mode="hybrid", providers=providers,
                                          escalation={"review_period_s": 0.5, "cooldown_s": 0.25})
                output = world.root / "out"
                # The campaign's quota gate probes the login the hybrid runtime uses (OEH_CODEX_HOME).
                with patch.dict(os.environ, {"FAKE_LIBERO_SUCCESS_AFTER": "20", "OEH_CODEX_HOME": str(home)}):
                    report = run_campaign(LiberoConfig.load(self.three_conditions(world, fast, hybrid, home)),
                                          output)
                self.assert_completed(report, output)
                pairs = report["matched_comparisons"][str(world.settings()["protocol"]["seed"])]
                self.assertEqual(pairs["direct_vs_oeh_fast"]["status"], "matched", pairs)
                self.assertTrue(pairs["direct_vs_oeh_fast"]["action_parity_exact"])
                self.assertEqual(pairs["oeh_fast_vs_oeh_hybrid"]["status"], "matched", pairs)
                self.assertEqual(pairs["oeh_fast_vs_oeh_hybrid"]["action_counts"], [20, 20])
                self.assertFalse(pairs["oeh_fast_vs_oeh_hybrid"]["action_parity_exact"])  # the slow rows differ
                attempt = self.attempt(output, "openwam_oeh_hybrid")
                rows = events(attempt)
                order = [event["kind"] for event in rows]
                escalations = kinds(attempt, "escalation")
                self.assertEqual([(e["reason"], e["native_step"]) for e in escalations], [("periodic_review", 10)])
                gpt = [e for e in kinds(attempt, "model_call") if e.get("model_id") == "gpt-6-sol"]
                usage = kinds(attempt, "usage")
                self.assertEqual(len(gpt), 1)
                self.assertEqual([u["request_id"] for u in usage], [gpt[0]["request_id"]])
                self.assertEqual(usage[0]["total_tokens"], 940)
                vla = [index for index, event in enumerate(rows) if event["kind"] == "model_call"
                       and event["payload"].get("method") == "vla_inference"]
                # 16 fast VLA steps (0-9, 14-19) around the 4 primitive rows; fast resumes after the escalation.
                self.assertEqual(len(vla), 16)
                self.assertGreater(vla[-1], order.index("escalation"))
                summary = kinds(attempt, "evidence_summary")[0]
                self.assertEqual((summary["oeh_admissions"], summary["oeh_receipts"], summary["executed_actions"]),
                                 (20, 20, 20))
                row = next(r for r in report["attempts"] if r["condition"] == "openwam_oeh_hybrid")
                self.assertEqual((row["gpt_calls"], row["gpt_tokens"]), (1, 940))
                self.assertTrue(row["native"]["success"])
                # The slow brain saw policy data only: wire views, EEF10, command, phase, escalation note.
                calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
                self.assertEqual(len(calls), 1)
                prompt = calls[0]["prompt"]
                for field in ('"achieved_eef10"', '"gripper_command"', '"escalation"', "agentview", "eye_in_hand"):
                    self.assertIn(field, prompt)
                for secret in ("EVALUATOR_ONLY", "oracle", "native-results", "reward"):
                    self.assertNotIn(secret, prompt)
                sidecar = (attempt / "evidence/policy_events").read_text()
                self.assertNotIn("EVALUATOR_ONLY", sidecar)
                self.assertEqual(kinds(attempt, "attempt_closed")[0]["reason"], "native_terminal")

    def test_protocol_that_differs_from_the_pinned_client_config_fails_preflight(self):
        world = self.world("libero")
        settings = world.settings()
        settings["protocol"]["settle_steps"] = 31
        config = LiberoConfig.load(world.campaign({"openwam_direct": world.condition("openwam_direct")},
                                                  settings=settings))
        report = run_campaign(config, world.root / "out")
        [row] = report["attempts"]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("differs from the pinned policy_config.yml: ['settle_steps']", row["status_reason"])

    def test_effective_client_config_mismatch_refuses_to_start(self):
        world = self.world("libero")
        config = LiberoConfig.load(world.campaign({"openwam_direct": world.condition("openwam_direct")}))
        original = LiberoScenario.expected_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "settle_steps": 29}

        with patch.object(LiberoScenario, "expected_runtime", drifted):
            report = run_campaign(config, world.root / "out")
        [row] = report["attempts"]
        attempt = self.attempt(world.root / "out", "openwam_direct")
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("settle_steps: ran 30, frozen 29", row["status_reason"])
        reported = json.loads((attempt / "runtime-config-env.json").read_text())
        self.assertEqual(reported["differences"], ["settle_steps: ran 30, frozen 29"])
        self.assertFalse((attempt / "native-results/results.json").exists())

    def test_server_config_mismatch_refuses_before_loading_weights(self):
        world = self.world("libero")
        config = LiberoConfig.load(world.campaign({"openwam_direct": world.condition("openwam_direct")}))
        original = LiberoScenario.expected_policy_runtime

        def drifted(scenario, plan):
            expected = original(scenario, plan)
            return {**expected, "server_args": {**expected["server_args"], "inference_horizon": 5}}

        with patch.object(LiberoScenario, "expected_policy_runtime", drifted):
            report = run_campaign(config, world.root / "out")
        [row] = report["attempts"]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("server_args.inference_horizon: ran 10, frozen 5", row["status_reason"])

    def test_oeh_policy_config_must_describe_the_campaign(self):
        world = self.world("libero")
        kernel = world.root / "kernel-fixture"
        kernel.write_bytes(b"not run: the attempt stops at preflight")
        other = world.freeze_oeh("other-task", kernel)
        frozen = json.loads(other.read_text())
        config = LiberoConfig.load(world.campaign({"openwam_oeh_fast": world.condition("openwam_oeh_fast", other)}))
        scenario = config.make_scenario()
        plan = AttemptPlan("a", "development", config.scenario(42, "openwam_oeh_fast"),
                           config.conditions["openwam_oeh_fast"], world.root / "a")
        self.assertEqual(scenario.preflight(plan), [])
        frozen["native"]["task_id"] = 1
        frozen["embodiment"] = "dual_arm_ee16"
        other.write_text(json.dumps(frozen))
        issues = scenario.preflight(plan)
        self.assertTrue(any("native.task_id is 1" in issue for issue in issues), issues)
        self.assertTrue(any("dual_arm_ee16" in issue for issue in issues), issues)

    def test_hybrid_preflight_needs_its_codex_home_simulator_interpreter_and_gpt_identity(self):
        world = self.world("libero")
        kernel = world.root / "kernel-fixture"
        kernel.write_bytes(b"not run: the attempt stops at preflight")
        providers, home = scripted_codex(world.root, [{"mode": "wait", "phase": "grasp", "target": "bowl",
                                                       "execute_steps": 1}])
        hybrid = world.freeze_oeh("hybrid", kernel, mode="hybrid", providers=providers)

        def issues(condition):
            config = LiberoConfig.load(world.campaign({"openwam_oeh_hybrid": condition}))
            plan = AttemptPlan("a", "development", config.scenario(42, "openwam_oeh_hybrid"),
                               config.conditions["openwam_oeh_hybrid"], world.root / "a")
            return config.make_scenario().preflight(plan)

        with patch.dict(os.environ, {"OEH_CODEX_HOME": ""}):
            self.assertEqual(issues(world.condition("openwam_oeh_hybrid", hybrid, home, **GPT)), [])
            missing = issues(world.condition("openwam_oeh_hybrid", hybrid, None, **GPT))
            self.assertTrue(any("needs its Codex home" in issue for issue in missing), missing)
            unnamed = issues(world.condition("openwam_oeh_hybrid", hybrid, home))
            self.assertTrue(any("gpt_model_id None must name" in issue for issue in unnamed), unnamed)
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(home)}):  # the campaign's own environment
            self.assertEqual(issues(world.condition("openwam_oeh_hybrid", hybrid, None, **GPT)), [])
            self.assertEqual(issues(world.condition("openwam_oeh_hybrid", hybrid, home, **GPT)), [])
            # The quota gate keys on a codex gpt_provider; without one it would never probe this login.
            ungated = issues(world.condition("openwam_oeh_hybrid", hybrid, home,
                                             **{**GPT, "gpt_provider": "scripted exec stand-in"}))
            self.assertTrue(any("gpt_provider naming codex" in issue for issue in ungated), ungated)
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(world.root)}):  # the gate would probe another login
            elsewhere = issues(world.condition("openwam_oeh_hybrid", hybrid, home, **GPT))
            self.assertTrue(any("is not the OEH_CODEX_HOME the campaign's quota gate probes" in issue
                                for issue in elsewhere), elsewhere)
        other = world.condition("openwam_oeh_hybrid", hybrid, home, **GPT)
        other["policy"]["eval_env"] = str(Path(sys.executable).parent.parent)
        wrong = issues(other)
        self.assertTrue(any("osc_controller.python" in issue for issue in wrong), wrong)

    def test_panel_binding_rejects_a_campaign_that_is_not_the_case(self):
        for benchmark, key, value in (("libero", "task_id", 1), ("libero", "init_state_index", 4),
                                      ("libero_plus", "category", "Light Conditions")):
            with self.subTest(benchmark=benchmark, key=key):
                root = self.root / f"{benchmark}-{key}"
                root.mkdir()
                world = LiberoWorld(root, benchmark)
                settings = world.settings()
                settings[key] = value
                path = world.campaign({"openwam_direct": world.condition("openwam_direct")}, settings=settings)
                with self.assertRaisesRegex(ValueError, "differs from the frozen panel case|init_state_index"):
                    LiberoConfig.load(path)

    def test_judge_accepts_only_the_frozen_trial(self):
        world = self.world("libero")
        config = LiberoConfig.load(world.campaign({"openwam_direct": world.condition("openwam_direct")}))
        judge = LiberoJudge(config)
        plan = AttemptPlan("a", "development", config.scenario(42, "openwam_direct"),
                           config.conditions["openwam_direct"], world.root / "a")
        start = world.case["init_state_index"]
        good = {"action_mode": "eef", "suite": "libero_spatial", "task_id": 0, "task": world.case["task_name"],
                "instruction": "x", "trial_start": start, "trial_stop": start + 1, "successes": 0,
                "success_rate": 0.0, "max_steps": 600, "settle_steps": 30, "seed": 42,
                "trials": [{"trial": start, "success": False, "policy_steps": 600, "last_reward": 0.0}]}
        path = world.root / "results.json"
        path.write_text(json.dumps(good))
        outcome = judge.read_native(plan, path)
        self.assertEqual((outcome.valid, outcome.success, outcome.evidence_path), (True, False, path))
        for key, value in (("trial_start", 0), ("seed", 7), ("task", "other"), ("successes", 1),
                           ("trials", []), ("settle_steps", 5)):
            path.write_text(json.dumps({**good, key: value}))
            self.assertFalse(judge.read_native(plan, path).valid, key)
        self.assertFalse(judge.read_native(plan, None).valid)

    def test_pair_reports_client_config_differences_between_conditions(self):
        base = {"attempt_id": "l", "status": "completed", "status_reason": None, "condition_spec": {},
                "runtime_config": {"openwam": {"a": 1}, "single_eval": {"settle_steps": 30}}}
        other = {**base, "attempt_id": "r",
                 "runtime_config": {"openwam": {"a": 1}, "single_eval": {"settle_steps": 31}}}
        pair = _pair(base, other, {"left": "l", "right": "r", "require_equal": [], "match_on": ["seed"]})
        self.assertEqual(pair["status"], "runtime_config_mismatch")
        self.assertEqual(pair["mismatches"][0]["field"], "single_eval.settle_steps")


class LiberoExamplesTest(unittest.TestCase):
    """The shipped examples must load once their FILL_ identities are filled from pod state."""

    def test_examples_are_three_condition_campaigns_on_the_pinned_protocol(self):
        import yaml
        panel = json.loads((EXAMPLES / "task-panel.json").read_text())
        for name, benchmark, folder in (("libero-campaign.json", "libero", "libero"),
                                        ("libero-plus-campaign.json", "libero_plus", "libero-plus")):
            with self.subTest(example=name):
                data = json.loads((EXAMPLES / name).read_text())
                settings = data["benchmark_settings"]
                _check_settings(benchmark, settings)
                conditions = parse_conditions(data["conditions"])
                check_comparisons(conditions, parse_comparisons(data["comparisons"], conditions))
                self.assertEqual([c.policy.kind for c in conditions.values()], ["openwam_direct", "oeh", "oeh"])
                self.assertEqual([c["id"] for c in data["comparisons"]], ["direct_vs_oeh_fast", "oeh_fast_vs_oeh_hybrid"])
                fast, hybrid = (data["conditions"][k]["configuration"]["policy_config"]
                                for k in ("openwam_oeh_fast", "openwam_oeh_hybrid"))
                self.assertNotEqual(fast, hybrid)
                self.assertEqual(data["conditions"]["openwam_oeh_hybrid"]["model"]["gpt_model_id"], "gpt-6-sol")
                pinned = yaml.safe_load((PINNED_LOOP / folder / "policy_config.yml").read_text())
                for key in PROTOCOL_KEYS:
                    expected = {"num_trials": 1, "max_steps": pinned["max_steps_by_suite"][settings["suite"]]}
                    self.assertEqual(settings["protocol"][key], expected.get(key, pinned.get(key)), key)
                [case] = [c for c in panel["benchmarks"][benchmark]["cases"]
                          if c["case_id"] == data["task_panel"]["case_id"]]
                if benchmark == "libero" or "category" in case:  # the v1 LIBERO-Plus cases carry no category
                    _check_panel(benchmark, settings, case)
                for mode, condition in (("fast", "openwam_oeh_fast"), ("hybrid", "openwam_oeh_hybrid")):
                    template = json.loads((POLICY_EXAMPLES / f"{folder}-{mode}.template.json").read_text())
                    spec = data["conditions"][condition]
                    self.assertEqual((template["benchmark"], template["mode"], template["embodiment"]),
                                     (benchmark, mode, "single_arm_eef"))
                    self.assertEqual(template["official_server"], settings["openwam_server"]["flags"])
                    self.assertEqual({k: template["native"][k] for k in PROTOCOL_KEYS}, settings["protocol"])
                    self.assertEqual((template["native"]["suite"], template["native"]["task_id"]),
                                     (settings["suite"], settings["task_id"]))
                    self.assertEqual(template["source_root"], data["openwam_root"])
                    self.assertEqual(template["benchmark_root"], data["benchmark_root"])
                    self.assertEqual(template["compute"]["device"], settings["openwam_server"]["device"])
                    self.assertEqual((template["checkpoint_dir"], template["checkpoint_name"]),
                                     (spec["policy"]["checkpoint_dir"], spec["policy"]["checkpoint_name"]))
                    self.assertEqual(template["native_step_limit"], spec["budgets"]["native_step_limit"])
                    self.assertLessEqual(template["wall_seconds"], spec["budgets"]["wall_seconds"])
                    if mode == "hybrid":
                        self.assertEqual(template["brain"]["model"], spec["model"]["gpt_model_id"])
                        self.assertEqual(template["osc_controller"]["python"], spec["policy"]["eval_env"] + "/bin/python")
                        self.assertEqual(template["escalation"]["control_hz"], 20)
                        self.assertTrue(spec["configuration"]["codex_home"].startswith("/workspace/oeh-campaign/"))


class LiberoLaunchTest(unittest.TestCase):
    def test_server_that_exits_before_ready_stops_the_attempt(self):
        plan = {"schema": SCHEMA, "host": "127.0.0.1", "ready_seconds": 5,
                "server": {"argv": [sys.executable, "-c", "raise SystemExit(3)"], "env": {}},
                "client": {"argv": [sys.executable, "-c", "raise SystemExit('client must not start')"], "env": {}}}
        self.assertEqual(launch([json.dumps(plan)]), SERVER_EXITED)

    def test_client_status_is_the_attempt_status_and_server_is_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "server-stopped"
            server = ("import asyncio, json, signal, sys, websockets\n"
                      "async def handle(ws):\n"
                      "    async for m in ws: await ws.send(json.dumps({'type': 'pong'}))\n"
                      "async def main():\n"
                      "    stop = asyncio.Event()\n"
                      "    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)\n"
                      "    async with websockets.serve(handle, '127.0.0.1', int(sys.argv[1])): await stop.wait()\n"
                      f"    open({str(marker)!r}, 'w').write('stopped')\n"
                      "asyncio.run(main())\n")
            plan = {"schema": SCHEMA, "host": "127.0.0.1", "ready_seconds": 20,
                    "server": {"argv": [sys.executable, "-c", server, "{port}"], "env": {}},
                    "client": {"argv": [sys.executable, "-c", "raise SystemExit(7)"], "env": {}}}
            self.assertEqual(launch([json.dumps(plan)]), 7)
            self.assertEqual(marker.read_text(), "stopped")


class LiberoPlusTaskFilesTest(unittest.TestCase):
    """A perturbed LIBERO-Plus name has no BDDL or init file of its own; the loader opens the base task's."""

    def test_panel_cases_resolve_to_the_files_the_pinned_loader_opens(self):
        cases = json.loads((EXAMPLES / "task-panel.json").read_text())["benchmarks"]["libero_plus"]["cases"]
        self.assertEqual({case["case_id"] for case in cases}, set(PLUS_PANEL_FILES))
        for case in cases:
            bddl, init = PLUS_PANEL_FILES[case["case_id"]]
            with self.subTest(case=case["case_id"]):
                self.assertEqual(f"{case['suite']}/{plus_bddl_name(case['task_name'])}", bddl)
                self.assertEqual(plus_init_states_file(case["suite"], case["task_name"]), init)

    def test_resolution_follows_the_loader_rule_for_rule(self):
        # env_wrapper splits only a name holding both markers, into exactly two parts.
        self.assertEqual(plus_bddl_name("task_view_0_0_100_0_0"), "task_view_0_0_100_0_0.bddl")
        self.assertEqual(plus_bddl_name("task_initstate_3"), "task_initstate_3.bddl")
        with self.assertRaisesRegex(ValueError, "cannot split"):
            plus_bddl_name("a_view_b_view_0_0_100_0_0_initstate_0")
        # get_task_init_states: _language_ before _view_; in the last group a later match overrides an earlier one.
        self.assertEqual(plus_init_states_file("s", "t_language_2_view_0_0_100_0_0_initstate_0"), "s/t.pruned_init")
        self.assertEqual(plus_init_states_file("s", "t_table_3_light_2"), "s/t_table_3.pruned_init")
        self.assertEqual(plus_init_states_file("s", "t_tb_4"), "s/t.pruned_init")
        self.assertEqual(plus_init_states_file("s", "t_level2"), "libero_newobj/s/t_level2.pruned_init")
        self.assertIsNone(plus_init_states_file("s", "t"))  # upstream resolves no file and fails

    def test_perturbed_task_freezes_on_the_base_task_files(self):
        with tempfile.TemporaryDirectory() as temp:
            world = LiberoWorld(Path(temp), "libero_plus")
            libero = world.bench / "libero/libero"
            base = world.case["base_task"]
            view = f"{base}_view_356_15_100_0_0_initstate_0"
            map_path = libero / "benchmark/libero_suite_task_map.py"
            names = task_map(map_path)
            names["libero_spatial"].append(view)
            map_path.write_text("libero_task_map = " + json.dumps(names, indent=4) + "\n")
            classification = libero / "benchmark/task_classification.json"
            rows = json.loads(classification.read_text())
            rows["libero_spatial"].append({"id": len(names["libero_spatial"]), "name": view,
                                           "category": "Camera Viewpoints", "difficulty_level": 1})
            classification.write_text(json.dumps(rows))
            (libero / f"bddl_files/libero_spatial/{base}.bddl").write_text(f"(define (problem {base}))\n")
            world.source_commit = git_commit(world.bench)
            world.case.update(case_id="libero_plus__camera__fixture", domain="Camera Viewpoints",
                              category="Camera Viewpoints", difficulty_level=1,
                              task_id=len(names["libero_spatial"]) - 1, task_name=view)
            world.panel = world.write_panel()
            path = world.campaign({"openwam_direct": world.condition("openwam_direct")})
            task = LiberoConfig.load(path).freeze_shared()["task"]
            self.assertFalse((libero / f"bddl_files/libero_spatial/{view}.bddl").exists())
            self.assertTrue(task["bddl_file"].endswith(f"/bddl_files/libero_spatial/{base}.bddl"))
            self.assertTrue(task["init_states_file"].endswith(f"/init_files/libero_spatial/{base}.pruned_init"))
            self.assertEqual((task["task_name"], task["init_state_index"]), (view, 0))


if __name__ == "__main__":
    unittest.main()
