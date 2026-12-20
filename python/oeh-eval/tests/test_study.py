"""Study cards (oeh.eval.study.v1): validation, the sample-size plan, one-command runs on the panel60 fixture pod.

The pod is the default-spec fixture (test_default_spec.build_panel60_pod): RoboDojo's official loop is faked, every
other piece (compile, lock, claims, campaign, seals, tables) is eval/stable's own code.
"""

import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from oeh_eval import study, study_stats
from oeh_eval.console import AttemptWatcher, Console

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import build_pod, write

DIRECT, FAST = "openwam_direct", "openwam_oeh_fast"
PILOT = {"classify_objects__standard__g0__l0", "build_tower__standard__g0__l3", "fold_clothes__random__g0__l1"}


def card_data(spec: Path, output: Path, roots: dict, **overrides) -> dict:
    """A study card for the fixture pilot (3 cases, 3 tasks, direct + OEH fast); overrides use dotted keys."""
    data = {"schema": "oeh.eval.study.v1",
            "study": {"id": "fixture-study", "question": "Q2",
                      "title": "OpenWAM direct vs OEH fast on the fixture pilot",
                      "factor": "the runtime (official loop direct, or through OEH fast)", "split": "development"},
            "matrix": {"spec": str(spec), "roles": ["pilot"], "roots": dict(roots)},
            "design": {"benchmark": "robodojo", "tasks": 3, "cases": 3, "reference": DIRECT,
                       "comparisons": [{"treatment": FAST, "goal": "equivalence", "effect_pp": 10}]},
            "budget": {"usd_per_gpu_hour": 1.1, "minutes_per_attempt": 12, "max_usd": 100, "max_runner_hours": 24},
            "run": {"output": str(output)}}
    for dotted, value in overrides.items():
        target = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            target = target.setdefault(key, {})
        if value is None:
            target.pop(leaf, None)
        else:
            target[leaf] = value
    return data


def card_text(spec: Path, output: Path, roots: dict, **overrides) -> str:
    import yaml
    return yaml.safe_dump(card_data(spec, output, roots, **overrides), sort_keys=False)


class StatsTest(unittest.TestCase):
    def test_exact_power_and_pairs_needed_match_the_planning_table(self):
        # The numbers the eval-config page quotes (alpha 0.05 two-sided, power 0.80).
        self.assertAlmostEqual(study_stats.mcnemar_power(60, 0.25, 0.05), 0.797, places=3)
        self.assertEqual(study_stats.pairs_needed(0.20, 0.05), 61)
        self.assertEqual(study_stats.pairs_needed(0.25, 0.10), 60)
        self.assertEqual(study_stats.pairs_needed(0.15, 0.05), 92)
        self.assertEqual(study_stats.detectable_effect(60, 0.05), 0.205)
        self.assertAlmostEqual(study_stats.equivalence_power(60, 0.06, 0.10), 0.87, places=2)

    def test_score_planning_numbers_the_config_page_quotes(self):
        # Study B: 50 pairs, +20 score points, SD of the per-case difference 0.50.
        self.assertAlmostEqual(study_stats.mean_power(50, 0.20, 0.50), 0.807, places=3)
        self.assertEqual(study_stats.pairs_needed_mean(0.20, 0.50), 50)
        self.assertEqual(study_stats.pairs_needed_mean(0.20, 0.55), 60)
        self.assertAlmostEqual(study_stats.detectable_mean(50, 0.50), 0.198, places=3)

    def test_power_is_symmetric_and_zero_effect_rejects_about_alpha(self):
        self.assertAlmostEqual(study_stats.mcnemar_power(40, 0.2, 0.05), study_stats.mcnemar_power(40, 0.05, 0.2))
        self.assertLessEqual(study_stats.mcnemar_power(60, 0.1, 0.1), 0.05)

    def test_newcombe_interval_is_symmetric_and_informative_without_discordant_pairs(self):
        low, high = study_stats.newcombe_paired(10, 0, 0, 50)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertAlmostEqual(low, -high)
        a = study_stats.newcombe_paired(12, 9, 3, 36)
        b = study_stats.newcombe_paired(12, 3, 9, 36)
        self.assertAlmostEqual(a[0], -b[1])
        self.assertAlmostEqual(a[1], -b[0])
        self.assertTrue(a[0] < 6 / 60 < a[1])

    def test_the_report_uses_eval_stables_task_bootstrap(self):
        from oeh_eval.paired import task_bootstrap_mean_ci
        from oeh_eval.study_report import comparison_summary
        design = {"basis": "planned", "alpha": 0.05, "reference": DIRECT,
                  "comparisons": [{"treatment": FAST, "goal": "superiority", "effect_pp": 20}]}
        rows = [_row(f"c{i}", f"t{i % 3}", _cell("completed", i % 2 == 0), _cell("completed", i % 3 != 1))
                for i in range(9)]
        result = comparison_summary(rows, "direct", "oeh_fast", design["comparisons"][0], design, labels=(DIRECT, FAST))
        groups: dict = {}
        for i in range(9):
            groups.setdefault(f"t{i % 3}", []).append(int(i % 3 != 1) - int(i % 2 == 0))
        self.assertEqual(result["ci95_task_bootstrap"], task_bootstrap_mean_ci(list(groups.values())))


class CardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def write_card(self, text: str) -> Path:
        return write(self.tmp / "card.yaml", text)

    def test_unknown_keys_bad_question_and_goal_assumptions_are_refused(self):
        spec = write(self.tmp / "spec.yaml", "schema: x\n")
        cases = {
            "unknown": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)}, **{"study.colour": "blue"}),
            "question": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)}, **{"study.question": "Q9"}),
            "split": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)}, **{"study.split": "final"}),
            "assumption": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)}, **{"design.comparisons": [
                {"treatment": FAST, "goal": "equivalence", "effect_pp": 10, "assumed_loss_pp": 5}]}),
            "tasks": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)}, **{"design.tasks": "three"}),
            "reruns": card_text(spec, self.tmp / "out", {"oeh": str(self.tmp)},
                                **{"design.max_infrastructure_reruns": -1}),
        }
        messages = {"unknown": "unknown", "question": "question", "split": "split", "assumption": "does not apply",
                    "tasks": "design.tasks", "reruns": "design.max_infrastructure_reruns"}
        for name, text in cases.items():
            with self.subTest(name), self.assertRaisesRegex(study.StudyError, messages[name]):
                study.load_card(self.write_card(text))

    def test_a_score_card_takes_the_difference_sd_not_a_loss_rate(self):
        spec = write(self.tmp / "spec.yaml", "schema: x\n")
        roots = {"oeh": str(self.tmp)}
        with self.assertRaisesRegex(study.StudyError, "does not apply to metric score"):
            study.load_card(self.write_card(card_text(spec, self.tmp / "out", roots, **{
                "design.metric": "score", "design.comparisons": [
                    {"treatment": FAST, "goal": "superiority", "effect_pp": 20, "assumed_loss_pp": 5}]})))
        loaded = study.load_card(self.write_card(card_text(spec, self.tmp / "out", roots, **{
            "design.metric": "score", "design.comparisons": [
                {"treatment": FAST, "goal": "superiority", "effect_pp": 20, "assumed_sd_pp": 50}]})))
        line = study.power_line(loaded["card"]["design"]["comparisons"][0], 50, loaded["card"]["design"])
        self.assertEqual((line["metric"], line["pairs_needed"], line["detectable_pp"]), ("score", 50, 19.8))

    def test_a_missing_panel_says_to_freeze_it_on_a_pod(self):
        pod = build_pod(self.tmp / "pod")
        spec = (Path(__file__).resolve().parents[1] / "examples/matrix/eval-stable-robodojo-panel60.yaml")
        loaded = study.load_card(self.write_card(card_text(spec, self.tmp / "out", pod["roots"])))
        planned = study.plan(loaded)
        self.assertTrue(any("freeze it on a pod first" in error for error in planned["errors"]), planned["errors"])


class CardStateTest(unittest.TestCase):
    def test_matrix_state_resolves_against_the_card(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            data = card_data(root / "spec.yaml", root / "out", {}, **{"matrix.state": "state-overlay"})
            import yaml
            path = write(root / "cards/card.yaml", yaml.safe_dump(data, sort_keys=False))
            self.assertEqual(study.load_card(path)["card"]["matrix"]["state"], str(root / "cards/state-overlay"))


class StudyRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        self.out = self.tmp / "study-out"
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM), "FAKE_SUCCESS_LAYOUTS": "0,3"})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def card(self, **overrides) -> dict:
        path = write(self.tmp / "study.yaml", card_text(self.pod["spec"], self.out, self.pod["roots"], **overrides))
        return study.load_card(path)

    def run_study(self, loaded, **kwargs) -> int:
        return study.run(loaded, runner_id="fixture-runner", heartbeat_seconds=0.5, poll_seconds=0.2,
                         code_root=None, **kwargs)

    def test_check_prints_the_plan_power_and_budget(self):
        stream = io.StringIO()
        code = study.check(self.card(), console=Console(stream=stream, color=False))
        text = stream.getvalue()
        self.assertEqual(code, 0, text)
        self.assertIn("tasks 3 × cases 3", text)
        self.assertIn("6 attempts", text)
        self.assertIn("within ±10 pp", text)
        self.assertIn("GPU-hours", text)

    def test_design_counts_must_match_the_selection(self):
        planned = study.plan(self.card(**{"design.cases": 4}))
        self.assertTrue(any("design.cases is 4" in error for error in planned["errors"]), planned["errors"])
        planned = study.plan(self.card(**{"design.tasks": 2}))
        self.assertTrue(any("design.tasks is 2" in error for error in planned["errors"]), planned["errors"])
        planned = study.plan(self.card(**{"budget.max_usd": 0.5}))
        self.assertTrue(any("budget.max_usd" in error for error in planned["errors"]), planned["errors"])

    def test_the_plan_refuses_a_hosted_model_spend_above_its_cap(self):
        planned = study.plan(self.card(**{"budget.api_usd_per_attempt": {FAST: 7}, "budget.max_api_usd": 10}))
        self.assertEqual(planned["estimate"]["api_usd"], 21)  # 3 pairs x $7 on the treatment arm
        self.assertTrue(any("budget.max_api_usd" in error for error in planned["errors"]), planned["errors"])

    def test_one_command_runs_every_attempt_logs_it_and_reports(self):
        from oeh_eval import campaign
        real = campaign._run_command

        def observable(command, *, cwd, env, timeout, log_path):
            # The fixture benchmark finishes in milliseconds; hold each attempt open for a few watcher polls (0.2 s)
            # so the "started" line this test reads does not depend on a scan landing inside the attempt.
            time.sleep(0.6)
            return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

        loaded = self.card()
        with patch("oeh_eval.campaign._run_command", side_effect=observable):
            self.assertEqual(self.run_study(loaded), 0)
        lock = json.loads((self.out / "lock/matrix.lock.json").read_text())
        self.assertEqual({case["case_id"] for case in lock["cases"]}, PILOT)
        seals = sorted((self.out / "lock/robodojo").glob("*/attempts/*/seal.json"))
        self.assertEqual(len(seals), 6)
        self.assertEqual({json.loads(path.read_text())["status"] for path in seals}, {"completed"})
        logs = sorted((self.out / "logs").glob("fixture-runner-*.log"))
        self.assertEqual(len(logs), 1)
        text = logs[0].read_text()
        for needle in ("| INFO     | study fixture-study", "· started", "| SUCCESS  | [", "failure",
                       "compiled 3 cases", "every planned attempt is sealed"):
            self.assertIn(needle, text)
        events = [json.loads(line) for line in next((self.out / "logs").glob("*.events.jsonl")).read_text().splitlines()]
        sealed = [event for event in events if event["event"] == "attempt_sealed"]
        self.assertEqual(len(sealed), 6)
        self.assertEqual({event["condition"] for event in sealed}, {DIRECT, FAST})
        summary = json.loads((self.out / "results/summary.json").read_text())
        self.assertTrue(summary["final"])
        # Layouts 0 and 3 succeed: classify l0 and build_tower l3 succeed, fold_clothes_random l1 fails, both arms.
        self.assertEqual(summary["arms"][DIRECT]["successes"], 2)
        self.assertEqual(summary["arms"][FAST]["successes"], 2)
        comparison = summary["comparisons"][0]
        self.assertEqual((comparison["both"], comparison["treatment_only"], comparison["reference_only"],
                          comparison["neither"]), (2, 0, 0, 1))
        self.assertEqual(comparison["tasks_equal"], 3)
        self.assertTrue((self.out / "results/summary.md").read_text().startswith("# OpenWAM direct vs OEH fast"))
        self.assertTrue((self.out / "results/tables/tables.md").is_file())
        index = [json.loads(line) for line in (self.out / "trajectories/index.jsonl").read_text().splitlines()]
        self.assertEqual(len(index), 6)
        row = next(item for item in index if item["case_id"] == "build_tower__standard__g0__l3" and
                   item["arm"] == FAST)
        self.assertEqual((row["task"], row["layout_id"], row["eval_seed"], row["status"]),
                         ("build_tower", 3, 0, "completed"))
        self.assertEqual(row["native"]["success"], True)
        self.assertEqual(row["model"]["model_id"], "OpenWAM-Alpha-Sim-RoboDojo")
        self.assertEqual(row["lock_sha256"], summary["lock"]["sha256"])
        # Resume: nothing left to run, same seals.
        before = {str(path): path.read_bytes() for path in seals}
        self.assertEqual(self.run_study(loaded), 0)
        self.assertEqual({str(path): path.read_bytes() for path in seals}, before)
        # A changed card is refused before anything runs.
        changed = self.card(**{"design.alpha": 0.01})
        self.assertEqual(self.run_study(changed), 1)
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("the study changed after its first run", latest)

    def test_a_score_study_reports_the_mean_score_difference(self):
        loaded = self.card(**{"design.metric": "score", "design.comparisons": [
            {"treatment": FAST, "goal": "equivalence", "effect_pp": 10, "assumed_sd_pp": 20}]})
        self.assertEqual(self.run_study(loaded), 0)
        summary = json.loads((self.out / "results/summary.json").read_text())
        comparison = summary["comparisons"][0]
        self.assertEqual(comparison["metric"], "score")
        self.assertEqual(comparison["score_primary"]["mean_difference"], 0.0)  # identical fixture outcomes
        self.assertEqual(comparison["score_primary"]["source"], "eval/stable tables score_deltas")
        self.assertTrue(comparison["score_primary"]["tables_agree"])
        self.assertIn("points", comparison["verdict"])
        self.assertIn("mean native score", (self.out / "results/summary.md").read_text())

    def test_a_stop_file_stops_before_the_next_attempt_and_the_run_resumes(self):
        loaded = self.card()
        self.out.mkdir(parents=True)
        (self.out / study.STOP_FILE).touch()
        self.assertEqual(self.run_study(loaded), 3)
        self.assertEqual(list((self.out / "lock/robodojo").glob("*/attempts/*/seal.json")), [])
        (self.out / study.STOP_FILE).unlink()
        self.assertEqual(self.run_study(loaded), 0)
        self.assertEqual(len(list((self.out / "lock/robodojo").glob("*/attempts/*/seal.json"))), 6)

    def test_a_spent_provider_budget_stops_the_study_and_the_rerun_completes_it(self):
        # eval/stable f5dec26: the matrix itself stops (return 3) once an attempt seals with a provider refusal.
        from oeh_eval import campaign, runtime_config
        real = campaign._run_command

        def spent_budget(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] != FAST:
                return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            log_path.write_text("teacher refused\n")
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": env["OEH_EVAL_EVENTS"]}):
                runtime_config.report_policy_fatal("teacher refused", provider_error={
                    "status": 429, "type": "insufficient_quota", "code": "project_spend_limit_exceeded"})
            return 1, None, 1.0

        # Listed order (direct first): the refused arm then seals second, after its pair. The seeded order (eval/stable
        # 4ed57c1) puts OEH fast first in this fixture's first case, and the refusal stops before direct runs.
        self.pod["spec"].write_text(self.pod["spec"].read_text() + "condition_order: listed\n")
        loaded = self.card()
        with patch("oeh_eval.campaign._run_command", side_effect=spent_budget):
            self.assertEqual(self.run_study(loaded), 3)
        seals = list((self.out / "lock/robodojo").glob("*/attempts/*/seal.json"))
        self.assertEqual(len(seals), 2)  # the first case's two arms; no other case was claimed
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("(HTTP 429, type insufficient_quota, code project_spend_limit_exceeded): raise the provider "
                      "budget or fix the key", latest)
        self.assertIn("after that: oeh-eval study run", latest)
        self.assertIn("--rerun-infrastructure", latest)
        # The budget raised: the rerun reruns the refused attempt and finishes the study.
        self.assertEqual(self.run_study(loaded, rerun_infrastructure=True), 0)
        summary = json.loads((self.out / "results/summary.json").read_text())
        self.assertTrue(summary["final"])
        self.assertEqual(len(list((self.out / "lock/robodojo").glob("*/superseded-infra/*"))), 1)

    def test_a_provider_refusal_stops_the_runner_after_that_attempt(self):
        loaded = self.card()
        with patch("oeh_eval.console.infrastructure", return_value=True), \
                patch("oeh_eval.console.provider_refusal", return_value="HTTP 429, type insufficient_quota, code x"):
            self.assertEqual(self.run_study(loaded), 3)
        self.assertEqual(len(list((self.out / "lock/robodojo").glob("*/attempts/*/seal.json"))), 1)
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("the model provider refused the operator's key, model or budget (HTTP 429", latest)
        self.assertIn("--rerun-infrastructure", latest)

    def test_a_state_overlay_compiles_the_lock_and_a_resume_without_it_is_refused(self):
        # A line with its own checkout on a shared volume keeps its own oeh-identity.json (root, head, kernel).
        overlay = self.tmp / "state-evalcli"
        overlay.mkdir()
        for entry in self.pod["state"].iterdir():
            if entry.name != "oeh-identity.json":
                (overlay / entry.name).symlink_to(entry)
        (overlay / "oeh-identity.json").write_text((self.pod["state"] / "oeh-identity.json").read_text())
        loaded = self.card()
        self.out.mkdir(parents=True)
        (self.out / study.STOP_FILE).touch()
        self.assertEqual(self.run_study(loaded, state=str(overlay)), 3)  # compiled, nothing ran
        lock = json.loads((self.out / "lock/matrix.lock.json").read_text())
        self.assertEqual(lock["state"], str(overlay))
        self.assertEqual(json.loads((self.out / "study.json").read_text())["identity"]["state"], str(overlay))
        self.assertEqual(self.run_study(loaded), 1)  # the spec's shared state: another code identity
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("the study changed after its first run (state)", latest)

    def test_a_resume_on_another_commit_is_refused_and_a_changed_campaign_is_explained(self):
        loaded = self.card()
        self.out.mkdir(parents=True)
        (self.out / study.STOP_FILE).touch()
        self.assertEqual(self.run_study(loaded), 3)  # study.json frozen at this checkout's commit, nothing ran
        (self.out / study.STOP_FILE).unlink()
        moved = {"root": "/workspace/oeh", "head": "f" * 40, "branch": "eval/cli", "dirty": False}
        with patch.object(study, "checkout_identity", return_value=moved):
            self.assertEqual(self.run_study(loaded), 1)
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("One study runs one code version", latest)
        self.assertIn(f"checkout {json.loads((self.out / 'study.json').read_text())['checkout']['head']}", latest)
        with patch("oeh_eval.matrix.run_matrix",
                   side_effect=ValueError("campaign config changed; use a new output directory")):
            self.assertEqual(self.run_study(loaded), 1)
        latest = sorted((self.out / "logs").glob("fixture-runner-*.log"))[-1].read_text()
        self.assertIn("the matrix refused a case this study already started", latest)
        self.assertIn("--rerun-infrastructure cannot rerun into it either", latest)

    def test_a_test_split_runs_sealed_and_withholds_outcomes_until_all_attempts_are_in(self):
        loaded = self.card(**{"study.split": "test"})
        planned = study.plan(loaded)
        self.assertTrue(planned["split_override"])
        self.assertEqual(planned["matrix_split"], "sealed")
        stream = io.StringIO()
        with patch.object(study, "Console", lambda *a, **k: Console(*a, stream=stream, color=False, **k)):
            self.assertEqual(self.run_study(loaded), 0)
        frozen = json.loads((self.out / "study.json").read_text())
        self.assertEqual(frozen["derived_spec"]["changed"], {"defaults.split": "sealed"})
        lock = json.loads((self.out / "lock/matrix.lock.json").read_text())
        self.assertEqual(Path(lock["spec"]["path"]), self.out / "spec.derived.json")
        self.assertIn("outcome withheld: sealed split", stream.getvalue())
        self.assertTrue(json.loads((self.out / "results/summary.json").read_text())["final"])


class ApiSpendTest(unittest.TestCase):
    def test_sealed_attempts_usage_costs_are_summed_once(self):
        from oeh_eval.console import ApiSpend
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sealed, running = root / "a", root / "b"
            for path in (sealed, running):
                path.mkdir()
                rows = [{"kind": "usage", "payload": {"request_id": "r1", "total_tokens": 10, "cost_usd": 1.25}},
                        {"kind": "usage", "payload": {"request_id": "r2", "total_tokens": 10, "cost_usd": 0.5}},
                        {"kind": "model_call", "payload": {"cost_usd": 99}}]
                (path / "events.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n"
                                                          for row in rows))
            (sealed / "seal.json").write_text("{}")
            spend = ApiSpend()
            self.assertEqual(spend.total([{"path": str(sealed)}, {"path": str(running)}]), 1.75)


class WatcherTest(unittest.TestCase):
    def test_a_provider_refusal_is_recognised_by_the_evaluators_rule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            planned = [{"case_id": f"c{i}", "condition": FAST, "seed": 0, "path": str(root / f"c{i}/attempts/a"),
                        "step_limit": 10} for i in range(3)]
            watcher = AttemptWatcher(Console(stream=io.StringIO(), color=False), planned, sealed_split=False)
            errors = ({"status": 503, "type": "server_error", "code": None},  # transient: stays policy upstream
                      {"status": 429, "type": "insufficient_quota", "code": "project_spend_limit_exceeded"}, None)
            for index, error in enumerate(errors):
                path = Path(planned[index]["path"])
                (path / "evidence").mkdir(parents=True)
                watcher._scan()
                (path / "manifest.json").write_text(json.dumps({"started_wall_ns": 1}))
                seal = {"status": "aborted", "failure_class": "infrastructure", "sealed_wall_ns": 2 * 10 ** 9,
                        "native_outcome": {}, "status_reason": "fixture", "attachments": {}}
                if error is not None:
                    (path / "evidence/policy_fatal").write_text(json.dumps({"reason": "teacher",
                                                                            "provider_error": error}))
                    seal["attachments"]["policy_fatal"] = {"path": "evidence/policy_fatal"}
                (path / "seal.json").write_text(json.dumps(seal))
                watcher._scan()
                expected = None if index == 0 else "HTTP 429, type insufficient_quota, code project_spend_limit_exceeded"
                self.assertEqual(watcher.provider_refused, expected)  # the first refusal is kept

    def test_consecutive_infrastructure_failures_are_counted_and_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            planned = [{"case_id": f"c{i}", "condition": DIRECT, "seed": 0, "path": str(root / f"c{i}/attempts/a"),
                        "step_limit": 10} for i in range(4)]
            stream = io.StringIO()
            watcher = AttemptWatcher(Console(stream=stream, color=False), planned, sealed_split=False)
            for index, status in enumerate(("aborted", "preflight_failed", "completed", "aborted")):
                path = Path(planned[index]["path"])
                path.mkdir(parents=True)
                watcher._scan()
                (path / "manifest.json").write_text(json.dumps({"started_wall_ns": 1}))
                (path / "seal.json").write_text(json.dumps({"status": status, "sealed_wall_ns": 2 * 10 ** 9,
                                                            "native_outcome": {"success": False, "score": 0.0},
                                                            "status_reason": "fixture"}))
                watcher._scan()
                self.assertEqual(watcher.consecutive_infra, {0: 1, 1: 2, 2: 0, 3: 1}[index])
            self.assertEqual(watcher.sealed(), 4)
            text = stream.getvalue()
            self.assertEqual(text.count("started"), 4)
            self.assertIn("| ERROR    | [1/4] c0", text)
            self.assertIn("failure, score 0.00", text)



def _cell(status: str, success: bool | None, score: float | None = None) -> dict:
    judged = status == "completed"
    return {"status": status, "judged": judged, "native_success": success, "score": score,
            "counts_as_success": judged and success is True, "status_reason": None, "wall_seconds": 600.0,
            "codex_tokens": None, "codex_calls": None}


def _row(case: str, task: str, ref: dict, trt: dict, parity: str | None = "matched") -> dict:
    return {"case_id": case, "seed": 0, "domain": task,
            "cells": {"direct": ref, "oeh_fast": trt, "oeh_hybrid": _cell("not_planned", None)},
            "parity": {"status": parity} if parity else None}


class ComparisonTest(unittest.TestCase):
    DESIGN = {"basis": "planned", "alpha": 0.05, "power": 0.8, "reference": DIRECT,
              "comparisons": [{"treatment": FAST, "goal": "superiority", "effect_pp": 20, "assumed_loss_pp": 5}]}

    def summarize(self, rows, basis=None):
        from oeh_eval.study_report import comparison_summary
        return comparison_summary(rows, "direct", "oeh_fast", self.DESIGN["comparisons"][0], self.DESIGN,
                                  labels=(DIRECT, FAST), basis_override=basis)

    def test_pairs_that_did_not_start_from_the_same_case_are_left_out_and_listed(self):
        rows = [_row("a", "t1", _cell("completed", False), _cell("completed", True)),
                _row("b", "t1", _cell("completed", False), _cell("completed", True), "initial_state_mismatch"),
                _row("c", "t2", _cell("completed", True), _cell("aborted", None), "incomplete_attempt")]
        result = self.summarize(rows)
        self.assertEqual(result["pairs"], 2)  # b is left out; c stays (planned basis: aborted = no success)
        self.assertEqual((result["treatment_only"], result["reference_only"]), (1, 1))
        self.assertEqual([(item["case_id"], item["status"]) for item in result["broken_pairs"]],
                         [("b", "initial_state_mismatch")])
        self.assertIn("left out", result["verdict"])
        judged = self.summarize(rows, basis="judged")
        self.assertEqual(judged["pairs"], 1)

    def test_voided_and_infrastructure_pairs_leave_the_comparison_for_every_arm(self):
        void = dict(_cell("unjudged", None), failure_class="benchmark_void")
        infra = dict(_cell("aborted", None), failure_class="infrastructure")
        policy = dict(_cell("aborted", None), failure_class="policy")
        rows = [_row("a", "t1", _cell("completed", True), void, "incomplete_attempt"),
                _row("b", "t2", infra, _cell("completed", True), "incomplete_attempt"),
                _row("c", "t3", _cell("completed", True), policy, "incomplete_attempt"),
                _row("d", "t4", _cell("completed", False), _cell("completed", True))]
        result = self.summarize(rows)
        self.assertEqual(result["pairs"], 2)  # c counts (the policy's failure), d counts
        self.assertEqual((result["treatment_only"], result["reference_only"]), (1, 1))
        self.assertEqual([(item["case_id"], item["failure_class"]) for item in result["left_out"]],
                         [("a", "benchmark_void"), ("b", "infrastructure")])
        self.assertEqual(result["waiting_for_rerun"], 1)
        self.assertFalse(result["supported"])
        self.assertIn("INTERIM", result["verdict"])

    def test_harness_and_cleanup_lost_pairs_also_wait_for_their_rerun(self):
        """Review on PR #10: only infrastructure counted as waiting, so harness and cleanup_lost pairs could leave a
        supported verdict with no INTERIM."""
        rows = [_row(f"c{i}", f"t{i % 5}", _cell("completed", False), _cell("completed", True)) for i in range(12)]
        rows += [_row("h", "t1", _cell("completed", True), dict(_cell("aborted", None), failure_class="harness"),
                      "incomplete_attempt"),
                 _row("l", "t2", _cell("completed", True), dict(_cell("aborted", None), failure_class="cleanup_lost"),
                      "incomplete_attempt")]
        result = self.summarize(rows)
        self.assertEqual(result["waiting_for_rerun"], 2)
        self.assertFalse(result["supported"])
        self.assertIn("INTERIM: 2 pair(s)", result["verdict"])

    def test_a_pair_whose_infrastructure_reruns_are_spent_is_out_for_good_and_the_study_is_final(self):
        """design.max_infrastructure_reruns (RoboTwin formal, 2026-10-07): a kept seed the run-time expert check still
        refuses after the declared reruns leaves its pair out for every arm instead of keeping the study interim."""
        from oeh_eval.study_report import summarize

        def stuck(case: str, reruns: int) -> dict:
            infra = dict(_cell("preflight_failed", None), failure_class="infrastructure", condition_id=FAST)
            row = _row(case, "t9", _cell("completed", True), infra, "incomplete_attempt")
            row["set_aside"] = [{"folder": "superseded-infra", "attempt": f"a.{i}", "condition": FAST, "seed": 0,
                                 "status": "preflight_failed", "failure_class": "infrastructure"}
                                for i in range(reruns)]
            return row

        rows = [_row(f"c{i}", f"t{i % 5}", _cell("completed", False), _cell("completed", True)) for i in range(12)]
        design = {**self.DESIGN, "max_infrastructure_reruns": 2}
        planned = {"card": {"design": design, "study": {"id": "s", "question": "Q2", "title": "t", "factor": "f",
                                                        "split": "test"}},
                   "benchmark": "robotwin", "condition_roles": {DIRECT: "direct", FAST: "oeh_fast"},
                   "arms": [DIRECT, FAST]}

        def report(extra, card_design=design):
            tables = {"interim": True, "benchmarks": {"robotwin": {"cases": rows + extra, "deltas": [], "common": {}}}}
            return summarize({**planned, "card": {**planned["card"], "design": card_design}}, tables)

        spent = report([stuck("refused", 2)])
        comparison = spent["comparisons"][0]
        self.assertTrue(spent["final"])
        self.assertEqual(spent["pairs_out_after_reruns"], ["refused"])
        self.assertEqual((comparison["pairs"], comparison["waiting_for_rerun"]), (12, 0))
        self.assertTrue(comparison["left_out"][0]["reruns_exhausted"])
        self.assertIn("1 pair(s) left out for every arm after 2 infrastructure rerun(s)", comparison["verdict"])
        self.assertNotIn("INTERIM", comparison["verdict"])
        self.assertTrue(comparison["supported"])
        from oeh_eval.study_report import render
        text = render(spent)
        self.assertIn("left out of every comparison for every arm: refused", text)
        # A continuation: the tries a study it continues lost to infrastructure (its sealed attempt, now a replicate)
        # count against the same limit.
        continued = stuck("continued", 1)
        continued["replicates"] = [{"role": "oeh_fast", "case_id": "continued", "seed": 0,
                                    "counted": {"part": "later", "status": "preflight_failed"},
                                    "other": {"part": "earlier", "status": "preflight_failed",
                                              "failure_class": "infrastructure"}}]
        self.assertEqual(report([continued])["pairs_out_after_reruns"], ["continued"])
        continued["replicates"][0]["other"]["failure_class"] = None  # an earlier attempt that ran is no lost try
        self.assertEqual(report([continued])["pairs_out_after_reruns"], [])
        self.assertIn("refused (infrastructure, reruns spent)", text)
        # One rerun left: the pair waits and the study stays interim.
        waiting = report([stuck("refused", 1)])
        self.assertFalse(waiting["final"])
        self.assertEqual(waiting["comparisons"][0]["waiting_for_rerun"], 1)
        self.assertIn("INTERIM", waiting["comparisons"][0]["verdict"])
        # No limit on the card: unchanged, the tables' interim keeps the study interim however often it was rerun.
        unlimited = report([stuck("refused", 5)], card_design=self.DESIGN)
        self.assertFalse(unlimited["final"])
        self.assertEqual(unlimited["pairs_out_after_reruns"], [])

    def test_a_score_comparison_scores_policy_failures_zero_on_the_planned_basis(self):
        from oeh_eval.study_report import comparison_summary
        design = {**self.DESIGN, "metric": "score",
                  "comparisons": [{"treatment": FAST, "goal": "superiority", "effect_pp": 20, "assumed_sd_pp": 50}]}
        rows = [_row(f"c{i}", f"t{i % 5}", _cell("completed", False, 0.2), _cell("completed", True, 1.0))
                for i in range(12)]
        rows.append(_row("fail", "t0", _cell("completed", False, 0.5), _cell("aborted", None), "incomplete_attempt"))
        result = comparison_summary(rows, "direct", "oeh_fast", design["comparisons"][0], design,
                                    labels=(DIRECT, FAST))
        primary = result["score_primary"]
        self.assertEqual(primary["pairs"], 13)
        self.assertAlmostEqual(primary["mean_difference"], (12 * 0.8 - 0.5) / 13)
        self.assertLess(primary["p_sign_flip"], 0.05)
        self.assertTrue(result["supported"])
        self.assertIn("score points", result["verdict"])
        self.assertEqual(result["metric"], "score")

    def test_a_score_headline_comes_from_the_tables_and_a_disagreement_withholds_the_conclusion(self):
        from oeh_eval.study_report import comparison_summary
        from oeh_eval.tables import _score_delta
        design = {**self.DESIGN, "metric": "score",
                  "comparisons": [{"treatment": FAST, "goal": "superiority", "effect_pp": 20, "assumed_sd_pp": 50}]}
        rows = [_row(f"c{i}", f"t{i % 5}", _cell("completed", False, 0.2), _cell("completed", True, 1.0))
                for i in range(12)]
        rows.append(_row("no-score", "t1", _cell("completed", True), _cell("completed", False)))  # 1/0 by success
        delta = _score_delta(rows, "oeh_fast", "direct", "planned")
        result = comparison_summary(rows, "direct", "oeh_fast", design["comparisons"][0], design,
                                    labels=(DIRECT, FAST), score_delta=delta)
        primary = result["score_primary"]
        self.assertEqual(primary["source"], "eval/stable tables score_deltas")
        self.assertEqual((primary["pairs"], primary["p_sign_flip"], primary["ci95_task_bootstrap"]),
                         (delta["pairs"], delta["p_sign_flip"], delta["ci_task"]))
        self.assertTrue(primary["tables_agree"])
        self.assertAlmostEqual(primary["own_mean_difference"], (12 * 0.8 - 1) / 13)
        mean = (12 * 0.8 - 1) / 13
        self.assertAlmostEqual(primary["sd_difference"], ((12 * (0.8 - mean) ** 2 + (-1 - mean) ** 2) / 12) ** 0.5)
        wrong = comparison_summary(rows, "direct", "oeh_fast", design["comparisons"][0], design,
                                   labels=(DIRECT, FAST), score_delta={**delta, "pairs": delta["pairs"] - 1})
        self.assertFalse(wrong["score_primary"]["tables_agree"])
        # Through the report: a disagreement withholds the conclusion.
        from oeh_eval.study_report import summarize
        planned = {"card": {"design": design, "study": {"id": "s", "question": "Q2", "title": "t", "factor": "f",
                                                        "split": "development"}},
                   "benchmark": "robodojo", "condition_roles": {DIRECT: "direct", FAST: "oeh_fast"},
                   "arms": [DIRECT, FAST]}
        table = {"cases": rows, "deltas": [], "common": {}}
        agreed = summarize(planned, {"benchmarks": {"robodojo": {**table, "score_deltas": [delta]}}})
        self.assertTrue(agreed["comparisons"][0]["supported"])
        broken = summarize(planned, {"benchmarks": {"robodojo": {**table, "score_deltas": [
            {**delta, "mean_difference": delta["mean_difference"] + 0.1}]}}})
        self.assertFalse(broken["comparisons"][0]["supported"])
        self.assertTrue(broken["comparisons"][0]["verdict"].startswith("NO CONCLUSION"))

    def test_a_configuration_mismatch_makes_the_comparison_invalid(self):
        rows = [_row("a", "t1", _cell("completed", False), _cell("completed", True), "runtime_config_mismatch"),
                _row("b", "t2", _cell("completed", False), _cell("completed", True))]
        result = self.summarize(rows)
        self.assertFalse(result["supported"])
        self.assertTrue(result["verdict"].startswith("INVALID"))


if __name__ == "__main__":
    unittest.main()
