"""A hosted model's provider refusing the operator's account, key, model or budget is infrastructure, not the arm's
failure (the OEH baseline line's dev run, 2026-09-28: the OpenAI project reached its spend limit mid-episode, HTTP
429 insufficient_quota / project_spend_limit_exceeded).

The policy runtime reports the provider's own answer in its fatal report; the evaluator's list decides whether it is
a refusal, so a policy cannot excuse its other failures by reporting them. The benchmark's client may still judge the
cut episode: that judgment stays in the record but does not stand, whatever it was (the rule reads the cause, R3).
"""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok

from oeh_eval import campaign, runtime_config
from oeh_eval.campaign import run_campaign
from oeh_eval.runtime_config import provider_refusal, report_policy_fatal
from oeh_eval.tables import EXCLUDED_CLASSES, build_tables

SPENT = {"status": 429, "type": "insufficient_quota", "code": "project_spend_limit_exceeded"}
RATE_LIMITED = {"status": 429, "type": "requests", "code": "rate_limit_exceeded"}
OUTCOMES = {"direct": ok(True), "oeh_fast": ok(False), "oeh_hybrid": ok(False)}


class ProviderRefusalListTest(unittest.TestCase):
    def test_the_evaluators_list_decides_what_is_a_refusal(self):
        self.assertEqual(provider_refusal({"provider_error": SPENT}),
                         "HTTP 429, type insufficient_quota, code project_spend_limit_exceeded")
        for error in ({"status": 401}, {"status": 404, "type": "invalid_request_error", "code": "model_not_found"},
                      {"status": 400, "type": "authentication_error"}, {"code": "billing_hard_limit_reached"},
                      # unreachable at the policy's preflight: no episode step ran (an outage later is not listed)
                      {"status": None, "type": "teacher_unavailable", "code": runtime_config.PREFLIGHT_UNREACHABLE}):
            self.assertIsNotNone(provider_refusal({"provider_error": error}), error)
        for report in ({"provider_error": RATE_LIMITED}, {"provider_error": {"status": 500, "type": "server_error"}},
                       {"provider_error": {"status": None, "type": "URLError"}},
                       {"reason": "review teacher refused: insufficient_quota"},  # text alone excuses nothing
                       {"provider_error": "429 insufficient_quota"}, None):
            self.assertIsNone(provider_refusal(report), report)

    def test_the_fatal_report_keeps_the_providers_status_type_and_code_and_the_first_report(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict("os.environ", {"OEH_EVAL_EVENTS": str(Path(temp) / "policy-events.jsonl")}):
            path = report_policy_fatal("review teacher refused",
                                       provider_error=dict(SPENT, message="You exceeded your current quota"))
            self.assertIsNone(report_policy_fatal("policy runtime failed to start: RuntimeError"))
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((report["reason"], report["provider_error"]), ("review teacher refused", SPENT))


class ProviderRefusalCampaignTest(unittest.TestCase):
    def run_case(self, provider_error) -> tuple[dict, dict]:
        """Direct runs normally; OEH fast's benchmark judges the cut episode a failure, then its policy reports fatal
        with ``provider_error`` and the watch stops the run. Returns (fast attempt row, tables)."""
        stopped = threading.Event()

        def benchmark(command, *, cwd, env, timeout, log_path):
            result = fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            if env["OEH_EVAL_CONDITION"] != ROLE_IDS["oeh_fast"]:
                return result
            with patch.dict("os.environ", {"OEH_EVAL_EVENTS": env["OEH_EVAL_EVENTS"]}):
                runtime_config.report_policy_fatal("review teacher refused: teacher refused: {...}",
                                                   provider_error=provider_error)
            self.assertTrue(stopped.wait(10), "the watch never stopped the run")
            return -15, None, 1.0

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "runs/robodojo/classify_objects"
            config = fake_config(root, "robodojo", "classify_objects", OUTCOMES)
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(campaign, "_reap", side_effect=lambda marker, *args, **kwargs: stopped.set() or []), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.05):
                run_campaign(config, output, conditions=[ROLE_IDS["direct"]])
                stopped.clear()  # the direct attempt's own post-run reap
                report = run_campaign(config, output, conditions=[ROLE_IDS["oeh_fast"]])
            [row] = [item for item in report["attempts"] if item["condition"] == ROLE_IDS["oeh_fast"]]
            seal = json.loads((output / "attempts" / row["attempt_id"] / "seal.json").read_text(encoding="utf-8"))
            self.assertIn("policy_fatal", seal["attachments"])
            # The campaign says why it stopped: a refusal ends it (and `matrix run`), nothing else does here.
            self.assertEqual(report.get("provider_refusal"), provider_refusal({"provider_error": provider_error}))
            return row, build_tables([root / "runs"])

    def test_a_spent_budget_is_infrastructure_and_the_judgment_of_the_cut_episode_does_not_stand(self):
        row, tables = self.run_case(SPENT)
        self.assertEqual((row["status"], row["failure_class"]), ("aborted", "infrastructure"))
        self.assertEqual((row["native"]["valid"], row["native"]["success"]), (True, False))  # kept, not counted
        self.assertIn("a hosted model's provider refused the operator's account, key, model or budget "
                      "(HTTP 429, type insufficient_quota, code project_spend_limit_exceeded)", row["status_reason"])
        table = tables["benchmarks"]["robodojo"]
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_fast-direct" and d["basis"] == "planned")
        self.assertEqual([item["reason"] for item in delta["excluded"]],
                         [f"2 OEH fast: {EXCLUDED_CLASSES['infrastructure']}"])
        self.assertEqual(tables["pending"]["infrastructure"], 1)  # INTERIM until its rerun

    def test_a_rate_limit_is_not_a_refusal_and_the_judged_failure_counts(self):
        row, tables = self.run_case(RATE_LIMITED)
        self.assertEqual((row["status"], row["failure_class"], row["native"]["success"]), ("completed", None, False))
        self.assertIn("the policy server can serve no further episode", row["runner_issue"])
        self.assertEqual(tables["pending"]["infrastructure"], 0)


if __name__ == "__main__":
    unittest.main()
