"""A run whose policy can serve no further episode, while the official loop kept going, seals promptly.

On the pod (2026-09-25) RoboDojo's official client retried seed after seed once the OEH policy had
closed its episode, and would have run to the attempt's wall-clock limit. The campaign watches the
attempt directory: the policy server's own policy-fatal.json stops the run at once; once the runtime
writes attempt_closed to the live sidecar, an official loop still running after the grace period is
stopped. Either way the attempt seals aborted with the reason. A loop that ends normally is untouched.
"""

import json
import sys
import threading
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok

from oeh_eval import campaign, runtime_config
from oeh_eval.campaign import run_campaign
from oeh_eval.record import encoded
from oeh_eval.robodojo import RoboDojoScenario

CLOSED = {"kind": "attempt_closed", "payload": {"reason": "runner_failed", "native_steps": 0,
                                                "native_outcome": "owned_by_evaluator"}}


class PolicyClosedWatchTest(unittest.TestCase):
    def test_sealed_runtime_closure_stops_a_loop_when_final_sidecar_drain_is_lost(self):
        stopped = threading.Event()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = root / "runtime" / "events.jsonl"
            runtime.parent.mkdir()
            watch = campaign._PolicyClosedWatch(root / "missing-sidecar.jsonl", stopped.set,
                                                grace=0.1, interval=0.02, runtime_events=runtime)
            watch.start()
            try:
                runtime.write_bytes(encoded(CLOSED))
                self.assertTrue(stopped.wait(2), "sealed runtime closure was not observed")
                self.assertIn("policy runtime closed the attempt", watch.reason)
            finally:
                watch.finish()

    def test_robodojo_finds_the_runtime_seal_after_a_failed_drain(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "policy.json"
            config.write_text(json.dumps({"output": str(root / "runtimes"), "mode": "hybrid"}))
            condition = SimpleNamespace(policy=SimpleNamespace(kind="oeh"),
                                        configuration={"policy_config": str(config)})
            plan = SimpleNamespace(attempt_id="episode", condition=condition)
            scenario = RoboDojoScenario(SimpleNamespace(layout_selection=None))
            scenario.runs["episode"] = "episode.r123"
            expected = root / "runtimes/episode.r123/hybrid/events.jsonl"
            self.assertEqual(scenario.policy_runtime_events(plan, "episode.r123"), expected)
            self.assertEqual(scenario.additional_evidence(plan),
                             {"oeh_runtime_events": expected, "oeh_runtime_seal": expected.with_name("seal.json")})

    def test_robodojo_attaches_the_layout_selection_and_the_runtime_seal_together(self):
        # eval/stable merged the rdmem line (layout evidence) and this review (runtime evidence); each had added its
        # own additional_evidence, and the class kept only the second. An OEH attempt on a selected layout needs both.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "policy.json"
            config.write_text(json.dumps({"output": str(root / "runtimes"), "mode": "fast"}))
            condition = SimpleNamespace(policy=SimpleNamespace(kind="oeh"),
                                        configuration={"policy_config": str(config)})
            plan = SimpleNamespace(attempt_id="episode", condition=condition, output=root / "attempt")
            scenario = RoboDojoScenario(SimpleNamespace(layout_selection={"method": "robodojo_resume_manifest",
                                                                          "layout_count": 12}))
            scenario.runs["episode"] = "episode.r7"
            events = root / "runtimes/episode.r7/fast/events.jsonl"
            self.assertEqual(scenario.additional_evidence(plan),
                             {"resume_manifest": root / "attempt/resume-manifest.json",
                              "layout_selection": root / "attempt/layout-selection.json",
                              "oeh_runtime_events": events, "oeh_runtime_seal": events.with_name("seal.json")})

    def run_fast(self, *, loop_keeps_running: bool) -> dict:
        stopped = threading.Event()

        def benchmark(command, *, cwd, env, timeout, log_path):
            result = fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            with open(env["OEH_EVAL_EVENTS"], "ab") as stream:
                stream.write(encoded(CLOSED))
            if loop_keeps_running:
                self.assertTrue(stopped.wait(10), "the watch never stopped the run")
                return -15, None, 1.0
            return result

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "classify_objects", {"oeh_fast": ok(False)})
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(campaign, "_reap", side_effect=lambda marker, *args, **kwargs: stopped.set() or []), \
                    patch.object(campaign, "POLICY_CLOSED_GRACE_SECONDS", 0.3), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.05):
                report = run_campaign(config, root / "campaign", conditions=[ROLE_IDS["oeh_fast"]])
        [row] = report["attempts"]
        return row

    def test_official_loop_that_outlives_the_closed_policy_is_stopped_and_its_valid_result_stands(self):
        # The benchmark judged the episode before the loop ran on: the attempt is judged on that result, and the stop
        # is kept as the runner's issue (review 2026-09-28, e1). Without a valid result it would seal aborted, policy.
        row = self.run_fast(loop_keeps_running=True)
        self.assertEqual((row["status"], row["failure_class"]), ("completed", None))
        self.assertTrue(row["native"]["valid"])
        self.assertIn("the policy runtime closed the attempt (runner_failed) and the official loop was still running",
                      row["runner_issue"])

    def test_the_policy_servers_fatal_report_stops_the_run_at_once(self):
        stopped = threading.Event()
        reason = "policy runtime failed to start: RuntimeError: kernel startup failed"

        def benchmark(command, *, cwd, env, timeout, log_path):
            fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            with patch.dict("os.environ", {"OEH_EVAL_EVENTS": env["OEH_EVAL_EVENTS"]}):
                runtime_config.report_policy_fatal(reason)  # as the OEH Model writes it
            self.assertTrue(stopped.wait(10), "the watch never stopped the run")
            return -15, None, 1.0

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "classify_objects", {"oeh_fast": ok(False)})
            output = root / "campaign"
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(campaign, "_reap", side_effect=lambda marker, *args, **kwargs: stopped.set() or []), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.05):  # the 600 s grace is not waited for
                report = run_campaign(config, output, conditions=[ROLE_IDS["oeh_fast"]])
            [row] = report["attempts"]
            # The benchmark still judged the episode (a failure): a harness that cannot serve is judged, not excused.
            self.assertEqual((row["status"], row["native"]["success"]), ("completed", False))
            self.assertEqual(row["runner_issue"], f"the policy server can serve no further episode: {reason}")
            seal = json.loads((output / "attempts" / row["attempt_id"] / "seal.json").read_text())
            self.assertIn("policy_fatal", seal["attachments"])

    def test_loop_that_ends_after_the_policy_closes_is_untouched(self):
        row = self.run_fast(loop_keeps_running=False)
        self.assertEqual((row["status"], row["status_reason"]), ("completed", None))

    @unittest.skipUnless(Path("/proc/self/environ").is_file(), "needs /proc (Linux)")
    def test_a_real_spinning_loop_is_stopped_through_its_execution_marker(self):
        real = campaign._run_command
        # The official loop: the policy has closed; the process keeps cycling (sleeps) until stopped.
        script = ("import os, sys; open(os.environ['OEH_EVAL_EVENTS'], 'ab').write(sys.argv[1].encode()); "
                  "import time; time.sleep(300)")

        def benchmark(command, *, cwd, env, timeout, log_path):
            fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            return real([sys.executable, "-c", script, encoded(CLOSED).decode()], cwd=cwd, env=env,
                        timeout=timeout, log_path=log_path)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "classify_objects", {"oeh_fast": ok(False)})
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(campaign, "POLICY_CLOSED_GRACE_SECONDS", 1.0), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.1):
                report = run_campaign(config, root / "campaign", conditions=[ROLE_IDS["oeh_fast"]])
        [row] = report["attempts"]
        # The benchmark judged the episode before the loop spun on, so the valid result stands and the stop is the
        # runner's issue (review 2026-09-28, e1). This Linux-only test still expected `aborted` until its first
        # Linux run (CI on pull request #5): it never ran on macOS, where the rule changed.
        self.assertEqual((row["status"], row["failure_class"]), ("completed", None))
        self.assertIn("the policy runtime closed the attempt (runner_failed)", row["runner_issue"])
        self.assertLess(row["episode_wall_seconds"], 60)


if __name__ == "__main__":
    unittest.main()
