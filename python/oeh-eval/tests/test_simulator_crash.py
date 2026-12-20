"""A simulator that reports a lost GPU is stopped, and its attempt counts as infrastructure, not as the arm's failure.

On pod d24tuddy2218c0 (2026-09-28) Isaac Sim reported a GPU crash during scene setup and then, instead of exiting,
waited on a crash dialog a headless pod cannot show; the attempt ran 27 min until an operator killed it, and the
wall clock would have waited up to 3 h. Before the watch, the same crash sealed as a policy failure whenever the
evaluator stopped the run or the simulator exited by itself.
"""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import fixture_campaigns as fx
from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok, status

from oeh_eval import campaign
from oeh_eval.campaign import run_campaign
from oeh_eval.robodojo import RoboDojoScenario

# The crash as the pod's runner.log showed it (the teammate's report); the dialog line then repeats.
KIT_CRASH = ("[carb.graphics-vulkan.plugin] GPU crash is detected\n"
             "GPU pagefault occured\n"
             "VkResult: ERROR_DEVICE_LOST\n"
             "[gpu.foundation.plugin] A GPU crash occurred. Exiting the application...\n")
DIALOG = "sh: 1: zenity: not found\n"


class SimulatorCrashWatchTest(unittest.TestCase):
    def test_a_crash_line_written_in_pieces_is_found_and_the_run_stopped_after_the_grace(self):
        stopped = threading.Event()
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "runner.log"
            log.write_text("Isaac Sim starting\n")
            watch = campaign._SimulatorCrashWatch(log, RoboDojoScenario.crash_markers, stopped.set,
                                                  grace=0.2, interval=0.02)
            watch.start()
            try:
                with log.open("a") as stream:
                    stream.write("[carb.graphics-vulkan.plugin] GPU crash is det")
                    stream.flush()
                    time.sleep(0.1)  # a poll reads the first half on its own
                    stream.write("ected\n" + DIALOG)
                self.assertTrue(stopped.wait(5), "the watch never stopped the run")
            finally:
                watch.finish()
        self.assertEqual(watch.crash, "[carb.graphics-vulkan.plugin] GPU crash is detected")
        self.assertIn("the simulator reported a GPU crash ([carb.graphics-vulkan.plugin] GPU crash is detected)",
                      watch.reason)

    def test_a_crash_line_without_its_newline_is_found_while_the_simulator_hangs(self):
        stopped = threading.Event()
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "runner.log"
            log.write_text("Isaac Sim starting\nVkResult: ERROR_DEVICE_LOST")  # and then nothing more
            watch = campaign._SimulatorCrashWatch(log, RoboDojoScenario.crash_markers, stopped.set,
                                                  grace=0.1, interval=0.02)
            watch.start()
            try:
                self.assertTrue(stopped.wait(5), "the watch never stopped the run")
            finally:
                watch.finish()
        self.assertEqual(watch.crash, "VkResult: ERROR_DEVICE_LOST")

    def test_a_log_without_a_crash_or_a_scenario_without_markers_is_left_alone(self):
        stopped = threading.Event()
        with tempfile.TemporaryDirectory() as temp:
            normal, crashed = Path(temp) / "normal.log", Path(temp) / "crashed.log"
            normal.write_text("Isaac Sim starting\nSuccess nums: 1, Fail nums: 0, Unstable nums: 0\n")
            crashed.write_text(KIT_CRASH)
            quiet = campaign._SimulatorCrashWatch(normal, RoboDojoScenario.crash_markers, stopped.set,
                                                  grace=0.0, interval=0.02)
            # A benchmark that declares no markers is never judged by them, whatever its log says.
            unwatched = campaign._SimulatorCrashWatch(crashed, (), stopped.set, grace=0.0, interval=0.02)
            for watch in (quiet, unwatched):
                watch.start()
            time.sleep(0.2)
            for watch in (quiet, unwatched):
                watch.finish()
        self.assertFalse(stopped.is_set())
        self.assertEqual([(watch.crash, watch.reason) for watch in (quiet, unwatched)], [(None, None)] * 2)

    def run_crash(self, outcome, *, hangs: bool) -> tuple[dict, list[dict]]:
        """One OEH fast attempt whose simulator crashes: it hangs on the dialog until stopped, or exits 1."""
        stopped = threading.Event()
        hang = {}

        def benchmark(command, *, cwd, env, timeout, log_path):
            fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            with log_path.open("a") as log:
                log.write(KIT_CRASH)
                log.flush()
                if not hangs:
                    return 1, None, 1.0
                deadline = time.monotonic() + 10  # a watch that never stops it fails the test, not hangs it
                while not stopped.wait(0.01) and time.monotonic() < deadline:  # Kit's crash dialog, until stopped
                    log.write(DIALOG)
                    log.flush()
            hang["stopped"] = stopped.is_set()
            return -15, None, 1.0

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "classify_objects", {"oeh_fast": outcome})
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(campaign, "_reap", side_effect=lambda marker, *args, **kwargs: stopped.set() or []), \
                    patch.object(fx.FakeScenario, "crash_markers", RoboDojoScenario.crash_markers, create=True), \
                    patch.object(campaign, "SIMULATOR_CRASH_GRACE_SECONDS", 1.0 if hangs else 600.0), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.05):
                report = run_campaign(config, root / "campaign", conditions=[ROLE_IDS["oeh_fast"]])
            [row] = report["attempts"]
            events = root / "campaign/attempts" / row["attempt_id"] / "events.jsonl"
            if hangs:
                self.assertTrue(hang["stopped"], "the watch never stopped the hung simulator")
            return row, [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]

    def test_a_hung_simulator_is_stopped_and_the_attempt_counts_as_infrastructure(self):
        row, events = self.run_crash(status("aborted"), hangs=True)
        self.assertEqual((row["status"], row["failure_class"]), ("aborted", "infrastructure"))
        self.assertIn("the simulator reported a GPU crash ([carb.graphics-vulkan.plugin] GPU crash is detected) "
                      "and was still running 1 s later", row["status_reason"])
        [crash] = [event["payload"] for event in events if event["kind"] == "simulator_crash"]
        self.assertEqual(crash, {"line": "[carb.graphics-vulkan.plugin] GPU crash is detected",
                                 "stopped_by_evaluator": True})

    def test_a_simulator_that_exits_after_its_crash_report_counts_as_infrastructure(self):
        # Kit's documented path ("Exiting the application..."): exit 1, no native result. It sealed as policy before.
        row, events = self.run_crash(status("aborted"), hangs=False)
        self.assertEqual((row["status"], row["failure_class"]), ("aborted", "infrastructure"))
        self.assertEqual(row["status_reason"], "runner exited 1; the simulator reported a GPU crash: "
                                               "[carb.graphics-vulkan.plugin] GPU crash is detected")
        self.assertIn({"line": "[carb.graphics-vulkan.plugin] GPU crash is detected", "stopped_by_evaluator": False},
                      [event["payload"] for event in events if event["kind"] == "simulator_crash"])

    def test_a_valid_native_result_stands_and_keeps_the_crash_as_the_runners_issue(self):
        row, _ = self.run_crash(ok(True), hangs=False)
        self.assertEqual((row["status"], row["failure_class"], row["native"]["success"]), ("completed", None, True))
        self.assertIn("the simulator reported a GPU crash", row["runner_issue"])

    @unittest.skipUnless(Path("/proc/self/environ").is_file(), "needs /proc (Linux)")
    def test_a_real_hung_simulator_is_stopped_through_its_execution_marker(self):
        real = campaign._run_command
        script = ("import sys, time\nsys.stdout.write(sys.argv[1])\nsys.stdout.flush()\n"
                  "while True:\n    sys.stdout.write(sys.argv[2])\n    sys.stdout.flush()\n    time.sleep(0.05)\n")

        def benchmark(command, *, cwd, env, timeout, log_path):
            fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            return real([sys.executable, "-c", script, KIT_CRASH, DIALOG], cwd=cwd, env=env, timeout=timeout,
                        log_path=log_path)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "classify_objects", {"oeh_fast": status("aborted")})
            with patch.object(campaign, "_run_command", side_effect=benchmark), \
                    patch.object(fx.FakeScenario, "crash_markers", RoboDojoScenario.crash_markers, create=True), \
                    patch.object(campaign, "SIMULATOR_CRASH_GRACE_SECONDS", 0.5), \
                    patch.object(campaign, "WATCH_INTERVAL_SECONDS", 0.1):
                report = run_campaign(config, root / "campaign", conditions=[ROLE_IDS["oeh_fast"]])
        [row] = report["attempts"]
        self.assertEqual((row["status"], row["failure_class"]), ("aborted", "infrastructure"))
        self.assertLess(row["episode_wall_seconds"], 60)


if __name__ == "__main__":
    unittest.main()
