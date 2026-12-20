"""An execution's whole process tree is stopped at teardown, including processes that left its session.

RoboDojo's Isaac eval client runs in its own session, so stopping the runner's process group leaves it
alive (and holding the GPU) after an abort. Every process an execution starts inherits the execution's
marker; teardown stops whatever still holds it and the attempt records what was stopped. The /proc scan
is Linux-only: the real-process tests skip elsewhere and run on the pods.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok

from oeh_eval.campaign import EXECUTION_ENV, _marked, _reap, _run_command, run_campaign

LINUX = Path("/proc/self/environ").is_file()
SLEEPER = [sys.executable, "-c", "import time; time.sleep(300)"]


def alive(pid: int) -> bool:
    """Running and not a zombie (a container's init may never reap an orphan)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


class MarkedProcessScanTest(unittest.TestCase):
    def test_scan_finds_only_processes_holding_this_executions_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = Path(temp)

            def process(pid, environ: bytes, cmdline: bytes = b"cmd\0"):
                (proc / str(pid)).mkdir()
                (proc / str(pid) / "environ").write_bytes(environ)
                (proc / str(pid) / "cmdline").write_bytes(cmdline)

            process(101, f"A=1\0{EXECUTION_ENV}=att.r1\0".encode(), b"python\0-u\0main.py\0")
            process(102, f"{EXECUTION_ENV}=att.r12\0".encode())      # another execution
            process(103, f"X={EXECUTION_ENV}=att.r1\0".encode())     # the marker as a value, not the variable
            process(os.getpid(), f"{EXECUTION_ENV}=att.r1\0".encode())  # the runner never stops itself
            (proc / "104").mkdir()                                   # exited meanwhile
            (proc / "self").mkdir()
            self.assertEqual(_marked("att.r1", proc), [(101, "python -u main.py")])
            self.assertEqual(_marked("att.r1", proc / "missing"), [])

    def test_nothing_marked_means_nothing_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            started = time.monotonic()
            self.assertEqual(_reap("att.r1", Path(temp), grace=5), [])
            self.assertLess(time.monotonic() - started, 1)


@unittest.skipUnless(LINUX, "needs /proc (Linux)")
class ExecutionTreeTest(unittest.TestCase):
    def test_a_process_that_left_the_session_is_stopped_after_the_run(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = f"test.r{os.getpid()}"
            # Like robodojo.sh: leave a child in a new session, then exit.
            script = ("import subprocess, sys; "
                      f"p = subprocess.Popen({SLEEPER!r}, start_new_session=True); print(p.pid, flush=True)")
            log = Path(temp) / "runner.log"
            rc, failure, _ = _run_command([sys.executable, "-c", script], cwd=Path(temp),
                                          env={**os.environ, EXECUTION_ENV: marker}, timeout=60, log_path=log)
            orphan = int(log.read_text().split()[0])
            self.assertEqual((rc, failure), (0, None))
            self.assertTrue(alive(orphan))  # the runner's process group does not reach it
            reaped = _reap(marker, grace=5)
            self.assertEqual([item["pid"] for item in reaped], [orphan])
            self.assertFalse(alive(orphan))

    def test_an_interrupted_run_stops_its_whole_tree_before_the_interrupt_propagates(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = f"test.i{os.getpid()}"
            script = ("import subprocess, sys, time; "
                      f"p = subprocess.Popen({SLEEPER!r}, start_new_session=True); print(p.pid, flush=True); "
                      "time.sleep(300)")
            log = Path(temp) / "runner.log"
            real_wait = subprocess.Popen.wait
            interrupted = []

            def wait(process, timeout=None):  # the operator's second SIGINT lands while the run is waited on
                if not interrupted:
                    deadline = time.monotonic() + 30
                    while not log.read_text().strip() and time.monotonic() < deadline:  # the child has spawned
                        time.sleep(0.05)
                    interrupted.append(True)
                    raise KeyboardInterrupt("SIGINT")
                return real_wait(process, timeout=timeout)

            with patch.object(subprocess.Popen, "wait", wait), self.assertRaises(KeyboardInterrupt):
                _run_command([sys.executable, "-c", script], cwd=Path(temp),
                             env={**os.environ, EXECUTION_ENV: marker}, timeout=60, log_path=log)
            orphan = int(log.read_text().split()[0])
            self.assertFalse(alive(orphan))
            self.assertEqual(_marked(marker), [])

    def test_attempt_records_the_processes_its_run_left_behind(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spawned = []

            def leaves_a_process(command, *, cwd, env, timeout, log_path):
                spawned.append(subprocess.Popen(SLEEPER, env=env, start_new_session=True))
                return fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

            config = fake_config(root, "robodojo", "classify_objects", {"direct": ok(False)})
            output = root / "campaign"
            with patch("oeh_eval.campaign._run_command", side_effect=leaves_a_process):
                report = run_campaign(config, output, conditions=[ROLE_IDS["direct"]])
            [row] = report["attempts"]
            self.assertEqual(row["status"], "completed")  # what a run leaves behind is evidence, not a status
            events = [json.loads(line) for line in
                      (output / "attempts" / row["attempt_id"] / "events.jsonl").read_text().splitlines()]
            [reaped] = [event["payload"] for event in events if event["kind"] == "processes_reaped"]
            execution = next(event["payload"]["run_id"] for event in events if event["kind"] == "execution")
            self.assertEqual(reaped["execution"], execution)
            self.assertEqual([item["pid"] for item in reaped["processes"]], [spawned[0].pid])
            self.assertIsNotNone(spawned[0].wait(timeout=5))


if __name__ == "__main__":
    unittest.main()
