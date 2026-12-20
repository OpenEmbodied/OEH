"""rdmem_rerun_interrupted.py: the manual, single-pod rerun of interrupted attempts refuses unless the operator says
no other pod runs the lock (SOLE_RUNNER=1), and refuses while another runner or the attempt itself looks alive.
`matrix run --release-stale-claims` takes a claim held on another pod as dead (supervisor, 2026-09-27)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "ops/campaigns/rdmem-v1/scheduler/rdmem_rerun_interrupted.py"
OLD = time.time() - 7200


def age(*paths):
    for path in paths:
        for item in [path, *path.rglob("*")] if path.is_dir() else [path]:
            os.utime(item, (OLD, OLD), follow_symlinks=False)


class RerunGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / "rdmem-v1-real"
        self.logs = self.tmp / "logs"
        self.logs.mkdir()
        cases = []
        for case_id in ("dead", "fresh", "sealed"):
            output = self.out / "robodojo" / case_id
            attempt = output / "attempts" / f"oeheval-{case_id}"
            attempt.mkdir(parents=True)
            (attempt / "runner.log").write_text("...\n")
            (output / ".claim").write_text(json.dumps({"runner_id": "rdmem-c", "host": "gone-pod", "pid": 7}))
            cases.append({"case_id": case_id, "output": str(output)})
        (self.out / "robodojo" / "sealed" / "attempts" / "oeheval-sealed" / "seal.json").write_text("{}")
        age(self.out / "robodojo" / "dead")
        self.lock = self.tmp / "matrix.lock.json"
        self.lock.write_text(json.dumps({"output_root": str(self.out), "cases": cases}))
        self.calls = self.tmp / "calls.log"
        self.fake = self.tmp / "oeh-eval"
        self.fake.write_text(f'#!/bin/sh\necho "$@" >> "{self.calls}"\n')
        self.fake.chmod(0o755)
        self.env = {**os.environ, "RDMEM_E": str(self.fake), "RDMEM_L": str(self.logs), "SOLE_RUNNER": "1"}
        self.env.pop("DRY", None)

    def run_script(self, *cases, **env):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.lock), "rdmem-m", *cases],
                              env={**self.env, **env}, capture_output=True, text=True)

    def calls_made(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def test_refused_without_the_operators_word_that_no_other_pod_runs_the_lock(self):
        env = dict(self.env)
        env.pop("SOLE_RUNNER")
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.lock), "rdmem-m", "dead"], env=env,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SOLE_RUNNER=1", result.stderr)
        self.assertEqual(self.calls_made(), [])

    def test_refused_while_another_runner_of_the_lock_looks_alive(self):
        progress = self.out / "progress"
        progress.mkdir()
        (progress / "rdmem-g.json").write_text(json.dumps({"state": "running"}))
        result = self.run_script("dead")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rdmem-g", result.stderr)
        self.assertEqual(self.calls_made(), [])
        age(progress / "rdmem-g.json")  # a runner that died hours ago still says "running"
        self.assertEqual(self.run_script("dead").returncode, 0)
        self.assertEqual(len(self.calls_made()), 1)

    def test_reruns_only_dead_interrupted_attempts_with_both_flags(self):
        result = self.run_script("dead", "fresh", "sealed", "unknown")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("REFUSED fresh", result.stdout)
        self.assertIn("SKIP sealed", result.stdout)
        self.assertIn("REFUSED unknown", result.stdout)
        self.assertEqual(self.calls_made(), [f"matrix run --lock {self.lock} --runner-id rdmem-m --case dead "
                                             "--release-stale-claims --rerun-interrupted"])

    def test_dry_run_and_freeze_run_nothing(self):
        self.assertIn("DRY ", self.run_script("dead", DRY="1").stdout)
        (self.logs / "FREEZE").touch()
        self.assertIn("stopping: FREEZE", self.run_script("dead").stdout)
        self.assertEqual(self.calls_made(), [])


if __name__ == "__main__":
    unittest.main()
