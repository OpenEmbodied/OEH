"""RoboTwin kept seeds (L14): one official expert-check search per case, then every condition on that seed.

The pre-pass (`oeh_eval.robotwin_kept_seed find`) runs for real against the fixture host: the vendored pinned
`script/eval_policy.py` through the vendored OpenWAM wrapper, in a subprocess, with the fake simulator of
`robotwin_fixture.py`. The campaign tests run the real launcher, server and client (see test_robotwin.py).
"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pytest

from oeh_eval import robotwin, robotwin_kept_seed
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.registry import load_config
from oeh_eval.robotwin_client import NATIVE_SCHEMA

import robotwin_fixture as fx

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
HAS_OEH_POLICY = importlib.util.find_spec("oeh_policy") is not None
MISSING = [name for name in ("numpy", "yaml", "websockets", "cv2", "PIL") if importlib.util.find_spec(name) is None]
needs_client_deps = unittest.skipIf(MISSING, f"RoboTwin client dependencies missing: {MISSING}")
MATCH = ["seed", "actual_layout", "initial_observation_sha256"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_dir",
           "model.checkpoint_sha256", "model.normalization_sha256", "inputs", "budgets", "compute"]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def setups(*items) -> list[dict]:
    """A setup trail: an int is a completed setup, (seed, error) a failed one."""
    return [{"seed": item[0], "outcome": "failed", "error": item[1]} if isinstance(item, tuple)
            else {"seed": item, "outcome": "completed"} for item in items]


class KeptFromTrailTest(unittest.TestCase):
    def test_the_kept_seed_is_set_up_twice_after_each_rejected_one_once(self):
        trail = setups((100000, "UnStableError"), 100001, 100002, 100002)  # 100001: set up, the expert failed
        self.assertEqual(robotwin_kept_seed.kept_from_trail(trail, 100000), 100002)
        self.assertEqual(robotwin_kept_seed.kept_from_trail(setups(200000, 200000), 200000), 200000)

    def test_a_trail_the_search_cannot_have_made_is_refused(self):
        cases = {"ends in no kept seed": setups(100000),
                 "not the expert check's search from 100000": setups(100001, 100001),
                 "is not the expert check's search": setups(100000, 100002, 100002),
                 "outside": setups(*range(100000, 100003), 200000, 200000)}
        for reason, trail in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "not the expert check|no kept"):
                robotwin_kept_seed.kept_from_trail(trail, 100000)
        with self.assertRaisesRegex(ValueError, "outcomes"):
            robotwin_kept_seed.kept_from_trail(setups(100000, (100000, "RuntimeError")), 100000)

    def test_case_lists_skip_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.txt"
            path.write_text("# header\n\na__demo_clean__s1  # short\nb__demo_randomized__s1\n")
            self.assertEqual(robotwin_kept_seed.read_cases([path]), ["a__demo_clean__s1", "b__demo_randomized__s1"])
        self.assertIsNone(robotwin_kept_seed.read_cases([]))


@needs_client_deps
class PrePassTest(unittest.TestCase):
    """The search runs once, through the pinned loop, and stops at the policy episode's reset."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def find(self, host, out, **kwargs):
        with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit):
            return robotwin_kept_seed.find(host.panel, kwargs.pop("cases", None), robotwin_root=host.robotwin,
                                           openwam_root=host.openwam, python=host.robotwin_env / "bin/python",
                                           out=out, **kwargs)

    def test_the_search_keeps_the_first_seed_the_expert_solves_and_records_it_once(self):
        host = fx.build(self.base / "host", unstable=(100000, 100001))
        out = self.base / "state/robotwin-kept-seeds.json"
        record = self.find(host, out, cases=[fx.CASE])
        self.assertEqual(json.loads(out.read_text()), record)
        case = record["cases"][fx.CASE]
        self.assertEqual((case["kept_seed"], case["native_seed_start"], case["seed"]), (100002, 100000, 0))
        self.assertEqual(case["trail"], setups((100000, "UnStableError"), (100001, "UnStableError"), 100002, 100002))
        self.assertEqual((record["schema"], record["panel"]["sha256"]), (robotwin_kept_seed.SCHEMA, fx.sha(host.panel)))
        self.assertEqual(record["robotwin"]["head"], host.commit)
        self.assertEqual(set(record["robotwin"]["files_sha256"]),
                         {*robotwin_kept_seed.SOURCES, "task_config/demo_clean.yml", f"envs/{fx.TASK}.py"})
        # No action was taken and nothing is left in the checkout: the probe's eval_result directory is gone, and
        # what else git sees is the bytecode the import left, which upstream's .gitignore ignores (__pycache__/).
        self.assertFalse((host.robotwin / "eval_result" / fx.TASK / robotwin_kept_seed.POLICY).exists())
        status = subprocess.check_output(["git", "-C", str(host.robotwin), "status", "--porcelain"], text=True)
        self.assertEqual([line for line in status.splitlines() if not line.rstrip("/").endswith("__pycache__")], [])
        with self.assertRaisesRegex(SystemExit, "written once"):
            self.find(host, out)

    def test_the_pre_pass_runs_only_on_the_unmodified_pin_and_a_frozen_panel(self):
        host = fx.build(self.base / "host")
        task = host.robotwin / f"envs/{fx.TASK}.py"
        task.write_text(task.read_text() + "\n")
        with self.assertRaisesRegex(SystemExit, "unmodified RoboTwin pin"):
            self.find(host, self.base / "kept.json")
        subprocess.run(["git", "-C", str(host.robotwin), "checkout", "-q", "--", "."], check=True)
        panel = json.loads(host.panel.read_text())
        panel["benchmarks"]["robotwin"]["status"] = "draft"
        host.panel.write_text(json.dumps(panel))
        with self.assertRaisesRegex(SystemExit, "not frozen"):
            self.find(host, self.base / "kept.json")
        with self.assertRaisesRegex(SystemExit, "no RoboTwin case"):
            panel["benchmarks"]["robotwin"]["status"] = "frozen"
            host.panel.write_text(json.dumps(panel))
            self.find(host, self.base / "kept.json", cases=["no_such_case"])
        self.assertFalse((self.base / "kept.json").exists())


class KeptSeedLoaderTest(unittest.TestCase):
    def test_a_kept_seed_lies_in_the_panel_seeds_block(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            host = fx.build(base / "host")
            with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit):
                direct = {"openwam_direct": fx.condition(host, "openwam_direct")}
                for value in (99999, 200000, "100001", True):
                    with self.subTest(kept=value), self.assertRaisesRegex(ValueError, "not a native seed in this"):
                        load_config(fx.campaign(host, direct, base / "bad.json", settings={"kept_seed": value}))
                config = load_config(fx.campaign(host, direct, base / "ok.json", settings={"kept_seed": 100003}))
            scenario = config.scenario(0, "openwam_direct")
            self.assertEqual(scenario.reset["kept_seed"], 100003)
            self.assertEqual(scenario.reset["native_seed_start"], 100000)  # the protocol's start, recorded as is


class KeptSeedJudgeTest(unittest.TestCase):
    """With a kept seed the search starts there: its trail is that seed twice, and the episode ran on it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base)
        with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", self.host.commit):
            self.config = load_config(fx.campaign(
                self.host, {"openwam_direct": fx.condition(self.host, "openwam_direct")}, self.base / "campaign.json",
                settings={"kept_seed": 100003}))
        self.plan = AttemptPlan("oeheval-stack_bowls_two-0-openwam_direct", "development",
                                self.config.scenario(0, "openwam_direct"), self.config.conditions["openwam_direct"],
                                self.base / "attempt")
        self.plan.output.mkdir()
        self.run = self.plan.attempt_id + ".r0123abcd"
        self.config.runs[self.plan.attempt_id] = self.run

    def judge(self, *, seed=100003, **native):
        result = robotwin.result_root(self.config, self.plan, self.run) / "2026-10-05 12:00:00/_result.txt"
        if result.parent.exists():
            for item in result.parent.iterdir():
                item.unlink()
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("Timestamp: 2026-10-05 12:00:00\n\nInstruction Type: unseen\n\n0.01")
        data = {"schema": NATIVE_SCHEMA, "task": fx.TASK, "task_config": "demo_clean",
                "policy_name": "openwam2robotwin_interface", "ckpt_setting": self.run, "instruction_type": "unseen",
                "requested_seed": 0, "requested_seed_start": 100000, "kept_seed": 100003, "test_num": 1,
                "task_env_test_num": 1, "returned_now_seed": seed + 1, "returned_suc": 1, "suc": 1,
                "actual_seed": seed, "policy_resets": [seed], "setup_calls": setups(seed, seed), "eval_calls": 3,
                "native_steps": 3, "step_lim": 900, "eval_success": True, "cwd": str(self.host.robotwin), **native}
        (self.plan.output / "native-episode.json").write_text(json.dumps(data))
        log = ["[eval_policy_wrapper] overriding RoboTwin eval test_num=1",
               "step: \x1b[92m1 / 900\x1b[0m\r\x1b[92mSuccess!\x1b[0m",
               f"Success rate: \x1b[96m1/1\x1b[0m => 100.0%, current seed: \x1b[90m{seed}\x1b[0m",
               f"Data has been saved to {result.relative_to(self.host.robotwin)}"]
        (self.plan.output / "runner.log").write_text("\n".join(log) + "\n")
        return self.config.make_judge().read_native(self.plan, result)

    def test_the_episode_on_the_kept_seed_is_judged(self):
        outcome = self.judge()
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.actual_layout), (True, "100003"))

    def test_an_episode_on_another_seed_or_without_the_kept_seed_is_unjudged(self):
        for reason, kwargs in {
                "not the case's kept seed 100003": dict(seed=100004, setup_calls=setups((100003, "UnStableError"),
                                                                                       100004, 100004)),
                "kept_seed is None, expected 100003": dict(kept_seed=None),
                "is not the expert check's from 100003": dict(setup_calls=setups(100000, 100003, 100003))}.items():
            with self.subTest(reason=reason):
                outcome = self.judge(**kwargs)
                self.assertFalse(outcome.valid)
                self.assertIn(reason, outcome.reason)


@needs_client_deps
class KeptSeedCampaignTest(unittest.TestCase):
    """Real launcher, server, client and pinned loop; fake simulator and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def host(self, **kwargs):
        host = fx.build(self.base / "host", **kwargs)
        patcher = patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        return host

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def test_the_search_starts_at_the_kept_seed_and_the_episode_runs_on_it(self):
        host = self.host(unstable=(100000,))  # the search from 100000 would keep 100001
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")},
                                         settings={"kept_seed": 100002})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual((row["native"]["success"], row["native"]["actual_layout"]), (True, "100002"))
        attempt = root / "attempts" / row["attempt_id"]
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual(native["setup_calls"], setups(100002, 100002))  # the expert check, then the episode
        self.assertEqual((native["requested_seed_start"], native["kept_seed"]), (100000, 100002))
        events = rows(attempt / "evidence/policy_events")
        self.assertEqual([e["payload"] for e in events if e["kind"] == "native_seed_start"],
                         [{"official_seed_start": 100000, "kept_seed": 100002}])
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["differences"], env["effective"]["kept_seed"]), ([], 100002))

    def test_a_kept_seed_the_expert_check_rejects_at_run_time_ends_the_attempt_as_infrastructure(self):
        host = self.host(unstable=(100001,))  # the pre-pass kept 100001; this process's expert check rejects it
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")},
                                         settings={"kept_seed": 100001})
        row = report["attempts"][0]
        self.assertEqual((row["status"], row["failure_class"]), ("preflight_failed", "infrastructure"))
        self.assertIn("rejected the kept seed 100001", row["status_reason"])
        self.assertIn("moved on to seed 100002", row["status_reason"])
        attempt = root / "attempts" / row["attempt_id"]
        events = rows(attempt / "evidence/policy_events")
        self.assertEqual([(e["kind"], e["payload"]["seed"]) for e in events if e["kind"].startswith("native_reset")],
                         [("native_reset_candidate", 100001), ("native_reset_failed", 100001),
                          ("native_reset_refused", 100002)])  # 100002 was never set up
        self.assertNotIn("observation", [e["kind"] for e in events])
        self.assertFalse((attempt / "evidence/native_result").exists())

    @pytest.mark.slow  # a real-kernel direct-vs-fast campaign; the direct tests above stay in the fast set
    def test_direct_and_oeh_fast_on_the_kept_seed_are_one_matched_pair(self):
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("OEH conditions need oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        host = self.host(unstable=(100000,))
        fast = fx.oeh_config(host, self.base / "fast.frozen.json", kernel=KERNEL)
        report, _ = self.run_campaign(
            host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                   "openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast)},
            comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                          "match_on": MATCH, "require_equal": REQUIRE}], settings={"kept_seed": 100002})
        statuses = {row["condition"]: (row["status"], row["native"]["actual_layout"]) for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": ("completed", "100002"),
                                    "openwam_oeh_fast": ("completed", "100002")})
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_fast"]
        self.assertEqual((pair["status"], pair["actual_layout"]), ("matched", "100002"), pair)


if __name__ == "__main__":
    unittest.main()
