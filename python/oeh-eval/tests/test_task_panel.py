import copy
import json
from pathlib import Path
import unittest

from oeh_eval.campaign import run_campaign
from oeh_eval.record import sha_file
from oeh_eval.robodojo import RoboDojoConfig

import test_robodojo as base

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/task-panel.json"
CASE = "classify_objects__standard__g0__l0"


class TaskPanelTest(unittest.TestCase):
    """The campaign runs only cases frozen in the task panel, on the frozen layout."""

    def setUp(self):
        base.RoboDojoIntegrationTest.setUp(self)
        self.panel_data = json.loads(EXAMPLE.read_text())
        case = next(c for c in self.panel_data["benchmarks"]["robodojo"]["cases"] if c["case_id"] == CASE)
        layout = self.benchmark / case["layout"]["path"]
        layout.parent.mkdir(parents=True)
        layout.write_text('{"layout": "fixture"}')
        # The fixture layout is not the real asset, so the fixture panel records its hash.
        case["layout"]["sha256"] = sha_file(layout)
        self.layout = layout

    def tearDown(self):
        base.RoboDojoIntegrationTest.tearDown(self)

    def write(self, *, complete=True, task="classify_objects", seeds=(0,)):
        panel = copy.deepcopy(self.panel_data)
        if not complete:
            panel["benchmarks"]["libero"] = {"status": "pending_selection", "cases": []}
        path = self.root / "task-panel.json"
        path.write_text(json.dumps(panel))
        data = json.loads(self.config_path.read_text())
        data.update(task=task, seeds=list(seeds),
                    task_panel={"path": str(path), "sha256": sha_file(path), "case_id": CASE})
        self.config_path.write_text(json.dumps(data))
        return path

    def test_example_panel_freezes_one_robodojo_case_per_domain(self):
        robodojo = self.panel_data["benchmarks"]["robodojo"]
        self.assertEqual(robodojo["status"], "frozen")
        real = [c["domain"] for c in robodojo["cases"] if c["role"] == "real"]
        self.assertEqual(sorted(real), ["generalization", "long-horizon", "memory", "open", "precision"])
        self.assertEqual([c["case_id"] for c in robodojo["cases"] if c["role"] == "pilot"], [CASE])
        self.assertEqual(robodojo["source_panel"]["native_source_commit"],
                         "ee67a1468510da7624a089164402359f2afc72c8")

    def test_example_panel_is_frozen_for_every_benchmark(self):
        benchmarks = self.panel_data["benchmarks"]
        self.assertTrue(all(entry["status"] == "frozen" for entry in benchmarks.values()))
        for name, entry in benchmarks.items():
            self.assertEqual(len(entry["cases"]), 6, name)
            self.assertEqual(sum(case["role"] == "pilot" for case in entry["cases"]), 1, name)
            self.assertEqual(len({case["case_id"] for case in entry["cases"]}), 6, name)
        libero = benchmarks["libero"]["cases"]
        self.assertEqual((libero[0]["suite"], libero[0]["task_id"], libero[0]["init_state_index"]),
                         ("libero_spatial", 0, 0))
        self.assertTrue(all(case["seed"] == 42 and 0 <= case["init_state_index"] < 50 for case in libero))
        self.assertEqual(sorted(case["suite"] for case in libero),
                         ["libero_10", "libero_10", "libero_goal", "libero_object",
                          "libero_spatial", "libero_spatial"])
        plus = benchmarks["libero_plus"]["cases"]
        self.assertEqual(len({case["domain"] for case in plus}), 6)
        self.assertNotIn("Sensor Noise", {case["domain"] for case in plus})
        self.assertTrue(all(case["seed"] == 10000 and case["num_trials"] == 1 for case in plus))
        self.assertEqual({case["suite"] for case in plus if case["role"] == "real"},
                         {"libero_spatial", "libero_object", "libero_goal", "libero_10"})
        self.assertEqual(len({case["base_task"] for case in plus}), 6)
        robotwin = benchmarks["robotwin"]["cases"]
        self.assertEqual(sorted(case["task_config"] for case in robotwin),
                         ["demo_clean"] * 3 + ["demo_randomized"] * 3)
        self.assertEqual(len({case["task_name"] for case in robotwin}), 6)
        self.assertEqual(sorted(case["horizon"] for case in robotwin),
                         ["long", "long", "medium", "medium", "short", "short"])

    def test_bound_case_runs_and_records_layout(self):
        self.write()
        config = RoboDojoConfig.load(self.config_path)
        report = run_campaign(config, self.root / "bound")
        self.assertEqual(len(report["attempts"]), len(base.CONDITIONS))
        self.assertTrue(all(row["status"] == "completed" for row in report["attempts"]))
        self.assertEqual(config.scenario(0, base.CONDITIONS[0]).reset["panel_case"], CASE)

    def test_incomplete_panel_blocks_every_episode(self):
        self.write(complete=False)
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "incomplete")
        self.assertTrue(all(row["status"] == "preflight_failed" for row in report["attempts"]))
        self.assertTrue(all("task panel is not frozen" in row["status_reason"] for row in report["attempts"]))

    def test_changed_panel_or_mismatched_task_or_seed_is_rejected(self):
        path = self.write()
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed after it was frozen"):
            RoboDojoConfig.load(self.config_path)
        self.write(task="stack_bowls")
        with self.assertRaisesRegex(ValueError, "task differs"):
            RoboDojoConfig.load(self.config_path)
        self.write(seeds=(0, 1))
        with self.assertRaisesRegex(ValueError, "eval_seed"):
            RoboDojoConfig.load(self.config_path)

    def test_changed_layout_asset_fails_freeze(self):
        self.write()
        self.layout.write_text('{"layout": "edited"}')
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "layout-edit")
        self.assertTrue(all(row["status"] == "preflight_failed" for row in report["attempts"]))
        self.assertTrue(all("panel layout changed" in row["status_reason"] for row in report["attempts"]))

    def test_native_result_on_another_layout_is_invalid(self):
        self.write()
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text().replace('layout="$seed"', 'layout=7'))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "other-layout")
        self.assertTrue(all(row["status"] == "unjudged" for row in report["attempts"]))
        self.assertTrue(all("differs from frozen panel layout" in row["status_reason"]
                            for row in report["attempts"]))


if __name__ == "__main__":
    unittest.main()
