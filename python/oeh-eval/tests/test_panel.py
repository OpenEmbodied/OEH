"""A campaign's task_panel reference resolves to one frozen case of a panel that may cover any known benchmarks.

Panels used to have to cover all four benchmarks, so a one-benchmark panel (RoboDojo panel60, the LIBERO-Plus sweep,
the RoboDojo memory panel) copied the other three verbatim (ledger item PANEL4). Every episode still waits until each
benchmark the panel covers is frozen.
"""

import json
from pathlib import Path
import tempfile
import unittest

from oeh_eval.panel import SCHEMA, load_case
from oeh_eval.record import sha_file

CASE = {"case_id": "fold_clothes__random__g0__l0", "runtime_task": "fold_clothes_random", "layout_id": 0}


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "panel.json"

    def tearDown(self):
        self.temp.cleanup()

    def reference(self, benchmarks, case_id=CASE["case_id"]):
        self.path.write_text(json.dumps({"schema": SCHEMA, "benchmarks": benchmarks}), encoding="utf-8")
        return {"path": str(self.path), "sha256": sha_file(self.path), "case_id": case_id}

    def test_a_one_benchmark_panel_resolves_and_is_complete_once_frozen(self):
        case = load_case(self.reference({"robodojo": {"status": "frozen", "cases": [CASE]}}), "robodojo")
        self.assertEqual((case.case_id, case.complete), (CASE["case_id"], True))

    def test_every_covered_benchmark_must_be_frozen_before_an_episode(self):
        case = load_case(self.reference({"robodojo": {"status": "frozen", "cases": [CASE]},
                                         "libero": {"status": "draft", "cases": [{"case_id": "x"}]}}), "robodojo")
        self.assertFalse(case.complete)

    def test_unknown_uncovered_or_empty_benchmarks_are_refused(self):
        for label, benchmarks, benchmark, error in (
                ("unknown", {"robodojo": {"status": "frozen", "cases": [CASE]}, "maniskill": {}}, "robodojo",
                 "non-empty subset"),
                ("empty", {}, "robodojo", "non-empty subset"),
                ("uncovered", {"robodojo": {"status": "frozen", "cases": [CASE]}}, "libero", "does not cover libero")):
            with self.subTest(label), self.assertRaisesRegex(ValueError, error):
                load_case(self.reference(benchmarks), benchmark)

    def test_a_panel_changed_after_it_was_frozen_is_refused(self):
        reference = self.reference({"robodojo": {"status": "frozen", "cases": [CASE]}})
        self.path.write_text(self.path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after it was frozen"):
            load_case(reference, "robodojo")


if __name__ == "__main__":
    unittest.main()
