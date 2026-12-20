"""How the tables count (review of 2026-09-28, R1-R6): one primary basis frozen in the lock, comparable pairs only,
excluded classes left out for every arm, INTERIM when attempts are pending.

The fixture campaigns (fixture_campaigns.py) run the real campaign, record, report and tables code with only the
benchmark process faked; test_tables.py covers the numbers of the shared fixture, this file the rules themselves.
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fixture_campaigns as fx
from fixture_campaigns import ok
from test_tables import build_fixture

from oeh_eval.contracts import NATIVE_VOID, NativeOutcome
from oeh_eval.tables import build_tables, render_markdown


class PrimaryBasisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.runs, cls.panel, cls.lock = build_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def lock_with(self, name, analysis):
        data = json.loads(self.lock.read_text())
        if analysis is not None:
            data["analysis"] = analysis
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_the_headline_reports_the_basis_the_lock_froze_and_the_other_as_sensitivity(self):
        tables = build_tables([self.runs], lock=self.lock_with("judged.json", {"primary_basis": "judged"}),
                              panel=self.panel)
        self.assertEqual(tables["analysis"], {"primary_basis": "judged", "declared": True})
        text = render_markdown(tables)
        self.assertIn("Primary basis: **judged** (declared in the matrix lock)", text)
        self.assertIn("### Sensitivity: the planned basis", text)
        self.assertIn("| **judged** (primary) |", text)
        default = build_tables([self.runs], lock=self.lock_with("old.json", None), panel=self.panel)
        self.assertEqual(default["analysis"], {"primary_basis": "planned", "declared": False})
        self.assertTrue(any("No primary basis was declared" in note for note in default["notes"]))

    def test_locks_that_freeze_different_bases_are_refused(self):
        with self.assertRaisesRegex(ValueError, "different analyses"):
            build_tables([self.runs], lock=[self.lock_with("a.json", {"primary_basis": "judged"}),
                                            self.lock_with("b.json", None)], panel=self.panel)


class ExcludedClassTest(unittest.TestCase):
    def test_a_benchmark_void_leaves_the_case_for_every_arm_and_is_not_pending(self):
        real = fx.FakeJudge.read_native

        def void_hybrid(judge, plan, path):
            if plan.condition.id == fx.ROLE_IDS["oeh_hybrid"]:
                return NativeOutcome(False, False, None, None, None, None, f"{NATIVE_VOID}: Unstable nums: 1")
            return real(judge, plan, path)

        with tempfile.TemporaryDirectory() as temp:
            runs = Path(temp) / "runs"
            with patch.object(fx.FakeJudge, "read_native", autospec=True, side_effect=void_hybrid):
                fx.build_case(runs, "robodojo", "classify_objects",
                              {"direct": ok(True), "oeh_fast": ok(False), "oeh_hybrid": ok(True)})
            tables = build_tables([runs])
        table = tables["benchmarks"]["robodojo"]
        [row] = table["cases"]
        self.assertEqual(row["cells"]["oeh_hybrid"]["failure_class"], "benchmark_void")
        deltas = {(d["id"], d["basis"]): d for d in table["deltas"]}
        self.assertEqual([item["reason"] for item in deltas[("oeh_hybrid-direct", "planned")]["excluded"]],
                         ["3 OEH hybrid: episode voided by the benchmark"])
        self.assertEqual((deltas[("oeh_fast-direct", "planned")]["pairs"],
                          deltas[("oeh_fast-direct", "planned")]["a_only"]), (1, 1))
        self.assertFalse(tables["interim"])  # a void is recorded and excluded, never awaited
        self.assertEqual(table["aggregates"]["oeh_hybrid"]["failure_classes"]["benchmark_void"], 1)



class ReviewRoleTest(unittest.TestCase):
    """The OEH baseline line's fourth role: a review-mode teacher (model.teacher_model_id), tabulated like the others
    and its hosted-model calls counted (review of the review mode, 2026-09-28: they were skipped)."""

    def test_a_direct_and_review_campaign_tabulates_role_4_and_counts_teacher_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = fx.conditions(root)
            review = json.loads(json.dumps(raw[fx.ROLE_IDS["oeh_hybrid"]]))
            review["display_name"] = "OpenWAM reviewed by a GPT teacher through OEH"
            model = review["model"]
            for key in ("gpt_model_id", "gpt_provider", "gpt_inputs"):
                model.pop(key, None)
            model["teacher_model_id"] = fx.GPT
            specs = fx.parse_conditions({fx.ROLE_IDS["direct"]: raw[fx.ROLE_IDS["direct"]],
                                         "openwam_oeh_review": review})
            comparisons = fx.parse_comparisons([{"id": "direct_vs_oeh_review", "left": fx.ROLE_IDS["direct"],
                                                 "right": "openwam_oeh_review", "match_on": ["seed"],
                                                 "require_equal": ["budgets", "compute"]}], specs)
            source = root / "configs/review.json"
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps({"fixture": "robodojo", "task": "classify_objects"}))
            config = fx.FakeConfig(source, "robodojo", "classify_objects", (0,), "development", specs, comparisons,
                                   {fx.ROLE_IDS["direct"]: ok(False),
                                    "openwam_oeh_review": ok(True, codex_calls=2)})
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                fx.run_campaign(config, root / "runs/robodojo/classify_objects")
            tables = build_tables([root / "runs"])
        table = tables["benchmarks"]["robodojo"]
        self.assertEqual(table["roles_active"], ["direct", "oeh_review"])
        [row] = table["cases"]
        self.assertEqual((row["cells"]["oeh_review"]["codex_calls"], row["cells"]["oeh_review"]["codex_tokens"]),
                         (2, 2000))
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_review-direct" and d["basis"] == "planned")
        self.assertEqual((delta["pairs"], delta["b_only"], delta["unchecked_pairs"]), (1, 1, 0))
        text = render_markdown(tables)
        self.assertIn("| 1 Direct | 4 OEH review | Δ 4−1 (p, n) |", text)
        self.assertNotIn("3 OEH hybrid", text.split("## Definitions")[0])


class ScoreTest(unittest.TestCase):
    """Paired native scores (the paper's headline metric) and the case scope of a study (e.g. the paper's 50)."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.runs = Path(cls.temp.name) / "runs"
        # (direct, fast) scores; a success scores 1.0, a failure keeps its partial score
        cls.cases = {"case_a": (0.4, 1.0), "case_b": (0.0, 0.15), "case_c": (1.0, 1.0), "case_d": (0.55, 0.05)}
        for case, (direct, fast) in cls.cases.items():
            fx.build_case(cls.runs, "robodojo", "classify_objects",
                          {"direct": ok(direct == 1.0, score=direct), "oeh_fast": ok(fast == 1.0, score=fast),
                           "oeh_hybrid": ok(False, score=0.0)}, panel_case=case)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_paired_scores_use_exact_tests_and_a_reproducible_interval(self):
        from oeh_eval.paired import bootstrap_mean_ci, sign_flip, wilcoxon_signed_rank
        tables = build_tables([self.runs])
        delta = next(d for d in tables["benchmarks"]["robodojo"]["score_deltas"]
                     if d["id"] == "oeh_fast-direct" and d["basis"] == "planned")
        differences = [fast - direct for direct, fast in self.cases.values()]
        self.assertEqual(delta["pairs"], 4)
        self.assertAlmostEqual(delta["mean_a"], sum(d for d, _ in self.cases.values()) / 4)
        self.assertAlmostEqual(delta["mean_difference"], sum(differences) / 4)
        self.assertEqual((delta["p_sign_flip"], delta["sign_flip_method"]), sign_flip(differences))
        self.assertEqual(delta["p_wilcoxon"], wilcoxon_signed_rank(differences))
        self.assertEqual(tuple(delta["ci"]), bootstrap_mean_ci(differences))
        by_task = tables["benchmarks"]["robodojo"]["scores_by_task"]["planned"]
        self.assertEqual([(entry["task"], entry["oeh_fast"]["n"]) for entry in by_task], [("(unknown)", 4)])
        text = render_markdown(tables)
        for section in ("### Native score (scored benchmarks)", "### Paired native scores", "### Native score by task",
                        "p (exact sign-flip)"):
            self.assertIn(section, text)
        row = next(line for line in text.splitlines()
                   if "| 2 OEH fast − 1 Direct | **planned** (primary) | 4 | 48.8 | 55.0 | +6.2 " in line)
        # every case is one task: no task interval, and "—" rather than a zero-width one (review P2-12)
        self.assertEqual((delta["tasks"], delta["ci_task"]), (1, None))
        self.assertIn("| — |", row)

    def test_a_case_scope_restricts_every_table_and_names_listed_cases_not_found(self):
        scope = Path(self.temp.name) / "formal-cases.txt"
        scope.write_text("# the study's cases\ncase_a\ncase_c  # both arms succeed\nnot_run_case\n", encoding="utf-8")
        tables = build_tables([self.runs], cases_from=scope)
        self.assertEqual(sorted(row["case_id"] for row in tables["benchmarks"]["robodojo"]["cases"]),
                         ["case_a", "case_c"])
        self.assertEqual((tables["scope"]["cases"], tables["scope"]["absent"]), (3, ["not_run_case"]))
        self.assertTrue(any(note.startswith("Restricted to the 3 case(s) listed in formal-cases.txt")
                            and "not_run_case" in note for note in tables["notes"]))
        delta = next(d for d in tables["benchmarks"]["robodojo"]["score_deltas"]
                     if d["id"] == "oeh_fast-direct" and d["basis"] == "planned")
        self.assertEqual(delta["pairs"], 2)


if __name__ == "__main__":
    unittest.main()
